#!/usr/bin/env python3
"""
回测引擎 v1.0 — 信号级收益验证
================================
按信号发生日做 T+1 买入，持有 T+1/3/5/10/20 收益统计
分牛市/熊市/震荡市，分趋势/反转策略桶
考虑 A股执行约束：T+1、涨跌停、开盘跳空、手续费、印花税、滑点

用法:
  python backtester.py                          # 全量回测（所有板块股票）
  python backtester.py --symbols 002460.SZ      # 指定标的
  python backtester.py --months 24              # 回测时间窗口
  python backtester.py --output backtest.json   # 输出路径
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from daily_screener import compute_indicators, scan_signals

# ──────────────────────────────────────────────
# Tushare 数据层（复用 app.py 逻辑）
# ──────────────────────────────────────────────

TUSHARE_TOKEN = "c11a32a990a0e721629e1db8ea934a1363d820ff86c80ec8529a016f"
pro = ts.pro_api(TUSHARE_TOKEN)

_last_api_call = 0

def _rate_limit():
    global _last_api_call
    elapsed = time.time() - _last_api_call
    if elapsed < 0.35:
        time.sleep(0.35 - elapsed)
    _last_api_call = time.time()

def _ts_code(symbol: str) -> str:
    return symbol.replace(".SS", ".SH")

def fetch_daily(symbol: str, months: int = 36) -> pd.DataFrame:
    _rate_limit()
    ts_code = _ts_code(symbol)
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=months * 31)).strftime("%Y%m%d")
    try:
        df = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["trade_date"])
    df = df.set_index("Date")
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "vol": "Volume",
        "pct_chg": "pct_chg",  # 保留涨跌幅用于涨跌停判断
    })
    df["Volume"] = df["Volume"] * 100
    # 保留 pct_chg 列用于涨跌停检测
    return df

def fetch_index_daily(ts_code: str = "000001.SH", months: int = 36) -> pd.DataFrame:
    _rate_limit()
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=months * 31)).strftime("%Y%m%d")
    try:
        df = pro.index_daily(ts_code=ts_code, start_date=start, end_date=end)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["trade_date"])
    df = df.set_index("Date")
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "vol": "Volume",
    })
    df["Volume"] = df["Volume"] * 100
    return df


# ──────────────────────────────────────────────
# 交易成本模型
# ──────────────────────────────────────────────

# 佣金万三（双向）、印花税千一（仅卖出）、滑点 0.1%
COMMISSION_RATE = 0.0003  # 单边佣金
STAMP_TAX_RATE = 0.001    # 印花税（仅卖出）
SLIPPAGE_RATE = 0.001     # 滑点（单边）

def trade_cost_buy(price: float) -> float:
    """买入成本：佣金 + 滑点"""
    return price * (1 + COMMISSION_RATE + SLIPPAGE_RATE)

def trade_cost_sell(price: float) -> float:
    """卖出所得：扣除佣金 + 印花税 + 滑点"""
    return price * (1 - COMMISSION_RATE - STAMP_TAX_RATE - SLIPPAGE_RATE)


# ──────────────────────────────────────────────
# A股执行约束
# ──────────────────────────────────────────────

def is_limit_up(pct_chg: float, is_st: bool = False) -> bool:
    """涨停判断：普通股 >=9.9%, ST股 >=4.9%"""
    threshold = 4.9 if is_st else 9.9
    return pct_chg >= threshold

def is_limit_down(pct_chg: float, is_st: bool = False) -> bool:
    """跌停判断"""
    threshold = -4.9 if is_st else -9.9
    return pct_chg <= threshold

def can_buy(row: pd.Series) -> bool:
    """能否在该日买入：涨停一字板无法买入"""
    pct = row.get("pct_chg", 0)
    if pd.isna(pct):
        return True
    # 一字涨停：开盘=收盘=最高价 且涨幅>=9.9%
    if float(pct) >= 9.9:
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        if abs(o - c) < 0.01 and abs(h - l) < 0.01:
            return False  # 一字涨停，无法买入
    return True

def can_sell(row: pd.Series) -> bool:
    """能否在该日卖出：跌停一字板无法卖出"""
    pct = row.get("pct_chg", 0)
    if pd.isna(pct):
        return True
    if float(pct) <= -9.9:
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        if abs(o - c) < 0.01 and abs(h - l) < 0.01:
            return False  # 一字跌停，无法卖出
    return True


# ──────────────────────────────────────────────
# 信号分类：趋势 vs 反转
# ──────────────────────────────────────────────

TREND_SIGNALS = {"20日突破", "MA5/20金叉", "MACD金叉"}
REVERSAL_SIGNALS = {"V型反转", "黄金分割支撑"}
AMPLIFIER_SIGNALS = {"放量"}  # 增强信号，不单独分类

def classify_signal(signals: list) -> str:
    """分类策略桶：trend / reversal / mixed"""
    has_trend = bool(set(signals) & TREND_SIGNALS)
    has_reversal = bool(set(signals) & REVERSAL_SIGNALS)
    if has_trend and has_reversal:
        return "mixed"
    if has_reversal:
        return "reversal"
    return "trend"


# ──────────────────────────────────────────────
# 市场环境判断
# ──────────────────────────────────────────────

def classify_market_regime(index_df: pd.DataFrame) -> pd.Series:
    """
    逐日判断市场环境：bull / bear / sideways
    规则：
      - 指数 > MA60 且 MA20 > MA60 → bull
      - 指数 < MA60 且 MA20 < MA60 → bear
      - 其他 → sideways
    """
    c = index_df["Close"]
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()

    regime = pd.Series("sideways", index=index_df.index)
    regime[(c > ma60) & (ma20 > ma60)] = "bull"
    regime[(c < ma60) & (ma20 < ma60)] = "bear"
    return regime


# ──────────────────────────────────────────────
# 信号扫描（滚动窗口）
# ──────────────────────────────────────────────

def scan_signals_rolling(df: pd.DataFrame, min_bars: int = 60) -> list:
    """
    在历史数据上滚动扫描信号。
    返回 [{date, signals, tech_score, signal_type}, ...]
    从第 min_bars 天开始，逐日用截止当日的数据跑 scan_signals。
    """
    results = []
    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]

    for i in range(min_bars, len(df)):
        window = df.iloc[:i+1][ohlcv_cols].copy()
        try:
            window = compute_indicators(window)
            sig = scan_signals(window)
        except Exception:
            continue

        if sig["signals"]:
            signal_date = df.index[i]
            results.append({
                "date": signal_date,
                "bar_idx": i,
                "signals": sig["signals"],
                "tech_score": sig["tech_score"],
                "signal_type": classify_signal(sig["signals"]),
                "volume_burst": sig["volume_burst"],
            })

    return results


# ──────────────────────────────────────────────
# 单次交易收益计算
# ──────────────────────────────────────────────

HOLD_PERIODS = [1, 3, 5, 10, 20]

def compute_trade_returns(df: pd.DataFrame, signal_idx: int) -> dict:
    """
    计算信号日后各持有期的收益。
    信号日 = T+0（收盘触发）
    买入日 = T+1 开盘价（A股 T+1）
    卖出日 = T+1+holding 收盘价
    """
    result = {}

    # T+1 买入日
    buy_idx = signal_idx + 1
    if buy_idx >= len(df):
        return {}

    buy_row = df.iloc[buy_idx]

    # 检查 T+1 能否买入
    if not can_buy(buy_row):
        return {"skip_reason": "涨停无法买入"}

    buy_price = trade_cost_buy(float(buy_row["Open"]))

    for period in HOLD_PERIODS:
        sell_idx = buy_idx + period
        if sell_idx >= len(df):
            continue

        sell_row = df.iloc[sell_idx]

        # 检查卖出日能否卖出（跌停）
        # 如果跌停无法卖出，延后一天卖出
        actual_sell_idx = sell_idx
        while actual_sell_idx < len(df) and not can_sell(df.iloc[actual_sell_idx]):
            actual_sell_idx += 1
        if actual_sell_idx >= len(df):
            continue

        sell_row = df.iloc[actual_sell_idx]
        sell_price = trade_cost_sell(float(sell_row["Close"]))

        ret = (sell_price / buy_price - 1) * 100  # 百分比收益

        # 持有期最大回撤
        if actual_sell_idx > buy_idx:
            hold_slice = df.iloc[buy_idx:actual_sell_idx+1]
            highs = hold_slice["High"].cummax()
            drawdowns = (hold_slice["Low"] - highs) / highs * 100
            max_dd = float(drawdowns.min())
        else:
            max_dd = 0.0

        result[f"T+{period}"] = {
            "return_pct": round(ret, 2),
            "buy_price": round(buy_price, 2),
            "sell_price": round(sell_price, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "actual_hold_days": actual_sell_idx - buy_idx,
            "delayed_sell": actual_sell_idx != sell_idx,
        }

    return result


# ──────────────────────────────────────────────
# 统计汇总
# ──────────────────────────────────────────────

def aggregate_stats(trades: list, label: str = "") -> dict:
    """
    汇总交易统计：胜率、赔率、期望收益、夏普、最大回撤
    trades: [{returns: {T+1: {return_pct, ...}, ...}, ...}, ...]
    """
    stats = {"label": label, "total_signals": len(trades)}

    for period in [f"T+{p}" for p in HOLD_PERIODS]:
        returns = [t["returns"][period]["return_pct"]
                   for t in trades
                   if period in t.get("returns", {})]

        if not returns:
            stats[period] = {"n": 0}
            continue

        returns = np.array(returns)
        wins = returns[returns > 0]
        losses = returns[returns <= 0]

        win_rate = len(wins) / len(returns) * 100
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0
        payoff_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
        expected_return = float(np.mean(returns))
        median_return = float(np.median(returns))

        # 夏普比率（日化）
        if np.std(returns) > 0:
            sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
        else:
            sharpe = 0.0

        # 最大单笔亏损
        max_loss = float(np.min(returns)) if len(returns) > 0 else 0

        # 最大回撤（从交易记录中取）
        max_dds = [t["returns"][period]["max_drawdown_pct"]
                   for t in trades
                   if period in t.get("returns", {})]
        worst_dd = float(np.min(max_dds)) if max_dds else 0

        stats[period] = {
            "n": len(returns),
            "win_rate_pct": round(win_rate, 1),
            "avg_win_pct": round(avg_win, 2),
            "avg_loss_pct": round(avg_loss, 2),
            "payoff_ratio": round(payoff_ratio, 2),
            "expected_return_pct": round(expected_return, 2),
            "median_return_pct": round(median_return, 2),
            "sharpe": round(sharpe, 2),
            "max_single_loss_pct": round(max_loss, 2),
            "worst_drawdown_pct": round(worst_dd, 2),
        }

    return stats


# ──────────────────────────────────────────────
# 主回测流程
# ──────────────────────────────────────────────

STOCK_DB = {
    "002460.SZ": "赣锋锂业", "000831.SZ": "中国稀土", "600111.SS": "北方稀土",
    "002466.SZ": "天齐锂业", "601899.SS": "紫金矿业", "601600.SS": "中国铝业",
    "601088.SS": "中国神华", "600028.SS": "中国石化", "601857.SS": "中国石油",
    "300750.SZ": "宁德时代", "002594.SZ": "比亚迪",  "300274.SZ": "阳光电源",
    "601012.SS": "隆基绿能", "600438.SS": "通威股份", "300014.SZ": "亿纬锂能",
    "688981.SS": "中芯国际", "688041.SS": "海光信息", "002371.SZ": "北方华创",
    "688012.SS": "中微公司", "603501.SS": "韦尔股份", "688256.SS": "寒武纪",
    "603986.SS": "兆易创新",
    "002230.SZ": "科大讯飞", "688111.SS": "金山办公", "603019.SS": "中科曙光",
    "000977.SZ": "浪潮信息", "002415.SZ": "海康威视", "000063.SZ": "中兴通讯",
    "600941.SS": "中国移动",
    "600519.SS": "贵州茅台", "000858.SZ": "五粮液",  "603288.SS": "海天味业",
    "600887.SS": "伊利股份", "000568.SZ": "泸州老窖", "000333.SZ": "美的集团",
    "600036.SS": "招商银行", "601318.SS": "中国平安", "600030.SS": "中信证券",
    "300059.SZ": "东方财富", "601166.SS": "兴业银行", "601398.SS": "工商银行",
    "600276.SS": "恒瑞医药", "300760.SZ": "迈瑞医疗", "600436.SS": "片仔癀",
    "000538.SZ": "云南白药",
    "600760.SS": "中航沈飞", "600893.SS": "航发动力", "002179.SZ": "中航光电",
    "000768.SZ": "中航西飞",
    "601668.SS": "中国建筑", "601390.SS": "中国中铁", "600048.SS": "保利发展",
    "000002.SZ": "万科A",
    "601633.SS": "长城汽车", "000625.SZ": "长安汽车",
    "000651.SZ": "格力电器", "600690.SS": "海尔智家",
    "601985.SS": "中国核电", "600900.SS": "长江电力", "002352.SZ": "顺丰控股",
    "601888.SS": "中国中免", "600809.SS": "山西汾酒",
}


def run_backtest(symbols: list = None, months: int = 24) -> dict:
    """
    主回测入口。
    1. 下载指数数据，判断每日市场环境
    2. 逐只股票滚动扫描信号
    3. 计算每个信号的 T+N 收益
    4. 分维度汇总统计
    """
    if symbols is None:
        symbols = list(STOCK_DB.keys())

    print(f"回测参数: {len(symbols)} 只股票, {months} 个月", file=sys.stderr)

    # 1. 获取指数数据，判断市场环境
    print("下载上证指数...", file=sys.stderr)
    index_df = fetch_index_daily("000001.SH", months=months)
    if index_df.empty:
        print("ERROR: 无法获取指数数据", file=sys.stderr)
        return {"error": "无法获取指数数据"}

    market_regime = classify_market_regime(index_df)

    # 2. 逐只股票回测
    all_trades = []
    total = len(symbols)

    for i, symbol in enumerate(symbols, 1):
        name = STOCK_DB.get(symbol, symbol)
        print(f"[{i}/{total}] {name}({symbol})...", file=sys.stderr, end="")

        df = fetch_daily(symbol, months=months)
        if df.empty or len(df) < 80:
            print(" 数据不足，跳过", file=sys.stderr)
            continue

        # 滚动扫描信号
        signals = scan_signals_rolling(df, min_bars=60)
        print(f" {len(signals)} 个信号", file=sys.stderr)

        for sig in signals:
            sig_date = sig["date"]
            sig_idx = sig["bar_idx"]

            # 查找该日的市场环境
            regime = "unknown"
            if sig_date in market_regime.index:
                regime = market_regime.loc[sig_date]
            else:
                # 找最近的交易日
                nearest = market_regime.index[market_regime.index <= sig_date]
                if len(nearest) > 0:
                    regime = market_regime.loc[nearest[-1]]

            # 计算收益
            returns = compute_trade_returns(df, sig_idx)

            if "skip_reason" in returns:
                continue  # 涨停无法买入，跳过

            if not returns:
                continue

            all_trades.append({
                "symbol": symbol,
                "name": name,
                "date": sig_date.strftime("%Y-%m-%d"),
                "signals": sig["signals"],
                "signal_type": sig["signal_type"],
                "tech_score": sig["tech_score"],
                "volume_burst": sig["volume_burst"],
                "market_regime": regime,
                "returns": returns,
            })

    if not all_trades:
        return {"error": "无有效交易信号"}

    # 3. 分维度汇总
    print(f"\n汇总统计: {len(all_trades)} 笔交易...", file=sys.stderr)

    result = {
        "meta": {
            "total_stocks": total,
            "total_signals": len(all_trades),
            "backtest_months": months,
            "cost_model": {
                "commission": COMMISSION_RATE,
                "stamp_tax": STAMP_TAX_RATE,
                "slippage": SLIPPAGE_RATE,
            },
            "run_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
        "overall": aggregate_stats(all_trades, "全部信号"),
        "by_regime": {},
        "by_signal_type": {},
        "by_signal": {},
    }

    # 按市场环境分组
    for regime in ["bull", "bear", "sideways"]:
        subset = [t for t in all_trades if t["market_regime"] == regime]
        if subset:
            result["by_regime"][regime] = aggregate_stats(subset, f"市场={regime}")

    # 按策略桶分组
    for stype in ["trend", "reversal", "mixed"]:
        subset = [t for t in all_trades if t["signal_type"] == stype]
        if subset:
            result["by_signal_type"][stype] = aggregate_stats(subset, f"策略={stype}")

    # 按单个信号分组
    all_signal_names = set()
    for t in all_trades:
        all_signal_names.update(t["signals"])

    for sig_name in sorted(all_signal_names):
        subset = [t for t in all_trades if sig_name in t["signals"]]
        if subset:
            result["by_signal"][sig_name] = aggregate_stats(subset, f"信号={sig_name}")

    # 按市场环境 × 策略桶交叉
    result["by_regime_x_type"] = {}
    for regime in ["bull", "bear", "sideways"]:
        for stype in ["trend", "reversal", "mixed"]:
            key = f"{regime}_{stype}"
            subset = [t for t in all_trades
                      if t["market_regime"] == regime and t["signal_type"] == stype]
            if subset:
                result["by_regime_x_type"][key] = aggregate_stats(
                    subset, f"{regime}×{stype}")

    # 最近交易明细（最近 50 笔）
    recent = sorted(all_trades, key=lambda x: x["date"], reverse=True)[:50]
    result["recent_trades"] = [{
        "symbol": t["symbol"],
        "name": t["name"],
        "date": t["date"],
        "signals": t["signals"],
        "signal_type": t["signal_type"],
        "tech_score": t["tech_score"],
        "regime": t["market_regime"],
        "returns": {k: v["return_pct"] for k, v in t["returns"].items()},
    } for t in recent]

    return result


# ──────────────────────────────────────────────
# 报告渲染
# ──────────────────────────────────────────────

def render_report(result: dict) -> str:
    """渲染回测报告为可读文本"""
    lines = []
    meta = result["meta"]
    lines.append("=" * 60)
    lines.append("  选股系统回测报告")
    lines.append(f"  {meta['total_stocks']} 只股票 | {meta['backtest_months']} 个月 | {meta['total_signals']} 笔信号")
    lines.append(f"  交易成本: 佣金{meta['cost_model']['commission']*10000:.0f}‱ + 印花税{meta['cost_model']['stamp_tax']*1000:.0f}‰ + 滑点{meta['cost_model']['slippage']*1000:.1f}‰")
    lines.append(f"  运行时间: {meta['run_date']}")
    lines.append("=" * 60)

    def _print_stats(stats: dict, indent: str = ""):
        for period in [f"T+{p}" for p in HOLD_PERIODS]:
            s = stats.get(period, {})
            if not s or s.get("n", 0) == 0:
                continue
            lines.append(f"{indent}{period} ({s['n']}笔): "
                        f"胜率={s['win_rate_pct']}% "
                        f"赔率={s['payoff_ratio']:.2f} "
                        f"期望={s['expected_return_pct']:+.2f}% "
                        f"中位数={s['median_return_pct']:+.2f}% "
                        f"夏普={s['sharpe']:.2f} "
                        f"最大单亏={s['max_single_loss_pct']:.2f}% "
                        f"最大回撤={s['worst_drawdown_pct']:.2f}%")

    lines.append("\n--- 总体 ---")
    _print_stats(result["overall"])

    lines.append("\n--- 按市场环境 ---")
    for regime, stats in result.get("by_regime", {}).items():
        label = {"bull": "牛市", "bear": "熊市", "sideways": "震荡"}.get(regime, regime)
        lines.append(f"\n  [{label}] ({stats['total_signals']}笔)")
        _print_stats(stats, "    ")

    lines.append("\n--- 按策略桶 ---")
    for stype, stats in result.get("by_signal_type", {}).items():
        label = {"trend": "趋势追随", "reversal": "超跌反转", "mixed": "混合"}.get(stype, stype)
        lines.append(f"\n  [{label}] ({stats['total_signals']}笔)")
        _print_stats(stats, "    ")

    lines.append("\n--- 按单个信号 ---")
    for sig_name, stats in result.get("by_signal", {}).items():
        lines.append(f"\n  [{sig_name}] ({stats['total_signals']}笔)")
        _print_stats(stats, "    ")

    lines.append("\n--- 市场环境 × 策略桶 ---")
    for key, stats in result.get("by_regime_x_type", {}).items():
        lines.append(f"\n  [{key}] ({stats['total_signals']}笔)")
        _print_stats(stats, "    ")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="选股系统回测引擎")
    parser.add_argument("--symbols", nargs="+", help="指定股票代码")
    parser.add_argument("--months", type=int, default=24, help="回测月数 (默认24)")
    parser.add_argument("--output", default=None, help="输出 JSON 路径")
    parser.add_argument("--report", action="store_true", help="打印可读报告")
    args = parser.parse_args()

    symbols = args.symbols if args.symbols else None
    result = run_backtest(symbols=symbols, months=args.months)

    if "error" in result:
        print(f"ERROR: {result['error']}", file=sys.stderr)
        sys.exit(1)

    # 输出 JSON
    output_path = args.output or str(Path(__file__).parent / "backtest_result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已保存: {output_path}", file=sys.stderr)

    # 打印报告
    if args.report or not args.output:
        report = render_report(result)
        print(report)


if __name__ == "__main__":
    main()
