#!/usr/bin/env python3
"""
每日选股扫描器 v1.0 — 两层架构技术层
====================================

架构定位：
  Layer B（Abu 风格技术择时）— 负责信号、仓位、止盈止损、盘面图
  Layer A（LLM 宏观研判）— 由调用方（Claude skill）在本脚本输出之上叠加

选股思路（六因子扫描）：
  1. N 日突破 — 收盘创 N 日新高，趋势延续信号
  2. 均线金叉 — MA5 上穿 MA20，短期趋势转多
  3. V 型反转 — 60 日内跌 >15% 后 20 日内涨 >8%
  4. 黄金分割支撑 — 回调至 0.618/0.5 位企稳
  5. MACD 金叉 — DIF 上穿 DEA，动能翻多
  6. 放量突破 — 成交量 >1.5 倍 20 日均量（增强信号）

操作逻辑（Abu 三层 ATR 风控）：
  仓位 = 10% / max(0.5, 标准化波动率)，上限 75%
  止损 = 买入价 - 1.0 × (ATR21 + ATR14)
  止盈 = 买入价 + 3.0 × (ATR21 + ATR14)
  回撤保护 = 持仓最高点回落 1.0 × ATR21
  暴跌保护 = 单日跌幅 > 1.5 × ATR21

前置过滤：
  大盘过滤 — 上证指数收盘 < MA60 时，全局暂停买入
  熔断规则 — 由调用方在外层管理

用法：
  python daily_screener.py                              # 扫描默认观察池
  python daily_screener.py --symbols 002460.SZ 000831.SZ  # 指定标的
  python daily_screener.py --output-dir ./my_output     # 自定义输出目录
  python daily_screener.py --json                       # 仅输出 JSON（供 LLM 消费）
"""

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# 默认观察池：覆盖主要赛道龙头
# ──────────────────────────────────────────────
DEFAULT_WATCHLIST = {
    # 资源/周期
    "002460.SZ": "赣锋锂业",
    "000831.SZ": "中国稀土",
    "600111.SS": "北方稀土",
    "002466.SZ": "天齐锂业",
    "601899.SS": "紫金矿业",
    # 新能源
    "300750.SZ": "宁德时代",
    "002594.SZ": "比亚迪",
    "300274.SZ": "阳光电源",
    # 半导体/AI
    "688981.SS": "中芯国际",
    "688041.SS": "海光信息",
    "002230.SZ": "科大讯飞",
    # 消费
    "600519.SS": "贵州茅台",
    "000858.SZ": "五粮液",
    # 金融
    "600036.SS": "招商银行",
    "601318.SS": "中国平安",
    # 医药
    "600276.SS": "恒瑞医药",
    # 军工
    "600760.SS": "中航沈飞",
    "600893.SS": "航发动力",
    # 基建
    "601668.SS": "中国建筑",
}

# ──────────────────────────────────────────────
# 1. 技术指标计算
# ──────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]

    # 均线
    for p in [5, 10, 20, 60]:
        df[f"MA{p}"] = c.rolling(p).mean()

    # ATR
    for p in [14, 21]:
        hl = df["High"] - df["Low"]
        hc = (df["High"] - c.shift()).abs()
        lc = (df["Low"] - c.shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        df[f"ATR{p}"] = tr.rolling(p).mean()

    # RSI-14
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_S"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_H"] = df["MACD"] - df["MACD_S"]

    # 成交量均线
    df["VOL_MA5"] = df["Volume"].rolling(5).mean()
    df["VOL_MA20"] = df["Volume"].rolling(20).mean()

    return df


# ──────────────────────────────────────────────
# 2. 六因子买入信号检测
# ──────────────────────────────────────────────

def _breakout(c: pd.Series, xd: int = 20) -> bool:
    """N 日突破"""
    if len(c) < xd:
        return False
    return float(c.iloc[-1]) >= float(c.iloc[-xd:].max())


def _golden_cross(ma_fast: pd.Series, ma_slow: pd.Series, lookback: int = 5) -> bool:
    """均线金叉（含最近 N 日内发生的）"""
    if len(ma_fast) < lookback + 1 or ma_fast.isna().iloc[-1] or ma_slow.isna().iloc[-1]:
        return False
    for i in range(-lookback, 0):
        try:
            if float(ma_fast.iloc[i]) > float(ma_slow.iloc[i]) and float(ma_fast.iloc[i - 1]) <= float(ma_slow.iloc[i - 1]):
                return True
        except (IndexError, ValueError):
            continue
    return False


def _v_reversal(c: pd.Series, down_period=60, up_period=20, down_thr=-0.15, up_thr=0.08) -> bool:
    """V 型反转"""
    need = down_period + up_period
    if len(c) < need:
        return False
    seg_down = c.iloc[-need:-up_period]
    seg_up = c.iloc[-up_period:]
    decline = (float(seg_down.iloc[-1]) - float(seg_down.iloc[0])) / (float(seg_down.iloc[0]) + 1e-10)
    recovery = (float(seg_up.iloc[-1]) - float(seg_up.iloc[0])) / (float(seg_up.iloc[0]) + 1e-10)
    return decline < down_thr and recovery > up_thr


def _golden_ratio(c: pd.Series, period=120) -> bool:
    """黄金分割支撑"""
    if len(c) < period:
        return False
    high = float(c.iloc[-period:].max())
    low = float(c.iloc[-period:].min())
    if high == low:
        return False
    price = float(c.iloc[-1])
    g618 = high - (high - low) * 0.618
    g500 = high - (high - low) * 0.500
    return abs(price - g618) / g618 < 0.03 or abs(price - g500) / g500 < 0.03


def _macd_cross(macd: pd.Series, signal: pd.Series) -> bool:
    """MACD 金叉"""
    if len(macd) < 2 or macd.isna().iloc[-1]:
        return False
    return float(macd.iloc[-1]) > float(signal.iloc[-1]) and float(macd.iloc[-2]) <= float(signal.iloc[-2])


def _volume_burst(vol: pd.Series, vol_ma: pd.Series, ratio=1.5) -> bool:
    """放量"""
    if vol_ma.isna().iloc[-1]:
        return False
    return float(vol.iloc[-1]) > float(vol_ma.iloc[-1]) * ratio


def scan_signals(df: pd.DataFrame) -> dict:
    c = df["Close"]
    signals = []

    if _breakout(c, 20):
        signals.append("20日突破")
    if _golden_cross(df["MA5"], df["MA20"]):
        signals.append("MA5/20金叉")
    if _v_reversal(c):
        signals.append("V型反转")
    if _golden_ratio(c):
        signals.append("黄金分割支撑")
    if _macd_cross(df["MACD"], df["MACD_S"]):
        signals.append("MACD金叉")

    vol_burst = _volume_burst(df["Volume"], df["VOL_MA20"])

    # ── 策略桶分类 ──
    trend_signals = {"20日突破", "MA5/20金叉", "MACD金叉"}
    reversal_signals = {"V型反转", "黄金分割支撑"}
    has_trend = bool(set(signals) & trend_signals)
    has_reversal = bool(set(signals) & reversal_signals)
    if has_trend and has_reversal:
        signal_type = "mixed"
    elif has_reversal:
        signal_type = "reversal"
    elif has_trend:
        signal_type = "trend"
    else:
        signal_type = "none"

    # ── 去相关技术评分 ──
    # 5 个独立维度，每维度 0-20 分，满分 100
    # 维度1: 趋势状态（合并 MA 为一个综合指标，不重复计分）
    score = 0
    price = float(c.iloc[-1])
    ma5 = float(df["MA5"].iloc[-1]) if not df["MA5"].isna().iloc[-1] else None
    ma20 = float(df["MA20"].iloc[-1]) if not df["MA20"].isna().iloc[-1] else None
    ma60 = float(df["MA60"].iloc[-1]) if not df["MA60"].isna().iloc[-1] else None

    trend_count = 0
    if ma5 and price > ma5: trend_count += 1
    if ma20 and price > ma20: trend_count += 1
    if ma60 and price > ma60: trend_count += 1
    if ma5 and ma20 and ma5 > ma20: trend_count += 1
    # 0-4 级映射到 0-20 分
    score += min(trend_count * 5, 20)

    # 维度2: 动量（RSI 位置，独立于趋势）
    rsi = float(df["RSI"].iloc[-1]) if not df["RSI"].isna().iloc[-1] else 50
    if 40 <= rsi <= 60:
        score += 20  # 健康区间
    elif 30 <= rsi < 40 or 60 < rsi <= 70:
        score += 15  # 可接受
    elif 20 <= rsi < 30:
        score += 10  # 超卖，反转机会但风险大
    elif rsi < 20:
        score += 5   # 极端超卖
    elif rsi > 80:
        score += 0   # 极端超买
    else:
        score += 5   # 超买

    # 维度3: MACD 动能（只看柱状体方向，不与趋势重复）
    if not df["MACD_H"].isna().iloc[-1]:
        hist = float(df["MACD_H"].iloc[-1])
        if len(df) >= 3:
            hist_prev = float(df["MACD_H"].iloc[-2]) if not df["MACD_H"].isna().iloc[-2] else 0
            if hist > 0 and hist > hist_prev:
                score += 20  # 红柱放大
            elif hist > 0:
                score += 15  # 红柱缩小
            elif hist < 0 and hist > hist_prev:
                score += 10  # 绿柱缩小（转暖）
            else:
                score += 0   # 绿柱放大

    # 维度4: 量能（独立维度）
    if vol_burst:
        score += 20
    else:
        vol_ma20 = df["VOL_MA20"].iloc[-1]
        if not pd.isna(vol_ma20) and float(vol_ma20) > 0:
            vr = float(df["Volume"].iloc[-1]) / float(vol_ma20)
            if vr > 1.2:
                score += 15
            elif vr > 0.8:
                score += 10
            else:
                score += 5

    # 维度5: 信号触发
    if len(signals) >= 3:
        score += 20
    elif len(signals) >= 2:
        score += 15
    elif len(signals) >= 1:
        score += 10

    return {
        "signals": signals, "volume_burst": vol_burst,
        "tech_score": score, "signal_type": signal_type,
    }


# ──────────────────────────────────────────────
# 3. Abu 风控参数
# ──────────────────────────────────────────────

def risk_params(df: pd.DataFrame, risk_per_trade=0.02, max_single_position=0.25) -> dict:
    """
    百分比波动率风险预算仓位模型。
    - ATR_pct = ATR21 / close（百分比波动率，消除价格尺度问题）
    - 止损距离 = 1.5 × ATR21（百分比）
    - 仓位 = 单笔风险比例 / 止损距离百分比
    - 单票上限 25%
    """
    price = float(df["Close"].iloc[-1])
    atr21 = float(df["ATR21"].iloc[-1])
    atr14 = float(df["ATR14"].iloc[-1])

    # 百分比波动率
    atr_pct = atr21 / price  # 无量纲
    stop_distance_pct = 1.5 * atr_pct  # 止损距离（百分比）

    # 仓位 = 单笔风险 / 止损距离
    pos_pct = min(risk_per_trade / max(stop_distance_pct, 0.005), max_single_position)

    rsi = float(df["RSI"].iloc[-1]) if not df["RSI"].isna().iloc[-1] else 50

    # 52 周高低
    c252 = df["Close"].iloc[-252:] if len(df) >= 252 else df["Close"]
    high_52w = float(c252.max())
    low_52w = float(c252.min())

    # 止损止盈用百分比 ATR
    stop_loss_price = round(price * (1 - 1.5 * atr_pct), 2)
    take_profit_price = round(price * (1 + 4.5 * atr_pct), 2)  # 盈亏比 3:1

    return {
        "price": round(price, 2),
        "atr21": round(atr21, 2),
        "atr14": round(atr14, 2),
        "atr_pct": round(atr_pct * 100, 2),  # 百分比波动率
        "position_pct": round(pos_pct * 100, 1),
        "stop_loss": stop_loss_price,
        "stop_loss_pct": round(-1.5 * atr_pct * 100, 1),
        "take_profit": take_profit_price,
        "take_profit_pct": round(4.5 * atr_pct * 100, 1),
        "trailing_atr": round(atr21, 2),
        "crash_line": round(price * (1 - 2.0 * atr_pct), 2),  # 暴跌保护
        "rsi": round(rsi, 1),
        "ma5": round(float(df["MA5"].iloc[-1]), 2) if not df["MA5"].isna().iloc[-1] else None,
        "ma20": round(float(df["MA20"].iloc[-1]), 2) if not df["MA20"].isna().iloc[-1] else None,
        "ma60": round(float(df["MA60"].iloc[-1]), 2) if not df["MA60"].isna().iloc[-1] else None,
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
    }


# ──────────────────────────────────────────────
# 4. 大盘过滤器
# ──────────────────────────────────────────────

def market_filter() -> dict:
    try:
        idx = yf.download("000001.SS", period="6mo", progress=False, auto_adjust=True)
        if isinstance(idx.columns, pd.MultiIndex):
            idx.columns = idx.columns.get_level_values(0)
        if idx.empty or len(idx) < 60:
            return {"pass": True, "reason": "数据不足，默认通过"}
        ma60 = idx["Close"].rolling(60).mean()
        cur = float(idx["Close"].iloc[-1])
        m60 = float(ma60.iloc[-1])
        ok = cur > m60
        return {
            "pass": ok,
            "index": round(cur, 0),
            "ma60": round(m60, 0),
            "status": "MA60上方" if ok else "MA60下方",
            "reason": f"上证 {cur:.0f} {'>' if ok else '<'} MA60 {m60:.0f}",
        }
    except Exception as e:
        return {"pass": True, "reason": f"获取失败: {e}，默认通过"}


# ──────────────────────────────────────────────
# 5. 盘面图生成
# ──────────────────────────────────────────────

def generate_chart(symbol: str, name: str, df: pd.DataFrame, signals: list, output_dir: str) -> str:
    try:
        import mplfinance as mpf
    except ImportError:
        return ""

    import matplotlib
    import matplotlib.font_manager as fm
    # macOS 可用中文字体
    zh_fonts = ["STHeiti", "Songti SC", "Heiti TC", "PingFang HK", "Arial Unicode MS"]
    matplotlib.rcParams["font.sans-serif"] = zh_fonts
    matplotlib.rcParams["axes.unicode_minus"] = False
    # 强制刷新字体缓存
    fm._load_fontmanager(try_read_cache=False)

    # 取最近 120 个交易日
    plot_df = df.iloc[-120:].copy()
    plot_df.index = pd.DatetimeIndex(plot_df.index)

    # MACD 柱状图颜色
    colors = ["#ef5350" if v >= 0 else "#26a69a" for v in plot_df["MACD_H"].fillna(0)]

    ap = [
        mpf.make_addplot(plot_df["MACD"], panel=2, color="#2196F3", ylabel="MACD", width=0.8),
        mpf.make_addplot(plot_df["MACD_S"], panel=2, color="#FF9800", width=0.8),
        mpf.make_addplot(plot_df["MACD_H"], panel=2, type="bar", color=colors, width=0.6),
    ]

    sig_text = " + ".join(signals) if signals else "无信号"
    title = f"{name}({symbol})  {sig_text}"

    style = mpf.make_mpf_style(
        base_mpf_style="charles",
        marketcolors=mpf.make_marketcolors(up="#ef5350", down="#26a69a", inherit=True),
        rc={"font.size": 9, "font.sans-serif": zh_fonts, "axes.unicode_minus": False},
    )

    filepath = os.path.join(output_dir, f"{symbol.replace('.', '_')}.png")

    mpf.plot(
        plot_df,
        type="candle",
        mav=(5, 20, 60),
        volume=True,
        addplot=ap,
        panel_ratios=(3, 1, 1),
        title=title,
        style=style,
        figsize=(14, 9),
        savefig=dict(fname=filepath, dpi=150, bbox_inches="tight"),
    )

    return filepath


# ──────────────────────────────────────────────
# 6. 单只股票完整扫描
# ──────────────────────────────────────────────

def scan_one(symbol: str, name: str, output_dir: str, gen_chart: bool = True) -> dict:
    try:
        df = yf.download(symbol, period="18mo", progress=False, auto_adjust=True)
    except Exception as e:
        return {"symbol": symbol, "name": name, "error": str(e)}

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty or len(df) < 60:
        return {"symbol": symbol, "name": name, "error": "数据不足"}

    df = compute_indicators(df)
    sig = scan_signals(df)
    rp = risk_params(df)

    chart_path = ""
    if gen_chart:
        chart_path = generate_chart(symbol, name, df, sig["signals"], output_dir)

    # 近 5 日涨跌
    c = df["Close"]
    chg_5d = round((float(c.iloc[-1]) / float(c.iloc[-6]) - 1) * 100, 2) if len(c) > 6 else 0
    chg_20d = round((float(c.iloc[-1]) / float(c.iloc[-21]) - 1) * 100, 2) if len(c) > 21 else 0

    # 近期放量情况
    vol_ratio = round(float(df["Volume"].iloc[-1]) / (float(df["VOL_MA20"].iloc[-1]) + 1), 2)

    return {
        "symbol": symbol,
        "name": name,
        "signals": sig["signals"],
        "volume_burst": sig["volume_burst"],
        "tech_score": sig["tech_score"],
        "risk": rp,
        "chg_5d": chg_5d,
        "chg_20d": chg_20d,
        "vol_ratio": vol_ratio,
        "chart": chart_path,
        "has_signal": len(sig["signals"]) > 0,
    }


# ──────────────────────────────────────────────
# 7. 报告生成
# ──────────────────────────────────────────────

def render_card(r: dict) -> str:
    """渲染单只股票的交易卡片"""
    rp = r["risk"]
    sig_str = " + ".join(r["signals"]) if r["signals"] else "无"
    vol_tag = " [放量]" if r["volume_burst"] else ""

    lines = [
        f"### {r['name']}（{r['symbol']}）  技术评分: {r['tech_score']}/100",
        "",
        f"**信号**: {sig_str}{vol_tag}",
        f"**现价**: {rp['price']}  |  **RSI**: {rp['rsi']}  |  **5日涨跌**: {r['chg_5d']}%  |  **20日涨跌**: {r['chg_20d']}%",
        f"**均线**: MA5={rp['ma5']} | MA20={rp['ma20']} | MA60={rp['ma60']}",
        f"**52周**: 高={rp['high_52w']}  低={rp['low_52w']}  |  **量比**: {r['vol_ratio']}",
        "",
        "| 项目 | 价格 | 幅度 |",
        "|------|------|------|",
        f"| 建议仓位 | — | {rp['position_pct']}% |",
        f"| 止损 | {rp['stop_loss']} | {rp['stop_loss_pct']}% |",
        f"| 止盈 | {rp['take_profit']} | +{rp['take_profit_pct']}% |",
        f"| 暴跌保护 | {rp['crash_line']} | 单日跌>{rp['trailing_atr']}×1.5 |",
        f"| 回撤保护 | 高点回落 {rp['trailing_atr']} | — |",
    ]

    if r["chart"]:
        lines.append(f"\n![盘面图]({os.path.basename(r['chart'])})")

    return "\n".join(lines)


def render_report(market: dict, results: list, date_str: str) -> str:
    with_signal = sorted([r for r in results if r.get("has_signal")], key=lambda x: -x["tech_score"])
    no_signal = sorted([r for r in results if not r.get("has_signal") and "error" not in r], key=lambda x: -x["tech_score"])
    errors = [r for r in results if "error" in r]

    lines = [
        f"# 每日选股扫描报告 — {date_str}",
        "",
        "## 大盘状态",
        "",
        f"{'✅ 允许开仓' if market['pass'] else '⛔ 暂停开仓（大盘弱势）'}  |  {market['reason']}",
        "",
    ]

    if not market["pass"]:
        lines.append("> **大盘处于 MA60 下方，全局暂停买入。以下信号仅供观察，不建议执行。**")
        lines.append("")

    # ── 有信号的 ──
    lines.append(f"## 今日信号（{len(with_signal)} 只）")
    lines.append("")
    if with_signal:
        for i, r in enumerate(with_signal, 1):
            lines.append(f"---\n")
            lines.append(render_card(r))
            lines.append("")
    else:
        lines.append("今日无买入信号。")
        lines.append("")

    # ── 观察池 ──
    lines.append(f"## 观察池（{len(no_signal)} 只，暂无信号）")
    lines.append("")
    lines.append("| 股票 | 评分 | 现价 | RSI | 5日 | 20日 | 状态 |")
    lines.append("|------|------|------|-----|-----|------|------|")
    for r in no_signal:
        rp = r["risk"]
        status = ""
        if rp["rsi"] < 30:
            status = "超卖"
        elif rp["rsi"] > 70:
            status = "超买"
        elif rp["ma5"] and rp["ma20"] and rp["ma5"] > rp["ma20"]:
            status = "多头排列"
        elif rp["ma5"] and rp["ma20"] and rp["ma5"] < rp["ma20"]:
            status = "空头排列"
        lines.append(f"| {r['name']} | {r['tech_score']} | {rp['price']} | {rp['rsi']} | {r['chg_5d']}% | {r['chg_20d']}% | {status} |")
    lines.append("")

    # ── 错误 ──
    if errors:
        lines.append(f"## 数据异常（{len(errors)} 只）")
        lines.append("")
        for r in errors:
            lines.append(f"- {r['name']}（{r['symbol']}）: {r['error']}")
        lines.append("")

    # ── 选股方法说明 ──
    lines.extend([
        "---",
        "",
        "## 选股思路与操作逻辑",
        "",
        "### 选股六因子",
        "| 因子 | 逻辑 | 含义 |",
        "|------|------|------|",
        "| 20日突破 | 收盘 = 20日内最高 | 趋势确认，创新高后往往继续涨 |",
        "| MA5/20金叉 | 5日均线上穿20日均线 | 短期趋势由空转多 |",
        "| V型反转 | 60日跌>15%后20日涨>8% | 超跌反弹，底部确认 |",
        "| 黄金分割支撑 | 回调至0.618或0.5位 | 技术支撑位企稳 |",
        "| MACD金叉 | DIF上穿DEA | 动能由弱转强 |",
        "| 放量 | 量>1.5倍20日均量 | 增强以上任一信号的可信度 |",
        "",
        "### 操作规则",
        "1. **大盘过滤**：上证 < MA60 → 不开新仓",
        "2. **信号确认**：至少 1 个因子触发 + 技术评分 > 50",
        "3. **仓位管理**：ATR 反波动率仓位，波动大→仓位小",
        "4. **三层风控**：止损/止盈/回撤保护，全部基于 ATR 计算",
        "5. **卖出优先**：先检查持仓止盈止损，再看新买入信号",
        "",
        "> 本报告为技术层扫描结果（Layer B）。完整两层决策需叠加 LLM 宏观研判（Layer A）。",
    ])

    return "\n".join(lines)


# ──────────────────────────────────────────────
# 8. 主程序
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="每日选股扫描器")
    parser.add_argument("--symbols", nargs="+", help="指定股票代码，如 002460.SZ 000831.SZ")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--no-chart", action="store_true", help="不生成盘面图")
    parser.add_argument("--json", action="store_true", help="仅输出 JSON")
    args = parser.parse_args()

    date_str = datetime.now().strftime("%Y-%m-%d")
    script_dir = Path(__file__).parent
    output_dir = args.output_dir or str(script_dir / "output" / date_str)
    os.makedirs(output_dir, exist_ok=True)

    # 确定股票池
    if args.symbols:
        watchlist = {s: s.split(".")[0] for s in args.symbols}
    else:
        watchlist = DEFAULT_WATCHLIST

    # 大盘过滤
    print("🔍 检查大盘状态...", file=sys.stderr)
    mkt = market_filter()
    print(f"   {mkt['reason']}", file=sys.stderr)

    # 逐只扫描
    results = []
    total = len(watchlist)
    for i, (sym, name) in enumerate(watchlist.items(), 1):
        print(f"📊 [{i}/{total}] {name}({sym})...", file=sys.stderr)
        r = scan_one(sym, name, output_dir, gen_chart=not args.no_chart)
        results.append(r)

    # 输出
    if args.json:
        output = {"date": date_str, "market": mkt, "stocks": results}
        json_path = os.path.join(output_dir, "scan_result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        report = render_report(mkt, results, date_str)
        md_path = os.path.join(output_dir, "daily_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(report)

        # 同时输出 JSON 供 LLM 消费
        output = {"date": date_str, "market": mkt, "stocks": results}
        json_path = os.path.join(output_dir, "scan_result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    # 摘要
    sig_count = sum(1 for r in results if r.get("has_signal"))
    print(f"\n✅ 扫描完成: {total} 只股票, {sig_count} 只有信号", file=sys.stderr)
    print(f"📁 输出目录: {output_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
