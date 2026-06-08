#!/usr/bin/env python3
"""
每日选股系统 v3.1 — Tushare 数据源
====================================
板块先行 → 龙头跟进 → 深度验证
数据源: Tushare Pro (真实资金流数据)

启动: python app.py
访问: http://localhost:5800
"""

import base64
import io
import json
import os
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import tushare as ts
from flask import Flask, jsonify, request, Response

TUSHARE_TOKEN = "c11a32a990a0e721629e1db8ea934a1363d820ff86c80ec8529a016f"
pro = ts.pro_api(TUSHARE_TOKEN)

ZH_FONTS = ["STHeiti", "Songti SC", "Heiti TC", "PingFang HK", "Arial Unicode MS"]
matplotlib.rcParams["font.sans-serif"] = ZH_FONTS
matplotlib.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from daily_screener import compute_indicators, scan_signals, risk_params

app = Flask(__name__)

# ──────────────────────────────────────────────
# Tushare 数据层
# ──────────────────────────────────────────────

# tushare 限流: 每分钟约200次, 单次间隔 > 300ms 较安全
_last_api_call = 0

# 板块数据缓存（有效期 5 分钟）
_sectors_cache = {"data": None, "ts": 0}
_CACHE_TTL = 300  # 秒

def _rate_limit():
    global _last_api_call
    elapsed = time.time() - _last_api_call
    if elapsed < 0.35:
        time.sleep(0.35 - elapsed)
    _last_api_call = time.time()


def _ts_code(symbol: str) -> str:
    """内部格式(.SS) → tushare格式(.SH)"""
    return symbol.replace(".SS", ".SH")


def _intern_code(ts_code: str) -> str:
    """tushare格式(.SH) → 内部格式(.SS)"""
    return ts_code.replace(".SH", ".SS")


def fetch_daily(symbol: str, months: int = 18) -> pd.DataFrame:
    """获取个股日线 OHLCV，返回标准格式 DataFrame (Date index, Open/High/Low/Close/Volume)"""
    _rate_limit()
    ts_code = _ts_code(symbol)
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=months * 31)).strftime("%Y%m%d")

    try:
        df = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
    except Exception as e:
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
    # tushare vol 单位是手(100股), 转为股
    df["Volume"] = df["Volume"] * 100
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    return df


def fetch_index_daily(ts_code: str = "000001.SH", months: int = 6) -> pd.DataFrame:
    """获取指数日线"""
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
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    return df


def fetch_moneyflow(symbol: str, days: int = 10) -> pd.DataFrame:
    """获取个股资金流向 (大单/中单/小单/超大单 买卖额, 净流入)"""
    _rate_limit()
    ts_code = _ts_code(symbol)
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")

    try:
        df = pro.moneyflow(ts_code=ts_code, start_date=start, end_date=end)
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.sort_values("trade_date").reset_index(drop=True)
    return df.head(days)


def fetch_daily_basic(symbol: str) -> dict:
    """获取个股最新基本面指标 (PE/PB/市值/换手率)"""
    _rate_limit()
    ts_code = _ts_code(symbol)

    try:
        df = pro.daily_basic(ts_code=ts_code, fields="ts_code,trade_date,pe_ttm,pb,total_mv,circ_mv,turnover_rate,dv_ratio")
        if df is not None and not df.empty:
            row = df.iloc[0]
            return {
                "pe": round(float(row["pe_ttm"]), 1) if pd.notna(row.get("pe_ttm")) else None,
                "pb": round(float(row["pb"]), 2) if pd.notna(row.get("pb")) else None,
                "market_cap": round(float(row["total_mv"]) / 10000, 0) if pd.notna(row.get("total_mv")) else None,  # 万元→亿元
                "circ_mv": round(float(row["circ_mv"]) / 10000, 0) if pd.notna(row.get("circ_mv")) else None,
                "turnover_rate": round(float(row["turnover_rate"]), 2) if pd.notna(row.get("turnover_rate")) else None,
                "dividend_yield": round(float(row["dv_ratio"]), 2) if pd.notna(row.get("dv_ratio")) else None,
            }
    except Exception:
        pass
    return {}


def fetch_batch_daily(symbols: list, months: int = 3) -> dict:
    """批量获取多只股票日线数据，返回 {symbol: DataFrame}"""
    result = {}
    for sym in symbols:
        df = fetch_daily(sym, months)
        if not df.empty and len(df) >= 20:
            result[sym] = df
    return result


# ──────────────────────────────────────────────
# 板块定义
# ──────────────────────────────────────────────
SECTORS = {
    "资源周期": {
        "stocks": ["002460.SZ","000831.SZ","600111.SS","002466.SZ","601899.SS","601600.SS","601088.SS","600028.SS","601857.SS"],
        "color": "#f59e0b",
    },
    "新能源": {
        "stocks": ["300750.SZ","002594.SZ","300274.SZ","601012.SS","600438.SS","300014.SZ"],
        "color": "#22c55e",
    },
    "半导体": {
        "stocks": ["688981.SS","688041.SS","002371.SZ","688012.SS","603501.SS","688256.SS","603986.SS"],
        "color": "#6366f1",
    },
    "AI科技": {
        "stocks": ["002230.SZ","688111.SS","603019.SS","000977.SZ","002415.SZ","000063.SZ","600941.SS"],
        "color": "#3b82f6",
    },
    "消费白酒": {
        "stocks": ["600519.SS","000858.SZ","603288.SS","600887.SS","000568.SZ","000333.SZ","600809.SS"],
        "color": "#ec4899",
    },
    "金融": {
        "stocks": ["600036.SS","601318.SS","600030.SS","300059.SZ","601166.SS","601398.SS"],
        "color": "#a78bfa",
    },
    "医药": {
        "stocks": ["600276.SS","300760.SZ","600436.SS","000538.SZ"],
        "color": "#14b8a6",
    },
    "军工": {
        "stocks": ["600760.SS","600893.SS","002179.SZ","000768.SZ"],
        "color": "#ef4444",
    },
    "地产基建": {
        "stocks": ["601668.SS","601390.SS","600048.SS","000002.SZ"],
        "color": "#78716c",
    },
    "汽车家电": {
        "stocks": ["601633.SS","000625.SZ","000651.SZ","600690.SS"],
        "color": "#06b6d4",
    },
    "公用事业": {
        "stocks": ["601985.SS","600900.SS","002352.SZ","601888.SS"],
        "color": "#84cc16",
    },
}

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

# ──────────────────────────────────────────────
# 辅助
# ──────────────────────────────────────────────

def normalize_symbol(query: str):
    q = query.strip()
    for sym, name in STOCK_DB.items():
        if name == q:
            return sym, name
    raw = q.upper().replace(".SZ","").replace(".SS","").replace(".SH","").replace(".BJ","")
    if raw.isdigit() and len(raw) == 6:
        if raw.startswith(("0","3")): sym = f"{raw}.SZ"
        elif raw.startswith("6"): sym = f"{raw}.SS"
        else: sym = f"{raw}.SZ"
        return sym, STOCK_DB.get(sym, raw)
    if "." in q.upper():
        s = q.upper().replace(".SH", ".SS")
        return s, STOCK_DB.get(s, s.split(".")[0])
    return q, q


def _safe_float(val, default=0.0):
    try:
        v = float(val)
        return v if not np.isnan(v) else default
    except (TypeError, ValueError):
        return default


# ──────────────────────────────────────────────
# KDJ 指标
# ──────────────────────────────────────────────

def compute_kdj(df: pd.DataFrame, n=9, m1=3, m2=3) -> pd.DataFrame:
    low_n = df["Low"].rolling(n).min()
    high_n = df["High"].rolling(n).max()
    rsv = (df["Close"] - low_n) / (high_n - low_n + 1e-10) * 100

    k = pd.Series(50.0, index=df.index, dtype=float)
    d = pd.Series(50.0, index=df.index, dtype=float)

    for i in range(1, len(df)):
        if pd.isna(rsv.iloc[i]):
            k.iloc[i] = k.iloc[i-1]
            d.iloc[i] = d.iloc[i-1]
        else:
            k.iloc[i] = (2/3) * k.iloc[i-1] + (1/3) * rsv.iloc[i]
            d.iloc[i] = (2/3) * d.iloc[i-1] + (1/3) * k.iloc[i]

    j = 3 * k - 2 * d
    df["KDJ_K"] = k
    df["KDJ_D"] = d
    df["KDJ_J"] = j
    return df


# ──────────────────────────────────────────────
# MACD/KDJ 结构分析
# ──────────────────────────────────────────────

def macd_structure_analysis(df: pd.DataFrame) -> dict:
    macd = df["MACD"]
    signal = df["MACD_S"]
    hist = df["MACD_H"]
    c = df["Close"]

    result = {"cross": None, "divergence": None, "zero_axis": None, "bars_trend": None}

    if len(macd) >= 2:
        m1, m0 = _safe_float(macd.iloc[-2]), _safe_float(macd.iloc[-1])
        s1, s0 = _safe_float(signal.iloc[-2]), _safe_float(signal.iloc[-1])
        if m0 > s0 and m1 <= s1: result["cross"] = "金叉"
        elif m0 < s0 and m1 >= s1: result["cross"] = "死叉"

    m_now = _safe_float(macd.iloc[-1])
    result["zero_axis"] = "零轴上方（多头区域）" if m_now > 0 else "零轴下方（空头区域）"

    if len(hist) >= 5:
        bars = [_safe_float(hist.iloc[i]) for i in range(-5, 0)]
        if bars[-1] > bars[-2] > bars[-3]: result["bars_trend"] = "柱状连续放大"
        elif bars[-1] < bars[-2] < bars[-3]: result["bars_trend"] = "柱状连续缩小"
        elif bars[-1] > 0 and bars[-2] < 0: result["bars_trend"] = "柱状翻红"
        elif bars[-1] < 0 and bars[-2] > 0: result["bars_trend"] = "柱状翻绿"
        else: result["bars_trend"] = "柱状震荡"

    if len(c) >= 60:
        recent_c = c.iloc[-60:]
        recent_m = macd.iloc[-60:]
        c_min_idx = recent_c.idxmin()
        if len(c) >= 30:
            c_min_30 = c.iloc[-30:].min()
            c_min_60 = recent_c.min()
            m_at_60 = _safe_float(recent_m.loc[c_min_idx]) if c_min_idx in recent_m.index else 0
            m_at_30_idx = c.iloc[-30:].idxmin()
            m_at_30 = _safe_float(recent_m.loc[m_at_30_idx]) if m_at_30_idx in recent_m.index else 0
            if float(c_min_30) <= float(c_min_60) * 1.02 and m_at_30 > m_at_60 + 0.01:
                result["divergence"] = "底背离（价格新低但MACD未新低，反弹信号）"

            c_max_idx = recent_c.idxmax()
            c_max_30 = c.iloc[-30:].max()
            c_max_60 = recent_c.max()
            m_at_60h = _safe_float(recent_m.loc[c_max_idx]) if c_max_idx in recent_m.index else 0
            m_at_30h_idx = c.iloc[-30:].idxmax()
            m_at_30h = _safe_float(recent_m.loc[m_at_30h_idx]) if m_at_30h_idx in recent_m.index else 0
            if float(c_max_30) >= float(c_max_60) * 0.98 and m_at_30h < m_at_60h - 0.01:
                result["divergence"] = "顶背离（价格新高但MACD未新高，回调信号）"

    return result


def kdj_structure_analysis(df: pd.DataFrame) -> dict:
    if "KDJ_K" not in df.columns:
        return {"cross": None, "zone": None, "divergence": None, "j_extreme": None}

    k = df["KDJ_K"]
    d = df["KDJ_D"]
    j = df["KDJ_J"]
    result = {"cross": None, "zone": None, "divergence": None, "j_extreme": None}

    if len(k) >= 2:
        k1, k0 = _safe_float(k.iloc[-2]), _safe_float(k.iloc[-1])
        d1, d0 = _safe_float(d.iloc[-2]), _safe_float(d.iloc[-1])
        if k0 > d0 and k1 <= d1: result["cross"] = "KDJ金叉"
        elif k0 < d0 and k1 >= d1: result["cross"] = "KDJ死叉"

    j_now = _safe_float(j.iloc[-1])
    k_now = _safe_float(k.iloc[-1])
    if j_now > 100: result["zone"] = "超买区（J>100）"
    elif j_now < 0: result["zone"] = "超卖区（J<0）"
    elif k_now > 80: result["zone"] = "高位区（K>80）"
    elif k_now < 20: result["zone"] = "低位区（K<20）"
    else: result["zone"] = "中间区域"

    if j_now > 100: result["j_extreme"] = f"J值 {j_now:.0f}，超买极端，短期回调概率大"
    elif j_now < 0: result["j_extreme"] = f"J值 {j_now:.0f}，超卖极端，短期反弹概率大"

    return result


# ──────────────────────────────────────────────
# 深度分析函数
# ──────────────────────────────────────────────

def volume_price_analysis(df: pd.DataFrame) -> dict:
    c = df["Close"]
    v = df["Volume"]
    vol_ma5 = _safe_float(df["VOL_MA5"].iloc[-1], 1)
    vol_ma20 = _safe_float(df["VOL_MA20"].iloc[-1], 1)
    vol_now = _safe_float(v.iloc[-1])

    vol_ratio = round(vol_now / (vol_ma20 + 1), 2)
    vol_ratio_5 = round(vol_ma5 / (vol_ma20 + 1), 2)

    if vol_ratio_5 > 1.3: vol_trend = "持续放量"
    elif vol_ratio_5 > 1.0: vol_trend = "温和放量"
    elif vol_ratio_5 > 0.7: vol_trend = "平量"
    else: vol_trend = "持续缩量"

    chg5 = (float(c.iloc[-1]) / float(c.iloc[-6]) - 1) if len(c) > 6 else 0
    if chg5 > 0.02: price_dir = "上涨"
    elif chg5 < -0.02: price_dir = "下跌"
    else: price_dir = "横盘"

    combo_map = {
        ("持续放量","上涨"): ("放量上涨","量价齐升，多头强势","bullish"),
        ("温和放量","上涨"): ("温和放量上涨","健康上涨，量能配合","bullish"),
        ("平量","上涨"): ("平量上涨","上涨但量能不足","neutral"),
        ("持续缩量","上涨"): ("缩量上涨","量价背离，动能衰减","warning"),
        ("持续放量","下跌"): ("放量下跌","恐慌抛售，短期回避","bearish"),
        ("温和放量","下跌"): ("温和放量下跌","卖压增加，谨慎观望","bearish"),
        ("平量","下跌"): ("缩量阴跌","阴跌未止，等待企稳","bearish"),
        ("持续缩量","下跌"): ("缩量下跌","抛压衰竭，可能接近底部","neutral"),
        ("持续放量","横盘"): ("放量横盘","多空分歧加大","neutral"),
        ("温和放量","横盘"): ("横盘整理","等待方向突破","neutral"),
        ("平量","横盘"): ("缩量横盘","交投清淡","neutral"),
        ("持续缩量","横盘"): ("极度缩量","可能酝酿变盘","neutral"),
    }
    vp_type, desc, sentiment = combo_map.get((vol_trend, price_dir), ("其他","量价不明确","neutral"))

    obv = (np.sign(c.diff()) * v).cumsum()
    obv_chg = float(obv.iloc[-1]) - float(obv.iloc[-20]) if len(obv) > 20 else 0

    return {
        "vol_ratio": vol_ratio, "vol_ratio_5": vol_ratio_5,
        "vol_trend": vol_trend, "price_dir": price_dir,
        "vp_type": vp_type, "description": desc,
        "sentiment": sentiment, "obv_trend": "上升" if obv_chg > 0 else "下降",
    }


def cycle_position_analysis(df: pd.DataFrame) -> dict:
    c = df["Close"]
    price = float(c.iloc[-1])
    c252 = c.iloc[-252:] if len(c) >= 252 else c
    high = float(c252.max())
    low = float(c252.min())
    rng = high - low if high != low else 1
    pct = round((price - low) / rng * 100, 1)

    if pct <= 15: zone, zone_desc = "底部", "52周极低位置，超跌区域"
    elif pct <= 30: zone, zone_desc = "低位", "52周偏低，可能接近底部"
    elif pct <= 50: zone, zone_desc = "中低", "52周中偏低位置"
    elif pct <= 70: zone, zone_desc = "中高", "52周中偏高位置"
    elif pct <= 85: zone, zone_desc = "高位", "52周偏高，注意追高风险"
    else: zone, zone_desc = "顶部", "52周极高，高位风险大"

    ma60 = _safe_float(df["MA60"].iloc[-1], price)
    dist_ma60 = round((price - ma60) / ma60 * 100, 1)

    ma250 = None
    dist_ma250 = None
    if len(c) >= 250:
        ma250 = float(c.rolling(250).mean().iloc[-1])
        dist_ma250 = round((price - ma250) / ma250 * 100, 1)

    mh = df["MACD_H"]
    momentum = "数据不足"
    if len(mh) >= 5:
        bars = [_safe_float(mh.iloc[i]) for i in range(-5, 0)]
        if all(b > 0 for b in bars): momentum = "多头动能持续"
        elif all(b < 0 for b in bars): momentum = "空头动能持续"
        elif bars[-1] > bars[-2] > 0: momentum = "多头动能增强"
        elif bars[-1] < bars[-2] < 0: momentum = "空头动能增强"
        elif bars[-1] > bars[-2]: momentum = "动能转暖"
        else: momentum = "动能转弱"

    return {
        "pct_52w": pct, "zone": zone, "zone_desc": zone_desc,
        "high_52w": round(high, 2), "low_52w": round(low, 2),
        "dist_ma60": dist_ma60,
        "ma250": round(ma250, 2) if ma250 else None,
        "dist_ma250": dist_ma250, "momentum": momentum,
    }


def compute_trade_points(df: pd.DataFrame) -> dict:
    c = df["Close"]
    price = float(c.iloc[-1])
    atr21 = _safe_float(df["ATR21"].iloc[-1], price * 0.03)

    supports = []
    for ma_name in ["MA5", "MA20", "MA60"]:
        val = df[ma_name].iloc[-1]
        if not pd.isna(val) and float(val) < price:
            supports.append({"price": round(float(val), 2), "type": ma_name, "strength": "中"})
    if len(c) >= 60:
        low_20 = float(c.iloc[-60:].rolling(20).min().iloc[-1])
        if low_20 < price:
            supports.append({"price": round(low_20, 2), "type": "20日低点", "strength": "强"})
    if len(c) >= 120:
        h = float(c.iloc[-120:].max())
        l = float(c.iloc[-120:].min())
        g618 = round(h - (h - l) * 0.618, 2)
        g500 = round(h - (h - l) * 0.500, 2)
        if g618 < price:
            supports.append({"price": g618, "type": "0.618回撤", "strength": "强"})
        if g500 < price and abs(g500 - g618) > atr21 * 0.5:
            supports.append({"price": g500, "type": "0.5回撤", "strength": "中"})

    resistances = []
    for ma_name in ["MA5", "MA20", "MA60"]:
        val = df[ma_name].iloc[-1]
        if not pd.isna(val) and float(val) > price:
            resistances.append({"price": round(float(val), 2), "type": ma_name, "strength": "中"})
    if len(c) >= 60:
        high_20 = float(c.iloc[-60:].rolling(20).max().iloc[-1])
        if high_20 > price:
            resistances.append({"price": round(high_20, 2), "type": "20日高点", "strength": "强"})
    if len(c) >= 252:
        h52 = float(c.iloc[-252:].max())
        if h52 > price * 1.03:
            resistances.append({"price": round(h52, 2), "type": "52周高点", "strength": "强"})

    supports = sorted({s["price"]: s for s in supports}.values(), key=lambda x: -x["price"])[:4]
    resistances = sorted({r["price"]: r for r in resistances}.values(), key=lambda x: x["price"])[:4]

    if supports:
        buy_low = supports[0]["price"]
        buy_high = round(buy_low + atr21 * 0.5, 2)
    else:
        buy_low = round(price - atr21, 2)
        buy_high = round(price - atr21 * 0.5, 2)
    if resistances:
        sell_low = resistances[0]["price"]
        sell_high = round(resistances[0]["price"] + atr21, 2) if len(resistances) < 2 else resistances[1]["price"]
    else:
        sell_low = round(price + atr21 * 2, 2)
        sell_high = round(price + atr21 * 3, 2)

    return {
        "supports": supports, "resistances": resistances,
        "buy_range": [buy_low, buy_high], "sell_range": [sell_low, sell_high],
    }


# ──────────────────────────────────────────────
# 真实资金流分析 (Tushare moneyflow)
# ──────────────────────────────────────────────

def stock_moneyflow_summary(symbol: str) -> dict:
    """个股资金流向摘要：主力/散户净流入"""
    mf = fetch_moneyflow(symbol, days=5)
    if mf.empty:
        return {}

    latest = mf.iloc[-1]  # 最新一天 (已排序, 最新在末尾)
    # 大单+超大单 = 主力; 小单+中单 = 散户
    # amount 单位: 万元
    main_buy = _safe_float(latest.get("buy_lg_amount", 0)) + _safe_float(latest.get("buy_elg_amount", 0))
    main_sell = _safe_float(latest.get("sell_lg_amount", 0)) + _safe_float(latest.get("sell_elg_amount", 0))
    retail_buy = _safe_float(latest.get("buy_sm_amount", 0)) + _safe_float(latest.get("buy_md_amount", 0))
    retail_sell = _safe_float(latest.get("sell_sm_amount", 0)) + _safe_float(latest.get("sell_md_amount", 0))

    main_net = round(main_buy - main_sell, 2)
    retail_net = round(retail_buy - retail_sell, 2)
    total_net = round(_safe_float(latest.get("net_mf_amount", 0)), 2)

    # 5日累计
    net_5d = round(sum(_safe_float(row.get("net_mf_amount", 0)) for _, row in mf.iterrows()), 2)
    main_net_5d = 0
    for _, row in mf.iterrows():
        mb = _safe_float(row.get("buy_lg_amount", 0)) + _safe_float(row.get("buy_elg_amount", 0))
        ms = _safe_float(row.get("sell_lg_amount", 0)) + _safe_float(row.get("sell_elg_amount", 0))
        main_net_5d += (mb - ms)
    main_net_5d = round(main_net_5d, 2)

    if main_net > 0:
        flow_dir = "主力流入"
    elif main_net < -500:
        flow_dir = "主力流出"
    else:
        flow_dir = "主力平衡"

    return {
        "main_net": main_net,           # 万元, 当日主力净流入
        "retail_net": retail_net,       # 万元, 当日散户净流入
        "total_net": total_net,         # 万元, 当日总净流入
        "main_net_5d": main_net_5d,     # 万元, 5日主力累计净流入
        "net_5d": net_5d,               # 万元, 5日总累计净流入
        "flow_dir": flow_dir,
    }


# ──────────────────────────────────────────────
# OHLCV 数据（供 ECharts）
# ──────────────────────────────────────────────

def extract_ohlcv(df: pd.DataFrame, limit=120) -> dict:
    plot = df.iloc[-limit:].copy()
    dates = [d.strftime("%Y-%m-%d") if hasattr(d, 'strftime') else str(d) for d in plot.index]

    def to_list(series):
        return [round(_safe_float(v), 3) for v in series]

    ohlcv = {
        "dates": dates,
        "open": to_list(plot["Open"]), "high": to_list(plot["High"]),
        "low": to_list(plot["Low"]), "close": to_list(plot["Close"]),
        "volume": [int(_safe_float(v)) for v in plot["Volume"]],
        "ma5": to_list(plot["MA5"]),
        "ma10": to_list(plot["MA10"]) if "MA10" in plot.columns else [],
        "ma20": to_list(plot["MA20"]), "ma60": to_list(plot["MA60"]),
        "macd": to_list(plot["MACD"]), "macd_s": to_list(plot["MACD_S"]),
        "macd_h": to_list(plot["MACD_H"]),
    }
    if "KDJ_K" in plot.columns:
        ohlcv["kdj_k"] = to_list(plot["KDJ_K"])
        ohlcv["kdj_d"] = to_list(plot["KDJ_D"])
        ohlcv["kdj_j"] = to_list(plot["KDJ_J"])
    return ohlcv


# ──────────────────────────────────────────────
# 大盘分析 (Tushare)
# ──────────────────────────────────────────────

def enhanced_market_analysis() -> dict:
    # 多指数分析
    indices = {
        "上证指数": "000001.SH",
        "沪深300": "000300.SH",
        "中证500": "000905.SH",
        "创业板指": "399006.SZ",
    }
    index_results = {}
    bullish_count = 0

    for name, code in indices.items():
        idx = fetch_index_daily(code, months=6)
        if idx.empty or len(idx) < 60:
            continue
        c = idx["Close"]
        cur = float(c.iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        above_ma60 = cur > ma60
        if above_ma60:
            bullish_count += 1
        chg5 = round((cur / float(c.iloc[-6]) - 1) * 100, 2) if len(c) > 6 else 0
        index_results[name] = {
            "price": round(cur, 2), "ma60": round(ma60, 2),
            "above_ma60": above_ma60, "chg_5d": chg5,
        }

    # 主指标仍以上证为主
    idx = fetch_index_daily("000001.SH", months=6)
    if idx.empty or len(idx) < 60:
        return {"pass": False, "index": None, "ma60": None, "trend": "未知", "advice": "数据不足"}

    c = idx["Close"]
    cur = float(c.iloc[-1])
    ma5 = float(c.rolling(5).mean().iloc[-1])
    ma20 = float(c.rolling(20).mean().iloc[-1])
    ma60 = float(c.rolling(60).mean().iloc[-1])

    # 改进：不仅看上证 MA60，还看多指数共振
    # 至少 2/4 指数站上 MA60 才允许正常操作
    mkt_pass = bullish_count >= 2

    if ma5 > ma20 > ma60: trend = "多头排列"
    elif ma5 < ma20 < ma60: trend = "空头排列"
    elif ma5 > ma20: trend = "短多长空"
    else: trend = "短空长多"

    chg5 = round((cur / float(c.iloc[-6]) - 1) * 100, 2) if len(c) > 6 else 0
    chg20 = round((cur / float(c.iloc[-21]) - 1) * 100, 2) if len(c) > 21 else 0

    c252 = c.iloc[-252:] if len(c) >= 252 else c
    h = float(c252.max())
    l = float(c252.min())
    pct = round((cur - l) / (h - l + 1) * 100, 1)

    # 市场宽度描述
    breadth = f"{bullish_count}/{len(indices)} 指数站上MA60"

    if not mkt_pass:
        if trend == "空头排列":
            advice = f"大盘空头，{breadth}，建议空仓观望"
        else:
            advice = f"大盘偏弱，{breadth}，建议轻仓，不追涨"
    else:
        if bullish_count >= 3:
            advice = f"多指数共振偏多，{breadth}，可正常操作"
        else:
            advice = f"结构性行情，{breadth}，聚焦强势板块"

    return {
        "pass": mkt_pass, "index": round(cur, 2), "ma60": round(ma60, 2),
        "trend": trend, "ma5": round(ma5, 0), "ma20": round(ma20, 0),
        "chg_5d": chg5, "chg_20d": chg20, "pct_52w": pct, "advice": advice,
        "breadth": breadth, "bullish_indices": bullish_count,
        "indices": index_results,
    }


# ──────────────────────────────────────────────
# 板块分析 (Tushare 真实资金流)
# ──────────────────────────────────────────────

def analyze_sector_batch() -> list:
    """批量分析所有板块：OHLCV + 真实资金流"""
    # 收集所有股票
    all_syms = []
    for sec in SECTORS.values():
        all_syms.extend(sec["stocks"])
    all_syms = list(set(all_syms))

    # 批量下载日线
    stock_data = fetch_batch_daily(all_syms, months=3)

    # 批量获取资金流（最近5天）
    moneyflow_data = {}
    for sym in all_syms:
        mf = fetch_moneyflow(sym, days=5)
        if not mf.empty:
            moneyflow_data[sym] = mf

    sectors_result = []
    for sec_name, sec_info in SECTORS.items():
        sec_stocks = sec_info["stocks"]
        chg_5d_list = []
        chg_20d_list = []
        vol_ratios = []
        signal_count = 0
        stock_summaries = []
        sector_net_flow = 0       # 板块当日总净流入 (万元)
        sector_main_flow = 0      # 板块当日主力净流入 (万元)
        sector_net_flow_5d = 0    # 板块5日总净流入 (万元)
        sector_main_flow_5d = 0   # 板块5日主力净流入 (万元)

        for sym in sec_stocks:
            if sym not in stock_data:
                continue
            sdf = stock_data[sym]
            c = sdf["Close"]
            name = STOCK_DB.get(sym, sym)

            price = float(c.iloc[-1])
            chg5 = round((price / float(c.iloc[-6]) - 1) * 100, 2) if len(c) > 6 else 0
            chg20 = round((price / float(c.iloc[-21]) - 1) * 100, 2) if len(c) > 21 else 0
            chg_5d_list.append(chg5)
            chg_20d_list.append(chg20)

            vol_ma20 = sdf["Volume"].rolling(20).mean().iloc[-1]
            vr = round(float(sdf["Volume"].iloc[-1]) / (_safe_float(vol_ma20, 1) + 1), 2)
            vol_ratios.append(vr)

            # 资金流
            stock_mf = {}
            if sym in moneyflow_data:
                mf = moneyflow_data[sym]
                latest = mf.iloc[-1]
                main_buy = _safe_float(latest.get("buy_lg_amount", 0)) + _safe_float(latest.get("buy_elg_amount", 0))
                main_sell = _safe_float(latest.get("sell_lg_amount", 0)) + _safe_float(latest.get("sell_elg_amount", 0))
                main_net = round(main_buy - main_sell, 0)
                total_net = round(_safe_float(latest.get("net_mf_amount", 0)), 0)

                sector_net_flow += total_net
                sector_main_flow += main_net

                # 5日累计
                for _, row in mf.iterrows():
                    sector_net_flow_5d += _safe_float(row.get("net_mf_amount", 0))
                    mb = _safe_float(row.get("buy_lg_amount", 0)) + _safe_float(row.get("buy_elg_amount", 0))
                    ms = _safe_float(row.get("sell_lg_amount", 0)) + _safe_float(row.get("sell_elg_amount", 0))
                    sector_main_flow_5d += (mb - ms)

                stock_mf = {"main_net": main_net, "total_net": total_net}

            # 信号
            try:
                sdf_ind = compute_indicators(sdf.copy())
                sig = scan_signals(sdf_ind)
                has_sig = len(sig["signals"]) > 0
                if has_sig: signal_count += 1
                stock_summaries.append({
                    "symbol": sym, "name": name, "price": round(price, 2),
                    "chg_5d": chg5, "chg_20d": chg20, "vol_ratio": vr,
                    "signals": sig["signals"], "tech_score": sig["tech_score"],
                    "has_signal": has_sig,
                    "moneyflow": stock_mf,
                })
            except Exception:
                stock_summaries.append({
                    "symbol": sym, "name": name, "price": round(price, 2),
                    "chg_5d": chg5, "chg_20d": chg20, "vol_ratio": vr,
                    "signals": [], "tech_score": 0, "has_signal": False,
                    "moneyflow": stock_mf,
                })

        if not chg_5d_list:
            continue

        avg_chg5 = round(np.mean(chg_5d_list), 2)
        avg_chg20 = round(np.mean(chg_20d_list), 2)
        avg_vol = round(np.mean(vol_ratios), 2)
        sector_net_flow = round(sector_net_flow, 0)
        sector_main_flow = round(sector_main_flow, 0)
        sector_net_flow_5d = round(sector_net_flow_5d, 0)
        sector_main_flow_5d = round(sector_main_flow_5d, 0)

        # 板块成交额（用于归一化资金流强度）
        sector_turnover = 0  # 万元
        sector_turnover_ma20 = 0
        for sym in sec_stocks:
            if sym in stock_data:
                sdf = stock_data[sym]
                v = sdf["Volume"]
                c = sdf["Close"]
                # 当日成交额 ≈ 成交量 × 收盘价（近似）
                today_amt = float(v.iloc[-1]) * float(c.iloc[-1]) / 10000  # 万元
                sector_turnover += today_amt
                if len(v) >= 20:
                    ma20_amt = float((v * c).rolling(20).mean().iloc[-1]) / 10000
                    sector_turnover_ma20 += ma20_amt

        # 归一化板块评分
        # 资金强度 = 主力净流入 / 板块成交额（消除大市值偏差）
        if sector_turnover > 0:
            capital_intensity = sector_main_flow_5d / sector_turnover  # 无量纲
            flow_score = min(max(capital_intensity * 500 + 50, 0), 100)
        else:
            flow_score = 50

        # 成交活跃度 = 板块成交额 / 20日均成交额
        if sector_turnover_ma20 > 0:
            turnover_activity = sector_turnover / sector_turnover_ma20
            vol_score = min(turnover_activity * 30, 60)
        else:
            vol_score = min(avg_vol * 30, 40)

        # 动量分：5日涨幅（相对强弱，后续可减去指数收益）
        mom_score = min(max(avg_chg5 * 10 + 50, 0), 100)
        # 信号密度
        sig_score = signal_count / max(len(sec_stocks), 1) * 60
        sector_score = round(flow_score * 0.35 + mom_score * 0.25 + vol_score * 0.2 + sig_score * 0.2, 0)

        # 资金方向 (基于真实数据)
        if sector_main_flow > 5000:
            fund_flow = "主力流入"
        elif sector_main_flow < -5000:
            fund_flow = "主力流出"
        elif sector_net_flow > 2000:
            fund_flow = "小幅流入"
        elif sector_net_flow < -2000:
            fund_flow = "小幅流出"
        else:
            fund_flow = "平衡"

        stock_summaries.sort(key=lambda x: (-x["tech_score"], -x["chg_5d"]))

        sectors_result.append({
            "name": sec_name,
            "color": sec_info["color"],
            "avg_chg_5d": avg_chg5,
            "avg_chg_20d": avg_chg20,
            "avg_vol_ratio": avg_vol,
            "signal_count": signal_count,
            "total_stocks": len(sec_stocks),
            "sector_score": sector_score,
            "fund_flow": fund_flow,
            "net_flow_today": sector_net_flow,         # 万元
            "main_flow_today": sector_main_flow,       # 万元
            "net_flow_5d": sector_net_flow_5d,         # 万元
            "main_flow_5d": sector_main_flow_5d,       # 万元
            "stocks": stock_summaries,
        })

    sectors_result.sort(key=lambda x: -x["sector_score"])
    return sectors_result


# ──────────────────────────────────────────────
# 完整个股分析
# ──────────────────────────────────────────────

def analyze_stock(symbol: str, name: str, include_fundamentals=True) -> dict:
    df = fetch_daily(symbol, months=18)
    if df.empty or len(df) < 60:
        return {"error": f"数据不足（{len(df)}条），无法分析"}

    df = compute_indicators(df)
    df = compute_kdj(df)
    sig = scan_signals(df)
    rp = risk_params(df)

    c = df["Close"]
    chg_5d = round((float(c.iloc[-1]) / float(c.iloc[-6]) - 1) * 100, 2) if len(c) > 6 else 0
    chg_20d = round((float(c.iloc[-1]) / float(c.iloc[-21]) - 1) * 100, 2) if len(c) > 21 else 0
    vol_ratio = round(float(df["Volume"].iloc[-1]) / (_safe_float(df["VOL_MA20"].iloc[-1], 1) + 1), 2)

    trend = "—"
    if rp["ma5"] and rp["ma20"] and rp["ma60"]:
        if rp["ma5"] > rp["ma20"] > rp["ma60"]: trend = "多头排列"
        elif rp["ma5"] < rp["ma20"] < rp["ma60"]: trend = "空头排列"
        elif rp["ma5"] > rp["ma20"]: trend = "短多长空"
        else: trend = "短空长多"

    rsi_status = "中性"
    if rp["rsi"] <= 20: rsi_status = "极度超卖"
    elif rp["rsi"] <= 30: rsi_status = "超卖"
    elif rp["rsi"] >= 80: rsi_status = "极度超买"
    elif rp["rsi"] >= 70: rsi_status = "超买"

    # 深度分析
    vp = volume_price_analysis(df)
    cp = cycle_position_analysis(df)
    tp = compute_trade_points(df)
    macd_struct = macd_structure_analysis(df)
    kdj_struct = kdj_structure_analysis(df)

    # 真实资金流
    mf = stock_moneyflow_summary(symbol)

    # 基本面 (Tushare)
    fundamentals = fetch_daily_basic(symbol) if include_fundamentals else {}

    # OHLCV for ECharts
    ohlcv = extract_ohlcv(df, 120)

    # 综合诊断
    bull_points = []
    bear_points = []

    if sig["signals"]: bull_points.append(f"触发技术信号: {', '.join(sig['signals'])}")
    if rsi_status in ("超卖","极度超卖"): bull_points.append(f"RSI {rp['rsi']} 超卖，反弹概率增加")
    if vp["sentiment"] == "bullish": bull_points.append(f"量价健康: {vp['vp_type']}")
    if cp["zone"] in ("底部","低位"): bull_points.append(f"52周位置 {cp['pct_52w']}%，{cp['zone']}区域")
    if trend == "多头排列": bull_points.append("均线多头排列")
    if macd_struct["divergence"] and "底背离" in macd_struct["divergence"]:
        bull_points.append(f"MACD {macd_struct['divergence']}")
    if macd_struct["cross"] == "金叉": bull_points.append("MACD 金叉")
    if kdj_struct["cross"] == "KDJ金叉": bull_points.append("KDJ 金叉")
    if kdj_struct["j_extreme"] and "反弹" in kdj_struct["j_extreme"]:
        bull_points.append(kdj_struct["j_extreme"])
    if mf.get("main_net", 0) > 3000: bull_points.append(f"当日主力净流入 {mf['main_net']:.0f}万")
    if mf.get("main_net_5d", 0) > 10000: bull_points.append(f"5日主力累计净流入 {mf['main_net_5d']:.0f}万")

    if rsi_status in ("超买","极度超买"): bear_points.append(f"RSI {rp['rsi']} 超买，回调风险增加")
    if vp["sentiment"] == "bearish": bear_points.append(f"量价偏空: {vp['vp_type']}")
    if cp["zone"] in ("顶部","高位"): bear_points.append(f"52周位置 {cp['pct_52w']}%，{cp['zone']}区域")
    if trend == "空头排列": bear_points.append("均线空头排列")
    if macd_struct["divergence"] and "顶背离" in macd_struct["divergence"]:
        bear_points.append(f"MACD {macd_struct['divergence']}")
    if macd_struct["cross"] == "死叉": bear_points.append("MACD 死叉")
    if kdj_struct["cross"] == "KDJ死叉": bear_points.append("KDJ 死叉")
    if kdj_struct["j_extreme"] and "回调" in kdj_struct["j_extreme"]:
        bear_points.append(kdj_struct["j_extreme"])
    if mf.get("main_net", 0) < -3000: bear_points.append(f"当日主力净流出 {abs(mf['main_net']):.0f}万")
    if mf.get("main_net_5d", 0) < -10000: bear_points.append(f"5日主力累计净流出 {abs(mf['main_net_5d']):.0f}万")
    if not sig["signals"]: bear_points.append("暂无技术买入信号")

    return {
        "symbol": symbol, "name": name,
        "signals": sig["signals"], "volume_burst": sig["volume_burst"],
        "tech_score": sig["tech_score"], "risk": rp,
        "chg_5d": chg_5d, "chg_20d": chg_20d,
        "vol_ratio": vol_ratio, "trend": trend,
        "rsi_status": rsi_status, "has_signal": len(sig["signals"]) > 0,
        "ohlcv": ohlcv,
        "deep": {
            "volume_price": vp, "cycle_position": cp,
            "trade_points": tp,
            "macd_structure": macd_struct,
            "kdj_structure": kdj_struct,
        },
        "moneyflow": mf,
        "fundamentals": fundamentals,
        "diagnosis": {"bull": bull_points, "bear": bear_points},
    }


# ──────────────────────────────────────────────
# 路由
# ──────────────────────────────────────────────

@app.route("/")
def index():
    return Response(Path(Path(__file__).parent / "index.html").read_text("utf-8"), mimetype="text/html")

@app.route("/api/stocks")
def api_stocks():
    return jsonify([{"symbol": k, "name": v} for k, v in STOCK_DB.items()])

@app.route("/api/market")
def api_market():
    return jsonify(enhanced_market_analysis())

@app.route("/api/sectors")
def api_sectors():
    now = time.time()
    if _sectors_cache["data"] and (now - _sectors_cache["ts"]) < _CACHE_TTL:
        return jsonify(_sectors_cache["data"])

    sectors = analyze_sector_batch()
    mkt = enhanced_market_analysis()
    result = {"date": datetime.now().strftime("%Y-%m-%d"), "market": mkt, "sectors": sectors}
    _sectors_cache["data"] = result
    _sectors_cache["ts"] = now
    return jsonify(result)

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(force=True)
    q = data.get("query", "").strip()
    if not q:
        return jsonify({"error": "请输入股票代码或名称"}), 400
    symbol, name = normalize_symbol(q)
    result = analyze_stock(symbol, name)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


# ──────────────────────────────────────────────
# 全A股动态选股池
# ──────────────────────────────────────────────

def fetch_full_a_stock_pool() -> list:
    """
    获取全A股列表并过滤：
    - 排除 ST/*ST
    - 排除停牌
    - 排除上市不足一年
    - 排除北交所（.BJ）
    返回 [{ts_code, name, list_date}, ...]
    """
    _rate_limit()
    try:
        df = pro.stock_basic(exchange='', list_status='L',
                            fields='ts_code,symbol,name,area,industry,list_date,market')
    except Exception:
        return []

    if df is None or df.empty:
        return []

    # 排除 ST
    df = df[~df["name"].str.contains("ST", na=False)]
    # 排除北交所
    df = df[~df["ts_code"].str.endswith(".BJ")]
    # 排除上市不足一年
    one_year_ago = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    df = df[df["list_date"] <= one_year_ago]

    return df[["ts_code", "name", "list_date", "industry"]].to_dict("records")


@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    """运行回测（异步触发，返回结果）"""
    try:
        from backtester import run_backtest, render_report
    except ImportError:
        return jsonify({"error": "回测模块未安装"}), 500

    data = request.get_json(force=True) if request.data else {}
    symbols = data.get("symbols", list(STOCK_DB.keys()))
    months = data.get("months", 12)

    result = run_backtest(symbols=symbols, months=months)
    if "error" in result:
        return jsonify(result), 400

    result["report_text"] = render_report(result)
    return jsonify(result)


@app.route("/api/stock-pool")
def api_stock_pool():
    """获取全A股过滤后的动态股票池"""
    pool = fetch_full_a_stock_pool()
    return jsonify({"count": len(pool), "stocks": pool[:200]})  # 前200只


if __name__ == "__main__":
    print("=" * 50)
    print("  每日选股系统 v4.0 — 回测闭环 + 因子验证")
    print("  访问: http://localhost:5800")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5800, debug=False)
