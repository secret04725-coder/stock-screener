#!/usr/bin/env python3
"""将 scan_result.json + PNG 盘面图打包成单文件 HTML 报告"""

import base64
import json
import os
import sys
from pathlib import Path

# ── 股票名称映射 ──
NAME_MAP = {
    "002460.SZ": "赣锋锂业", "000831.SZ": "中国稀土", "600111.SS": "北方稀土",
    "002466.SZ": "天齐锂业", "601899.SS": "紫金矿业", "300750.SZ": "宁德时代",
    "002594.SZ": "比亚迪",   "300274.SZ": "阳光电源", "688981.SS": "中芯国际",
    "688041.SS": "海光信息", "002230.SZ": "科大讯飞", "600519.SS": "贵州茅台",
    "000858.SZ": "五粮液",   "600036.SS": "招商银行", "601318.SS": "中国平安",
    "600276.SS": "恒瑞医药", "600760.SS": "中航沈飞", "600893.SS": "航发动力",
    "601668.SS": "中国建筑",
}

def img_to_base64(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def get_name(s):
    return NAME_MAP.get(s.get("symbol", ""), s.get("name", s.get("symbol", "")))

def rsi_class(rsi):
    if rsi <= 20: return "rsi-extreme-low"
    if rsi <= 30: return "rsi-low"
    if rsi >= 80: return "rsi-extreme-high"
    if rsi >= 70: return "rsi-high"
    return ""

def score_color(score):
    if score >= 70: return "#10b981"
    if score >= 50: return "#f59e0b"
    if score >= 30: return "#6b7280"
    return "#ef4444"

def build_html(json_path, img_dir, output_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    date = data["date"]
    mkt = data["market"]
    stocks = data["stocks"]

    sig_stocks = sorted([s for s in stocks if s.get("has_signal")], key=lambda x: -x["tech_score"])
    no_stocks = sorted([s for s in stocks if not s.get("has_signal") and "error" not in s], key=lambda x: -x["tech_score"])

    # ── 预加载图片 ──
    img_cache = {}
    for s in stocks:
        sym = s["symbol"].replace(".", "_")
        png = os.path.join(img_dir, f"{sym}.png")
        if os.path.exists(png):
            img_cache[s["symbol"]] = img_to_base64(png)

    # ── 构建 HTML ──
    signal_cards = ""
    for s in sig_stocks:
        r = s["risk"]
        name = get_name(s)
        sigs = " + ".join(s["signals"])
        vol_tag = '<span class="tag tag-vol">放量</span>' if s.get("volume_burst") else ""
        sc = score_color(s["tech_score"])

        # 信号标签
        sig_tags = "".join(f'<span class="tag tag-signal">{sig}</span>' for sig in s["signals"])

        # 图片
        img_html = ""
        b64 = img_cache.get(s["symbol"], "")
        if b64:
            img_html = f'<div class="chart-wrap"><img src="data:image/png;base64,{b64}" alt="{name}盘面图" /></div>'

        # RSI 标记
        rsi_cls = rsi_class(r["rsi"])
        rsi_label = ""
        if r["rsi"] <= 30: rsi_label = " (超卖)"
        elif r["rsi"] >= 70: rsi_label = " (超买)"

        chg5_cls = "up" if s["chg_5d"] >= 0 else "down"
        chg20_cls = "up" if s["chg_20d"] >= 0 else "down"

        signal_cards += f"""
        <div class="stock-card">
          <div class="card-header">
            <div class="stock-title">
              <h3>{name}<span class="code">{s['symbol']}</span></h3>
              <div class="signal-tags">{sig_tags}{vol_tag}</div>
            </div>
            <div class="score-badge" style="background:{sc}">{s['tech_score']}</div>
          </div>
          <div class="metrics">
            <div class="metric"><span class="label">现价</span><span class="value">{r['price']}</span></div>
            <div class="metric"><span class="label">RSI</span><span class="value {rsi_cls}">{r['rsi']}{rsi_label}</span></div>
            <div class="metric"><span class="label">5日</span><span class="value {chg5_cls}">{'+' if s['chg_5d']>=0 else ''}{s['chg_5d']}%</span></div>
            <div class="metric"><span class="label">20日</span><span class="value {chg20_cls}">{'+' if s['chg_20d']>=0 else ''}{s['chg_20d']}%</span></div>
            <div class="metric"><span class="label">量比</span><span class="value">{s['vol_ratio']}</span></div>
          </div>
          <div class="ma-line">MA5={r['ma5']} | MA20={r['ma20']} | MA60={r['ma60']} | 52周: {r['low_52w']} ~ {r['high_52w']}</div>
          <table class="risk-table">
            <tr><th>项目</th><th>价格</th><th>幅度</th></tr>
            <tr><td>建议仓位</td><td>—</td><td><b>{r['position_pct']}%</b></td></tr>
            <tr class="row-loss"><td>止损</td><td>{r['stop_loss']}</td><td>{r['stop_loss_pct']}%</td></tr>
            <tr class="row-win"><td>止盈</td><td>{r['take_profit']}</td><td>+{r['take_profit_pct']}%</td></tr>
            <tr><td>暴跌保护</td><td>{r['crash_line']}</td><td>单日跌&gt;{r['trailing_atr']}x1.5</td></tr>
            <tr><td>回撤保护</td><td colspan="2">高点回落 {r['trailing_atr']} 出局</td></tr>
          </table>
          {img_html}
        </div>
        """

    # ── 观察池表格 ──
    watch_rows = ""
    for s in no_stocks:
        r = s["risk"]
        name = get_name(s)
        rsi_cls = rsi_class(r["rsi"])
        status = ""
        if r["rsi"] <= 20: status = '<span class="tag tag-oversold">极度超卖</span>'
        elif r["rsi"] <= 30: status = '<span class="tag tag-oversold">超卖</span>'
        elif r["rsi"] >= 70: status = '<span class="tag tag-overbought">超买</span>'
        elif r.get("ma5") and r.get("ma20") and r["ma5"] > r["ma20"]: status = "多头排列"
        elif r.get("ma5") and r.get("ma20") and r["ma5"] < r["ma20"]: status = "空头排列"

        chg5_cls = "up" if s["chg_5d"] >= 0 else "down"
        chg20_cls = "up" if s["chg_20d"] >= 0 else "down"

        # 观察池也可能有图
        img_btn = ""
        b64 = img_cache.get(s["symbol"], "")
        if b64:
            img_btn = f'<a href="#" onclick="toggleImg(this, \'data:image/png;base64,{b64}\'); return false;">查看</a>'

        watch_rows += f"""
        <tr>
          <td><b>{name}</b><span class="code">{s['symbol']}</span></td>
          <td style="color:{score_color(s['tech_score'])}">{s['tech_score']}</td>
          <td>{r['price']}</td>
          <td class="{rsi_cls}">{r['rsi']}</td>
          <td class="{chg5_cls}">{'+' if s['chg_5d']>=0 else ''}{s['chg_5d']}%</td>
          <td class="{chg20_cls}">{'+' if s['chg_20d']>=0 else ''}{s['chg_20d']}%</td>
          <td>{status}</td>
          <td>{img_btn}</td>
        </tr>"""

    mkt_icon = "&#x26D4;" if not mkt["pass"] else "&#x2705;"
    mkt_class = "market-danger" if not mkt["pass"] else "market-ok"
    mkt_warn = ""
    if not mkt["pass"]:
        mkt_warn = '<div class="market-warning">大盘处于 MA60 下方，全局暂停买入。以下信号仅供观察，不建议执行。</div>'

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>每日选股报告 — {date}</title>
<style>
  :root {{
    --bg: #0f1117; --card: #1a1d29; --border: #2a2d3a;
    --text: #e4e4e7; --text2: #a1a1aa; --text3: #71717a;
    --up: #ef4444; --down: #22c55e; --blue: #3b82f6; --amber: #f59e0b;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"SF Pro","PingFang SC","Helvetica Neue",sans-serif; line-height:1.6; padding:20px; }}
  .container {{ max-width:1200px; margin:0 auto; }}

  /* Header */
  .header {{ text-align:center; padding:30px 0 20px; border-bottom:1px solid var(--border); margin-bottom:24px; }}
  .header h1 {{ font-size:28px; font-weight:700; margin-bottom:6px; }}
  .header .date {{ color:var(--text2); font-size:15px; }}

  /* Market Status */
  .market-status {{ padding:16px 20px; border-radius:12px; margin-bottom:24px; display:flex; align-items:center; gap:12px; font-size:16px; font-weight:600; }}
  .market-ok {{ background:#052e16; border:1px solid #166534; color:#4ade80; }}
  .market-danger {{ background:#1c0a0a; border:1px solid #7f1d1d; color:#fca5a5; }}
  .market-warning {{ background:#1c1305; border:1px solid #78350f; color:#fbbf24; padding:12px 16px; border-radius:8px; margin-bottom:24px; font-size:14px; }}

  /* Section */
  .section-title {{ font-size:20px; font-weight:700; margin:32px 0 16px; display:flex; align-items:center; gap:8px; }}
  .section-title .count {{ background:var(--border); color:var(--text2); font-size:13px; padding:2px 10px; border-radius:99px; }}

  /* Stock Card */
  .stock-card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; margin-bottom:20px; }}
  .card-header {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
  .stock-title h3 {{ font-size:20px; font-weight:700; }}
  .stock-title .code {{ color:var(--text3); font-size:13px; margin-left:8px; font-weight:400; }}
  .signal-tags {{ margin-top:6px; display:flex; gap:6px; flex-wrap:wrap; }}
  .tag {{ font-size:12px; padding:3px 10px; border-radius:99px; font-weight:500; }}
  .tag-signal {{ background:#1e3a5f; color:#93c5fd; }}
  .tag-vol {{ background:#3b0f0f; color:#fca5a5; }}
  .tag-oversold {{ background:#052e16; color:#86efac; }}
  .tag-overbought {{ background:#3b0f0f; color:#fca5a5; }}
  .score-badge {{ width:48px; height:48px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:20px; font-weight:800; color:#fff; flex-shrink:0; }}

  /* Metrics row */
  .metrics {{ display:flex; gap:16px; flex-wrap:wrap; margin-bottom:10px; }}
  .metric {{ display:flex; flex-direction:column; min-width:70px; }}
  .metric .label {{ font-size:11px; color:var(--text3); text-transform:uppercase; }}
  .metric .value {{ font-size:16px; font-weight:600; }}
  .ma-line {{ font-size:12px; color:var(--text3); margin-bottom:14px; font-family:monospace; }}

  /* Colors */
  .up {{ color:var(--up); }}
  .down {{ color:var(--down); }}
  .rsi-extreme-low {{ color:#4ade80; font-weight:700; }}
  .rsi-low {{ color:#86efac; }}
  .rsi-high {{ color:#fca5a5; }}
  .rsi-extreme-high {{ color:#ef4444; font-weight:700; }}

  /* Risk Table */
  .risk-table {{ width:100%; border-collapse:collapse; font-size:13px; margin-bottom:14px; }}
  .risk-table th {{ text-align:left; color:var(--text3); padding:6px 8px; border-bottom:1px solid var(--border); font-weight:500; }}
  .risk-table td {{ padding:6px 8px; border-bottom:1px solid var(--border); }}
  .row-loss td {{ color:#fca5a5; }}
  .row-win td {{ color:#86efac; }}

  /* Chart */
  .chart-wrap {{ margin-top:12px; border-radius:10px; overflow:hidden; border:1px solid var(--border); }}
  .chart-wrap img {{ width:100%; display:block; }}

  /* Watch Table */
  .watch-table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  .watch-table th {{ text-align:left; color:var(--text3); padding:10px 8px; border-bottom:1px solid var(--border); font-weight:500; font-size:12px; }}
  .watch-table td {{ padding:10px 8px; border-bottom:1px solid var(--border); }}
  .watch-table tr:hover {{ background:rgba(255,255,255,0.03); }}
  .watch-table .code {{ color:var(--text3); font-size:11px; margin-left:4px; }}
  .watch-table a {{ color:var(--blue); text-decoration:none; font-size:12px; }}

  /* Methodology */
  .method {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:24px; margin-top:32px; }}
  .method h3 {{ font-size:17px; margin-bottom:12px; }}
  .method table {{ width:100%; border-collapse:collapse; font-size:13px; margin:12px 0; }}
  .method th {{ text-align:left; color:var(--text3); padding:6px 8px; border-bottom:1px solid var(--border); }}
  .method td {{ padding:6px 8px; border-bottom:1px solid var(--border); }}
  .method ol {{ padding-left:20px; font-size:14px; }}
  .method ol li {{ margin-bottom:6px; }}

  /* Popup img for watch table */
  .popup-chart {{ margin-top:8px; border-radius:8px; overflow:hidden; border:1px solid var(--border); }}
  .popup-chart img {{ width:100%; display:block; }}

  /* Footer */
  .footer {{ text-align:center; color:var(--text3); font-size:12px; padding:40px 0 20px; border-top:1px solid var(--border); margin-top:40px; }}

  /* Responsive */
  @media (max-width:640px) {{
    body {{ padding:10px; }}
    .metrics {{ gap:10px; }}
    .metric {{ min-width:60px; }}
    .header h1 {{ font-size:22px; }}
  }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>每日选股扫描报告</h1>
    <div class="date">{date} | Layer B 技术扫描</div>
  </div>

  <div class="market-status {mkt_class}">
    <span style="font-size:22px">{mkt_icon}</span>
    <span>{mkt['reason']}</span>
    <span style="margin-left:auto; font-size:14px; opacity:0.8">{'暂停开仓' if not mkt['pass'] else '允许开仓'}</span>
  </div>
  {mkt_warn}

  <div class="section-title">今日信号 <span class="count">{len(sig_stocks)} 只</span></div>
  {signal_cards}

  <div class="section-title">观察池 <span class="count">{len(no_stocks)} 只</span></div>
  <table class="watch-table">
    <tr><th>股票</th><th>评分</th><th>现价</th><th>RSI</th><th>5日</th><th>20日</th><th>状态</th><th>图表</th></tr>
    {watch_rows}
  </table>

  <div class="method">
    <h3>选股思路与操作逻辑</h3>
    <table>
      <tr><th>因子</th><th>逻辑</th><th>含义</th></tr>
      <tr><td>20日突破</td><td>收盘 = 20日内最高</td><td>趋势确认，创新高后往往继续涨</td></tr>
      <tr><td>MA5/20金叉</td><td>5日均线上穿20日均线</td><td>短期趋势由空转多</td></tr>
      <tr><td>V型反转</td><td>60日跌&gt;15%后20日涨&gt;8%</td><td>超跌反弹，底部确认</td></tr>
      <tr><td>黄金分割支撑</td><td>回调至0.618或0.5位</td><td>技术支撑位企稳</td></tr>
      <tr><td>MACD金叉</td><td>DIF上穿DEA</td><td>动能由弱转强</td></tr>
      <tr><td>放量</td><td>量&gt;1.5倍20日均量</td><td>增强以上任一信号的可信度</td></tr>
    </table>
    <h3 style="margin-top:18px">操作规则</h3>
    <ol>
      <li><b>大盘过滤</b>：上证 &lt; MA60 &rarr; 不开新仓</li>
      <li><b>信号确认</b>：至少 1 个因子触发 + 技术评分 &gt; 50</li>
      <li><b>仓位管理</b>：ATR 反波动率仓位 &mdash; 波动大&rarr;仓位小，上限75%</li>
      <li><b>三层风控</b>：止损 / 止盈 / 回撤保护，全部基于 ATR 计算</li>
      <li><b>卖出优先</b>：先检查持仓止盈止损，再看新买入信号</li>
    </ol>
    <p style="color:var(--text3);font-size:12px;margin-top:14px">
      本报告为技术层扫描结果（Layer B）。完整两层决策需叠加 LLM 宏观研判（Layer A）进行新闻/政策/基本面分析。<br>
      风险提示：以上内容不构成投资建议，股市有风险，投资需谨慎。
    </p>
  </div>

  <div class="footer">
    Daily Stock Screener v1.0 &mdash; Abu-style Technical Scanning + LLM Integration<br>
    Powered by yfinance + mplfinance + Claude
  </div>

</div>

<script>
function toggleImg(el, src) {{
  const tr = el.closest('tr');
  let next = tr.nextElementSibling;
  if (next && next.classList.contains('chart-row')) {{
    next.remove();
    return;
  }}
  const newTr = document.createElement('tr');
  newTr.className = 'chart-row';
  newTr.innerHTML = '<td colspan="8"><div class="popup-chart"><img src="' + src + '" /></div></td>';
  tr.after(newTr);
}}
</script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML report generated: {output_path}")


if __name__ == "__main__":
    # 默认路径
    base = Path(__file__).parent
    json_path = sys.argv[1] if len(sys.argv) > 1 else str(base / "output" / "signals" / "scan_result.json")
    img_dir = str(Path(json_path).parent)
    output_path = str(Path(json_path).parent / "report.html")
    build_html(json_path, img_dir, output_path)
