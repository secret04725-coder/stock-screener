# Stock Screener — A股量化选股系统

一套面向 A 股的量化选股工具，覆盖 **板块资金流排名 → 龙头技术评分 → 个股深度分析 → 回测验证** 全链路。

## 它能做什么

- **板块先行**：对 11 个板块做归一化资金流评分，找到当前最强板块
- **龙头跟进**：在强势板块内，用五维去相关技术评分筛出龙头股
- **个股深度分析**：6 因子信号检测 + MACD/KDJ 结构 + 量价关系 + 买卖点 + 仓位建议
- **回测验证**：信号级 T+1/3/5/10/20 收益统计，带 A 股真实执行约束

## 快速启动

```bash
# 安装依赖
pip install flask tushare pandas numpy matplotlib

# 设置 Tushare token
export TUSHARE_TOKEN=your_token_here

# 启动 Web 看板
python3 app.py
# → http://localhost:5800

# 运行回测
python3 backtester.py --report
```

## 核心设计

| 模块 | 关键点 |
|------|--------|
| 板块评分 | 资金强度 = 净流入/成交额（消除大市值偏差），权重：资金35% + 动量25% + 活跃度20% + 信号密度20% |
| 技术评分 | 五维度独立打分（趋势/动量/MACD/量能/信号），每维 0-20，总分 0-100，去相关不重复计分 |
| 策略桶 | 趋势追随（突破/金叉/MACD金叉）与超跌反转（V反转/黄金分割）分开回测、分开评分 |
| 大盘过滤 | 上证/沪深300/中证500/创业板指 四指数共振，>=2 个站上 MA60 才放行 |
| 仓位模型 | ATR_pct = ATR21/close，仓位 = 2%风险 / (1.5 x ATR_pct)，单票上限 25% |
| 回测引擎 | T+1 买入、涨跌停过滤、佣金万三+印花税千一+滑点千一，分牛熊震荡 x 策略桶统计 |

## 文件结构

```
stock-screener/
├── app.py                  # Flask 后端 + API 路由
├── daily_screener.py       # 技术指标、信号检测、评分、风控
├── backtester.py           # 回测引擎
├── index.html              # Bloomberg 风格三栏前端 (ECharts)
├── 选股系统技术文档_v4.0.md  # 完整技术文档
└── SKILL.md                # Claude Code Skill 定义
```

## API

| 路由 | 方法 | 说明 | 响应时间 |
|------|------|------|----------|
| `/api/sectors` | GET | 板块排名 + 资金流 + 龙头 | ~30-60s（有 5 分钟缓存） |
| `/api/market` | GET | 多指数大盘分析 | ~5s |
| `/api/analyze` | POST | 个股深度分析 | ~5-10s |
| `/api/backtest` | POST | 运行回测 | ~2-10min |
| `/api/stock-pool` | GET | 全 A 股动态池 | ~2s |

## 数据源

[Tushare Pro API](https://tushare.pro/)，需要注册获取 token。接口限流 350ms/次。

## License

MIT
