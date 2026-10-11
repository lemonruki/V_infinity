# -*- coding: utf-8 -*-
"""DATA_CONTRACT：每张表每个字段的单位、口径、可用时刻（A3，ALPHA-READY）。

来源：tushare_relay.db（Tushare 官方 API 拉取）。
生成时间：2026-10-07 21:30（Zcode，基于代码审查与真实数据抽样）。

## 字段单位速查（易错项加粗）

| 表 | 字段 | 单位 | 来源确认 |
|---|---|---|---|
| daily | close/open/high/low | **元（未复权）** | tushare 文档 + relay 直存 |
| daily | vol | **手（1手=100股）** | rebuild.py L70 vol*100→股 |
| daily | amount | **千元** | engine2.py amount*1000→元 |
| daily | pct_chg | % | — |
| adj_factor | adj_factor | 无量纲复权因子 | 后复权=close×adj_factor |
| daily_basic | total_mv | **万元** | engine2.py risk_mv_min_wan=100000=10亿 |
| daily_basic | circ_mv | **万元** | 同上 |
| daily_basic | turnover_rate | %（换手率） | rebuild.py 直接使用 |
| daily_basic | pe/pb/ps | 倍 | — |
| stk_limit | up_limit/down_limit | **元（未复权）** | research_engine 直接对比原始价 |
| dividend | cash_div_tax | **元/股（税前）** | engine2 shares*cash_div_tax |
| dividend | stk_bo_rate | **每股送股比例**（10送10=1.0） | REVIEW_069 更正 |
| dividend | stk_co_rate | **每股转增比例**（10转10=1.0） | 同上 |
| dividend | div_proc | 文本 | 只取"实施" |
| namechange | name | 股票简称 | 前缀 ST/*ST/PT 判定风控 |
| stock_basic | list_status | L/D/P | — |
| index_daily | close/open | **元（未复权指数点）** | regime5 直接使用 |
| income | n_income_attr_p | **元** | 归属净利润 |
| income | total_revenue | **元** | — |
| suspend_d | — | 停牌记录 | — |

## 可用时刻（PIT 规则）

| 表 | 可用时刻 | 说明 |
|---|---|---|
| daily | **当日 16:50 后**（拉取批次） | 收盘后 Tushare 更新 |
| adj_factor | **当日 16:50 后** | 同上 |
| daily_basic | **当日 16:50 后** | 同上 |
| stk_limit | **当日 16:50 后** | 同上 |
| suspend_d | **当日 16:50 后** | — |
| namechange | **公告日（ann_date）** | ST 状态变更需按公告日取 |
| dividend | **公告日（ann_date）** | 除权日（ex_date）为生效日；按 ann_date≤t 取可见版 |
| income | **公告日（ann_date）** | 同一报告期可能有多版本（修订），需按 ann_date 取当时最新 |
| stock_basic | 随时 | 股票列表变动低频 |
| index_daily | **当日 16:50 后** | — |

## 复权口径

- **后复权价** = 未复权价 × adj_factor（hfq）。用于收益率计算。
- **价格水平判断**（涨跌停、一手门槛、<2元过滤、市值）：**必须用未复权价**。
- **分红送转**：除权日生效；现金分红按 cash_div_tax（税前）到账；送转按
  shares *= 1 + bo + co（每股比例，REVIEW_069 更正）。

## 已知问题

| 问题 | 影响 | 状态 |
|---|---|---|
| dividend 表有同日重复行 | 现金分红双计 | 已修：augment_base 去重 |
| income 多版本（749 个报告期） | 用"最新值"会引入未来数据 | P2/P3 必须走按时点接口 |
| 红利税未按持有期差别化 | raw 模式分红偏保守 | 已知，接受 |
| 2016-2019 数据缺失 | 回溯检验不可用 | 回补进行中 |
| 送转公式曾误除 10 | 已修正（REVIEW_069） | 已修 |
"""

# ---- 单元测试数据（真实数据抽样核对单位） ----
# 用 000001（平安银行）2024-06-28 的数据验证
UNIT_TEST_CASES = {
    "daily_close_yuan": {
        "sql": "SELECT close FROM daily WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (5, 15),        # 元（实测 10.15）
        "note": "平安银行 close=10.15 元",
    },
    "daily_vol_shou": {
        "sql": "SELECT vol FROM daily WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (500000, 2000000),  # 手（实测 918,090）
        "note": "平安银行 vol=918090 手",
    },
    "daily_amount_qian": {
        "sql": "SELECT amount FROM daily WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (500000, 5000000),  # 千元（实测 933,948）
        "note": "平安银行 amount=933948 千元 ≈ 9.3 亿元",
    },
    "daily_basic_total_mv_wan": {
        "sql": "SELECT total_mv FROM daily_basic WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (10000000, 30000000),  # 万元（实测 19,697,007）
        "note": "平安银行 total_mv=19697007 万元 ≈ 1970 亿元",
    },
    "dividend_cash_yuan_per_share": {
        "sql": "SELECT cash_div_tax FROM dividend WHERE ts_code='000001.SZ' "
               "AND ex_date>='20240101' AND div_proc='实施' LIMIT 1",
        "expect_range": (0.5, 1.0),     # 元/股（实测 0.719）
        "note": "平安银行 cash_div_tax=0.719 元/股",
    },
    "stk_limit_yuan": {
        "sql": "SELECT up_limit FROM stk_limit WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (10, 13),       # 元（实测 11.14）
        "note": "平安银行 up_limit=11.14 元（close 10.15 × 1.1 ≈ 11.17）",
    },
    "adj_factor_dimensionless": {
        "sql": "SELECT adj_factor FROM adj_factor WHERE ts_code='000001.SZ' AND trade_date='20240628'",
        "expect_range": (100, 150),     # 无量纲（实测 125.049）
        "note": "平安银行 adj_factor=125.049（后复权因子）",
    },
}
