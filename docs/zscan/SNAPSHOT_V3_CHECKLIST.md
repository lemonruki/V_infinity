# 快照 v3 导出清单（REVIEW_126，先列清单不导出）

## 一、创业板（30 开头）+ 科创板（68 开头）2020-2023 行情网格

> 标注：**只用于横截面排名，不可交易**

| 表 | 字段 | 日期范围 | 预计行数 |
|---|---|---|---|
| daily | ts_code, trade_date, open, close, high, low, pre_close, vol, amount | 20200101-20231229 | ~1450只/日(30) + ~620只/日(68) |
| daily_basic | ts_code, trade_date, turnover_rate, volume_ratio, total_mv, circ_mv | 同上 | 同上 |
| stk_limit | ts_code, trade_date, up_limit, down_limit | 同上 | 同上 |
| adj_factor | ts_code, trade_date, adj_factor | 同上 | 同上 |

## 二、财务三表 + 指数权重（实际列名和日期范围，2026-10-18 查自本机 relay 库）

### balancesheet（资产负债表，152 列）
- **列名**：ts_code, ann_date, f_ann_date, end_date, report_type, comp_type, end_type, total_share, cap_rese, undistr_porfit, surplus_rese, special_rese, money_cap, trad_asset, notes_receiv, ...（共 152 列，完整列表见 PRAGMA table_info 输出）
- **日期范围（ann_date）**：1992-02-23 ~ 2026-09-10（3,935 个日期）
- **总行数**：228,814
- **单位**：元（Tushare 原始口径）

### cashflow（现金流量表，97 列）
- **列名**：ts_code, ann_date, f_ann_date, end_date, comp_type, report_type, end_type, net_profit, finan_exp, c_fr_sale_sg, recp_tax_rends, n_depos_incr_fi, n_incr_loans_cb, n_inc_borr_oth_fi, prem_fr_orig_contr, ...（共 97 列）
- **日期范围（ann_date）**：2006-01-25 ~ 2026-09-11（3,275 个日期）
- **总行数**：231,791
- **单位**：元

### fina_indicator（财务指标，109 列）
- **列名**：ts_code, ann_date, end_date, eps, dt_eps, total_revenue_ps, revenue_ps, capital_rese_ps, surplus_rese_ps, undist_profit_ps, extra_item, profit_dedt, gross_margin, current_ratio, quick_ratio, ...（共 109 列）
- **日期范围（ann_date）**：2014-04-09 ~ 2026-10-17（3,309 个日期）
- **总行数**：447,545
- **单位**：比率/倍数/元每股等混合（按指标名称判断）

### index_weight（指数成分权重，4 列）
- **列名**：index_code, con_code, trade_date, weight
- **日期范围（trade_date）**：2019-12-31 ~ 2026-09-30（82 个月度日期）
- **总行数**：151,700
- **单位**：weight 为百分比（0-100）

## 三、导出方式

- 由 Claude Code 写导出代码
- 经审查方核对后执行
- 不需要注册表（2020-2023 段为非封存数据）
