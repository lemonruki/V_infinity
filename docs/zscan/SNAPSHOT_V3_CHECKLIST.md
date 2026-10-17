# 快照 v3 导出清单（REVIEW_126，先列清单不导出）

## 一、创业板（30 开头）+ 科创板（68 开头）2020-2023 行情网格

> 标注：**只用于横截面排名，不可交易**

| 表 | 字段 | 日期范围 | 预计行数 |
|---|---|---|---|
| daily | ts_code, trade_date, open, close, high, low, pre_close, vol, amount | 20200101-20231229 | 30开头~2900行/日 + 68开头~1240行/日 |
| daily_basic | ts_code, trade_date, turnover_rate, volume_ratio, total_mv, circ_mv | 同上 | 同上 |
| stk_limit | ts_code, trade_date, up_limit, down_limit | 同上 | 同上 |
| adj_factor | ts_code, trade_date, adj_factor | 同上 | 同上 |

## 二、财务三表 + 指数权重（以本机 relay 库实际列名为准，待贴）

| 表 | 用途 | 列名（待查） | 日期范围 |
|---|---|---|---|
| balancesheet | 资产负债表 | 待贴（DESCRIBE） | 待查 |
| cashflow | 现金流量表 | 待贴 | 待查 |
| fina_indicator | 财务指标 | 待贴 | 待查 |
| index_weight | 指数成分权重 | 待贴 | 待查 |

## 三、导出方式

- 由 Claude Code 写导出代码
- 经审查方核对后执行
- 不需要注册表（2020-2023 段为非封存数据）
