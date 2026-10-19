# SCHEMA：本机数据库与 base 网格（只读口径，2026-10-11 快照）

云端会话写读数据代码前先看这里，**不要猜列名**。所有表在 SQLite 库
`tushare_relay.db`（本机，云端不可见）里，字符存储（TEXT），数值读出后须
`pd.to_numeric(errors="coerce")`。日期一律 `YYYYMMDD` 字符串。
**本文不含任何真实数据行。**

## 一、单位总则（Tushare 官方口径，本项目已核）
- `daily.vol` = **手**（×100 得股）；`daily.amount` = **千元**（×1000 得元）。
- `daily_basic.total_mv` / `circ_mv` = **万元**；`turnover_rate` = %。
- `adj_factor` 无量纲（后复权因子）。
- `dividend.cash_div_tax` = **元/股**（税前每股现金分红）；`stk_bo_rate/co_rate` = 每股送转比例。
- `margin_detail` 各余额列 = **元**（2026-10-12 Zcode 实测更正：600519 20231229 rzye=20,025,777,362 → 200.3 亿元，万元口径会得出 200 万亿元的荒谬值；Tushare 官方文档口径为元）；`top10_holders.hold_amount` = **万股**，`hold_ratio` = %。
- `opt_daily.vol` = 手，`amount` = **万元**，`oi` = 手。
- 指数 `index_daily.vol` = **手**（万手量级的表意按 Tushare 文档，本项目只用其日历，不用其量）。

## 二、表（研究会用到的）
| 表 | 行数 | 日期范围 | 主键（建议） | 关键列（类型全 TEXT） |
|---|---|---|---|---|
| trade_cal | 4,699 | 20150101..20271112 | (exchange, cal_date) | cal_date, is_open('1'/'0'), pretrade_date |
| daily | 11,572,233 | 20150601..20261009 | (ts_code, trade_date) | open/high/low/close/pre_close（元）, pct_chg(%), vol（手）, amount（千元） |
| adj_factor | 12,054,814 | 20150601..20261009 | (ts_code, trade_date) | adj_factor |
| daily_basic | 11,483,138 | 20150601..20261009 | (ts_code, trade_date) | turnover_rate(%), volume_ratio, pe_ttm, pb, total_share（万股）, float_share, free_share, total_mv/circ_mv（万元） |
| stk_limit | 11,827,316 | 20150601..20261009 | (ts_code, trade_date) | up_limit, down_limit（元，当日实际价，非比例） |
| suspend_d | 304,243 | 20150601..20261009 | (ts_code, trade_date) | suspend_timing, suspend_type |
| namechange | 13,861 | 19901201..20260930 | (ts_code, start_date) | name, start_date, end_date, ann_date, change_reason。**ST/S 前缀判定按本表当日历史名称（point-in-time）** |
| namechange_nday | 4,087 | 20191202..20261015 | (ts_code, start_date) | 同上（近端增量） |
| index_daily | 14,919 | 20191202..20261009 | (ts_code, trade_date) | 399001.SZ 等指数日线（本项目用作统一日历源） |
| stock_basic_L / _D / _P | 5,573 / 339 / 0 | 上市/退市状态分表 | (ts_code) | name, industry, list_date, delist_date。**退市股在 _D，别用当前截面（幸存者偏差）** |
| dividend | 219,272 | 20141231..20260930 | (ts_code, end_date, ann_date, div_proc) | div_proc='实施' 才用；ex_date 除权日；cash_div_tax（元/股）, stk_bo_rate/co_rate |
| opt_daily | 24,083,710 | 20150601..20261009 | (ts_code, trade_date) | 8 交易所期权日线；exchange ∈ SSE/SZSE/CFFEX/DCE/CZCE/SHFE/GFEX/INE |
| index_dailybasic | 19,313 | 20150601..20261009 | (ts_code, trade_date) | 7 宽基指数估值（pe/pe_ttm/pb/turnover_rate/总市值万元） |
| daily_info | 55,481 | 20150105..20261009 | (ts_code, trade_date) | 交易所级日统计。**深市 2021-06-18 后细分类停发、只剩 SZ_MAIN/GEM/MARKET 合并类（跨期拼接注意）** |
| top10_holders | 3,283,201 | 19901210..20261009 | (ts_code, end_date, ann_date, holder_name) | hold_amount（万股）, hold_ratio(%), holder_type。**按 ann_date 对齐才 PIT** |
| margin_detail | 6,465,569 | 20150105..20261009 | (ts_code, trade_date) | rzye 融资余额（元）等。**深市 T+1~T+2 发布，用须滞后 ≥2 日** |
| income / balancesheet / cashflow | 233,686 / 228,814 / 231,791 | 至 20260929/20260929/20260929 | (ts_code, end_date, report_type) | 财务三表，列极多（每表 80–170 列）；研究常用：ann_date/f_ann_date（公告日，**PIT 对齐用 ann_date**）, end_date, income.total_revenue/revenue/n_income/n_income_attr_p/basic_eps, balancesheet.total_assets/total_liab/total_hldr_eqy_exc_min_int, cashflow.n_cashflow_act。完整列集用 `PRAGMA table_info(<表>)` 取 |

## 三、`base` 网格（load_base + augment_base 输出；形状一律 T×N）
T=交易日数（升序 YYYYMMDD），N=股票数（6 位裸码升序）。除 `dates/codes/dl_map/dividends` 外都是
`np.ndarray`。NaN 统一含义：**该日该股无行情（停牌/未上市/已退市）或源字段缺失**。
| 键 | 单位 | PIT | 说明 |
|---|---|---|---|
| dates | - | - | 交易日字符串列表（升序） |
| codes | - | - | 6 位裸码 array |
| T, N | - | - | 维度 |
| ohfq / chfq | 元（后复权） | ✅（当日价×当日因子） | 开盘/收盘 × adj_factor |
| dn_h | 元（后复权） | ✅ | 跌停价 × adj_factor |
| one_word_up / one_word_dn | bool | ✅ | 一字涨停/跌停（o==h==l==边线） |
| limit_up_open | bool | ✅ | 开盘 ≥ 涨停价（开盘涨停，买不进） |
| open_le_dn | bool | ✅ | 开盘 ≤ 跌停价（开盘跌停，卖不出） |
| close_lu / close_ld | bool | ✅ | 收盘触涨/跌停 |
| traded | bool | ✅ | 当日有开收盘价 |
| delist | bool | ✅（从退市日起置 True 的状态网格，不回填过去） | 退市状态 |
| dl_map | - | - | {裸码: delist_date} |
| st / s_prefix | bool | ✅（namechange 当日历史名称） | ST / 未股改 S 前缀 |
| raw_open / raw_close | 元（未复权） | ✅ | 原始价（2 元票池、涨跌停对照用） |
| amount | **元**（已从千元 ×1000） | ✅ | 当日成交额 |
| total_mv | **万元** | ✅ | 当日总市值 |
| st_kind | uint8 | ✅ | 0 正常 / 1 ST / 2 *ST・PT・退整 |
| board | int | ✅（静态） | 0 科创板 / 1 创业板 / 2 主板（代码前缀） |
| dividends | list[(j, ex_idx, cash, bo, co)] | ✅（div_proc='实施'） | 除权事件（cash 元/股, bo/co 每股送转） |

## 四、因子仓（parquet，非 SQL）
- `out/factor_store/a1016_v2/month=YYYY-MM/data.parquet`：列 date/code + 7 因子 + score_runner +
  **score_v2（权威分数）**；float32；按月分区。读取须显式 `family`（S10 守卫）。
- `out/factor_store/a1016_inputs/year=YYYY/data.parquet`：7 因子原始值（float64）。

## 五、时间与池的硬约定
- 决策 t 日收盘，成交 t+1 开盘；标签 `ohfq[t+1+h]/ohfq[t+1]−1`。
- t+1 停牌或开盘涨停 → 标签缺失；持有期内退市 → −1；出场日停牌 → 持有期内最后有效开盘价。
- 池：主板（board==2）、st_kind==0、非 S 前缀、traded、未退市、raw_close ≥ 2 元、total_mv ≥ 10 亿（万元口径 1e5）。
- S10 封存：设计段 ≤20231229；2024–2025 须 `check_holdout_access`（一次性）；2026 年 1–9 月已暴露不用于研究。

## 六、PIT 扩展网格（C3a：`vinf/data/pit_grids.py` 的 `PITGrids` 构造，T×N）
决策 t 日收盘后（约 21:35 出计划）。第 t 行只含该时刻已发布的信息；每类的规则写在代码里，并有按时点重放测试。
| 键 | 来源表.列 | 单位 | PIT 规则（第 t 行用到的数据） |
|---|---|---|---|
| turnover_rate / volume_ratio / pe_ttm / pb / circ_mv | daily_basic | % / 倍 / 倍 / 倍 / 万元 | close_t：trade_date = t（假设收盘后入库早于 21:35，待 Zcode 核对） |
| margin_rzye_lag | margin_detail.rzye | 元 | 沪市 trade_date = t 的前 1 个交易日，深市前 2 个交易日（t 日数据 t+1 起发布，深市更晚） |
| margin_rzmre_lag | margin_detail.rzmre（融资买入额；Tushare 官方字段名，待 Zcode 核对） | 元 | 同 margin_rzye_lag |
| mf_buy_sm_amount / mf_sell_sm_amount / mf_buy_lg_amount / mf_sell_lg_amount / mf_buy_elg_amount / mf_sell_elg_amount | moneyflow 同名列（Tushare 官方字段名，待 Zcode 核对并补表结构） | 万元 | close_t：trade_date = t（假设收盘后入库早于 21:35，待 Zcode 核对） |
| top10_ratio / top10_ratio_chg | top10_holders.hold_ratio | % / 百分点 | 报告期首次公告日 ann_date < t（公告日的下一个交易日起）；chg 只和公告时已公告的上一期比 |
| fin_ni_yoy / fin_rev_yoy | income.n_income_attr_p / revenue（`PITGrids.fin_metrics`） | 比例 | 公告日 < t 的最新状态下，最新已知报告期 L 的累计同比 (YTD(L)−YTD(L−4))/\|YTD(L−4)\|；只用当时已公告的数值，更正从更正公告的下一交易日起进入 |
| fin_ni_sue / fin_rev_sue | 同上 | 标准差倍数 | 同上时点；季节性随机游走：单季 sq，d(q)=sq(q)−sq(q−4)，SUE=d(L)/std(d(L−1..L−8))，分母只用公告时已知的历史季度且至少 4 个 |
| touch_lu | daily.high、stk_limit.up_limit（`PITGrids.limit_touch`） | 1/0 | close_t：t 日最高价 ≥ t 日涨停价（原价、按分比较）；与 close_lu 合用得“炸板” |
| ll_fd_amount | limit_list_d.fd_amount（`PITGrids.limit_list`；Tushare 官方表名与字段名，待 Zcode 核对并补表结构） | 元 | close_t：trade_date = t 且 limit='U' 的行（收盘后发布，21:35 前入库的假设待核对）；非涨停股为 NaN。limit 字段 U 涨停 / Z 炸板 / D 跌停分开读，不混用（2026-10-12 裁定；`limit_list(kind="Z"/"D")` 给 ll_z_* / ll_d_*，未进白名单）；炸板类特征用 touch_lu 与 close_lu（价格口径），不用跌停行 |
| ev_fcst_up | forecast.p_change_min / p_change_max（`PITGrids.info_event_grids`；R1b，Tushare 官方表名与字段名，待 Zcode 核对并补表结构） | 百分点 | 只在事件行有值：预告公告日 ann_date 的下一个交易日 = t；值 = 本次预告区间中点 − 同一报告期**更早公告**的上一次预告中点；其余 NaN |
| ev_yoy_ann | express.yoy_net_profit；没有快报时用 forecast.p_change_min（R1b，同上待核对） | % | 只在事件行有值：公告日的下一个交易日 = t；同一天两者都有时用快报 |
| ev_insider_net | stk_holdertrade.change_ratio × (IN +1 / DE −1)（R1b，同上待核对） | 占流通股本 % | 只在事件行有值：公告日的下一个交易日 = t；同一股票同一天多条相加 |
| unlock_ahead_ratio | share_float.float_share ÷ 公告前一交易日的 daily_basic.float_share（均为万股，R1b，待核对；裁定 D-R1b-3；窗口前公告的解禁用 2017 年起窗口前的 float_share 这一列，D-R1b-8） | 占流通盘 % | 已公告（ann_date < t）且解禁日 float_date 落在 [dates[t] − 7 天, dates[t] + 30 天]（自然日）的解禁比例之和；没有为 0 |
| raw_high / raw_low | daily.high / low（`PITGrids.daily_hl`；R1c） | 元（未复权） | close_t：trade_date = t（与 touch_lu 同源） |
| raw_vol | daily.vol（`PITGrids.daily_vol`；因子库，SO-20261012-02；设计期快照 v2 起才有） | 手（未复权） | close_t：trade_date = t（与 raw_high / raw_low 同源）；停牌日 NaN |
| holder_num_chg | stk_holdernumber.holder_num（`PITGrids.holder_number`；R1c，Tushare 官方表名与字段名，待 Zcode 核对并补表结构） | 比例 | 报告期首次公告日 ann_date < t（公告日的下一个交易日起，延续）；= 本期户数 / 公告时已公告的上一期户数 − 1 |
| lhb_inst_net / lhb_hot_net | top_inst.net_buy（exalter = “机构专用” 为机构，其余为游资；`PITGrids.lhb`；R1c，同上待核对） | 元 | 只在事件行有值：上榜日 trade_date 的下一个交易日 = t；同一席位因多个上榜理由重复列出时只算一次 |
| bb_flag / bb_net / bb_sell_dom | top_list.net_amount / amount（不经 PITGrids：`vinf/alpha/zscan_batch3.attach_grids(base, family)` 构造，family 必填，连库前过 `_s10_family_check` 与 `guard_range`；ZSCAN 批次3） | 1/NaN、比例（net_amount ÷ amount）、1/0 | 只在事件行有值：上榜日 trade_date 的下一个交易日 = t（盘后 20:00/22:00 发布）；同一股票同一天多条记录按审查方裁定 (a) 合并（`zscan_batch3.merge_same_day`）：只用单日原因（reason 含“连续三个交易日”的累计类行排除）；amount 与 net_amount 完全相同的单日行去重；仍有多条的取 amount 最大的一条；只有累计类行的日子 bb_* 全部缺失（含 bb_flag）。合并在往后移一个交易日之前做，条数写日志 |
| surv_inst_n | stk_surv（每行一个来访机构；`PITGrids.survey`；R1c2，Tushare 官方表名与字段名，待 Zcode 核对并补表结构） | 家 | 只在事件行有值：调研日 surv_date 的下一个交易日再往后 5 个交易日 = t（没有发布日期，保守滞后） |
| ev_repurchase_amt | repurchase.amount（缺失时 high_limit × vol；只取 proc 含“预案”的公告；R1c2，同上待核对） | 元 | 只在事件行有值：公告日 ann_date 的下一个交易日 = t |
| ev_block_deep_amt（ev_block_deep_n 未进白名单） | block_trade.price / amount 与 daily.close（R1c2，同上待核对） | 元（笔） | 只在事件行有值：交易日 trade_date 的下一个交易日 = t；只计折价 = 成交价 / 当天收盘价 − 1 ≤ −5% 的成交 |
| cyq_winner_rate_lag / cyq_weight_avg_lag / cyq_cost_15pct_lag / cyq_cost_50pct_lag / cyq_cost_85pct_lag | cyq_perf 同名列（R1c2，同上待核对） | % / 元 | trade_date = t 的前 1 个交易日（Tushare 盘后计算、次日才可得） |
| pledge_ratio_lag（未进白名单，只作 E7 事件属性） | pledge_stat.pledge_ratio（R1b，同上待核对） | % | 截止日 end_date 的下一个交易日再往后 5 个交易日起可用，向后延续（没有发布日期，按保守滞后） |
| fin_<字段>、fin_end_date（未进白名单） | income 等 | 原表单位 | 公告日（f_ann_date 优先）< t 的最新一次公告；更正从更正公告的下一个交易日起替换，之前保留首次值，严禁回填；晚到的旧报告期不覆盖新报告期 |
