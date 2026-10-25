# GPT 任务队列 V1（R-20261025-38）

取代任务书第 8 节日程表。**按顺序做，一项完成立即做下一项，不等审查方回复。**审查方批量审查，返工项插回队列最前。

## 0. 通用规则（每项都适用）

**完成即走**：某项满足“完成标准”，就标 `ready_for_review`、写进日报，然后立刻开始下一项。审查方的意见会作为返工项插回队列，你不需要等。

**不要做的事（全局）**：
- 不新增本队列之外的模块、守卫、清单层或审批步骤；
- 对审查方已签收的东西不再复核；
- 代码没变的测试不重跑；
- 不重新采集已有的数据；
- 本队列只要求“记录”的地方，不去追根究底。

**失败处理**：某项的检查没达标，就把未达标的数字、明细和原因分类写清楚，标 `partial`，继续做下一项。不要为了达标反复调整，也不要停下来等。

**只有四类事必须停**：未来信息泄漏；读到 2024 年及以后的数据；写生产库、账本或定时任务；凭据。

**时间盒**：每项后面写了预计工作量。超过 2 倍时，交出已完成部分和 blocked 清单，转做下一项。

**执行分工**：需要全市场或全期间真实运行的步骤，你写好入口脚本（一个 .cmd 加一个 .py）和合成用例，交 Zcode 执行一次。准入门槛：轻量任务 3GB，重型任务 6GB。入口只保留一套检查：单实例锁、禁区、内存门槛、日期上限 20231229。不再叠加票据、批次额度、多层 sha 清单。

**数据边界**：所有读取的日期上限为 20231229。所有输出放在 `D:\stockdb\data_release\mvp_2020_2023_v1\`（发布版）或 `D:\stockdb\review\gpt_queue\<项目号>\`（中间件和报告）。

**口径约定（不必再问）**：
- 主板：代码前缀 60（沪），以及 000、001、002、003（深）。排除 300、301、688、689、北交所。板块按代码判定。
- ST：namechange 中名称含 `ST`（包括 `*ST`）的区间 [start_date, end_date]，两端都包含；end_date 为空表示至今。
- S 前缀：当日名称以 `S` 开头，并且不是 ST。
- 市值：daily_basic.total_mv，单位万元；10 亿 = 100000。
- 价格单位：元；成交量单位：手；成交额单位：千元（以 SCHEMA.md 为准，不一致时登记假设）。

---

## Q1　G2-2 停牌表（约 0.5 天）
**输入**：`review\temporary_reviewer\G2_SIMPLE\raw\*.json`（703 日）、foundation_gap148 批次目录中已下载的 267 日，以及 relay 库中的 daily 表。
**做**：合并成 `suspended.parquet`，字段为 date、code、suspend_type、source（simple 或 gap148）。只保留主板代码。
**检查**：
1. 覆盖：970 个交易日每天都有一个 raw 文件（行数为 0 也算），缺几天就列出几天。
2. 交叉：主板股票在“已上市且未退市”的交易日中，(a) suspend_d 标 S 且日线缺失，(b) suspend_d 标 S 但日线存在，(c) suspend_d 未标但日线缺失。报告三类的计数、占比，各抽 10 个例子。
**完成标准**：parquet 已生成，sha 已记；上面两项检查的数字已报出。**(b)(c) 两类不设达标线，只报告。**
**不要求**：解释每个不一致；联网核对原文。

## Q2　G2-1 每日股票池（约 1 天）
**输入**：stock_basic（L、D、P）、namechange、daily、daily_basic、Q1 的 suspended。
**做**：`universe_daily.parquet`，字段为 date、code、listed、is_st、is_s_prefix、days_since_list、board、traded、close、total_mv、in_pool。
- listed：list_date ≤ date，且 date < delist_date（delist_date 为空表示仍在市）；
- traded：当日有日线、vol > 0、未停牌；
- in_pool：主板 ∧ listed ∧ ¬is_st ∧ ¬is_s_prefix ∧ traded ∧ close ≥ 2 ∧ total_mv ≥ 100000。
**检查**：
1. 2020–2023 年期间退市的主板股票，在其退市日之前都出现在表中（数一下数量）；
2. 抽 30 个退市样本、30 个 ST 变更样本，与 namechange 和 stock_basic 互相核对（表内一致性即可，不要求联网查原文）；
3. 每年日均 in_pool 数量。
**完成标准**：parquet 已生成；三项数字已报出；抽核不一致的逐条列出。
**不要求**：联网查巨潮原文；为 is_s_prefix 单独做研究。

## Q3　G2-3 涨跌停价（约 0.5 天）
**做**：以 stk_limit 的 up_limit、down_limit 为**主源**，并入发布表。另按规则独立计算一份用于核对：主板 10%；ST 5%；四舍五入到分。新股按上市日期分两种规则：2023-04-10 前上市的，首日涨跌幅为 +44% / −36%；2023-04-10 起上市的，前 5 日无涨跌幅。
**检查**：主板在市股票日中，主源与计算值的不一致率；按原因分类计数（新股、ST 切换日、复牌首日、其他）。
**完成标准**：主源字段已并入；不一致率和分类已报出。**不一致率 <0.1% 记为 pass；≥0.1% 记为 partial，列出“其他”类前 50 条，继续做下一项。**
**不要求**：把计算规则修到完全吻合。

## Q4　G2-4 后复权（约 0.5 天）
**做**：hfq_open = open × adj_factor，hfq_close = close × adj_factor，并入发布表。
**检查（全量，不抽样）**：对所有 adj_factor 发生变化的事件，验证 adj_factor_t / adj_factor_{t−1} ≈ close_{t−1} / pre_close_t（Tushare 的 pre_close 已做除权调整）。报告相对误差 ≤0.2% 的事件占比，以及不满足的事件清单。
**完成标准**：字段已并入；占比 ≥98% 记为 pass，否则记为 partial 并列出清单。
**不要求**：逐个对照分红送转原文。

## Q5　G2-5 覆盖报告（约 0.5 天）
**分母**：主板股票 × 交易日，只取 listed 为真的那些日子。
**分类**：present（有日线）、suspended、true_missing（listed 为真、没有日线、也未停牌）。
**完成标准**：按年份报告三类的计数和占比；true_missing <0.5% 记为 pass；不满足就列出前 100 条，记为 partial。

## Q6　G2-6 发布 `mvp_2020_2023_v1`（约 1 天）
**内容**：
- `bars.parquet`：date、code、open、high、low、close、pre_close、vol、amount、up_limit、down_limit、adj_factor、hfq_open、hfq_close、suspended、total_mv、circ_mv、turnover_rate；
- `universe_daily.parquet`（Q2）；`suspended.parquet`（Q1）；
- `fin_income`、`fin_balancesheet`、`fin_cashflow`、`fina_indicator`、`forecast`、`express` 的 parquet：只保留主板，保留原表全部字段，必须包含 ann_date、f_ann_date、update_flag；
- `manifest.json`：每个文件的 sha 和行数、输入表的行数与查询文本、代码 sha、ASSUMPTIONS 编号清单、Q1–Q5 各自的状态（pass 或 partial）及报告路径。
**读接口**：`vinf_release.load(table, family, start, end, fields=None)`。必须传 family；end 超过 20231229 抛错；只读。另写一个 `available_at(df, date)`，财报类按 f_ann_date < date 过滤（公告当天不可用）。
**检查**：读接口的截断一致性测试：任取 20 个日期 t，load(…, end=t) 与 load(…, end=20231229) 再截到 t，结果逐值相同。
**完成标准**：文件和 manifest 齐全，截断测试通过。**Q1–Q5 中有 partial 的也照样发布**，manifest 如实标注。
**不要求**：等 Q1–Q5 全部 pass 才发布。

## Q7　G0-3 .gitignore（约 0.1 天）
**做**：把 ALIGNMENT150 中的 .gitignore 补充片段作为 PR 提到 GitHub main（交 Zcode 用 gh 开 PR）。
**完成标准**：PR 已开出。已跟踪产物移出索引这一步**不做**，放到 MVP 之后。

## Q8　G0-7 运维健康检查脚本（约 0.3 天）
**做**：`ops_health_check.py`，Zcode 在每天 20:15 和 22:12 手动运行（**不新建定时任务**）。
- 可用内存 <4GB：输出 ALERT；
- 影子任务退出码按上交所日历分类：交易日 exit 4 为 `chain_break`（ALERT），非交易日 exit 4 为 `expected_non_trade_day`。
**完成标准**：脚本加上 4 个合成用例（两项各取正常、告警两种情形）全部通过；交 Zcode 开 `[生产]` PR。

## Q9　G0-8 守卫部署方案定稿（约 0.3 天）
**做**：在 DEPLOYMENT_PLAN.md 中，为 D01（-1 语义）、D02（C5 跨树加载）各给出推荐方案和一个备选；部署步骤写成可执行清单。
**完成标准**：文档定稿。部署本身等用户签 AUTH，不在本队列中。

## Q10　G1-1 回测引擎（约 2 天）
**口径**：见任务书第 4 节（t 日收盘决策、t+1 日开盘成交、停牌或一字板阻断、T+1、整手 100 股、每边费率 0.15%、加压档每边 0.3%、持有期内退市记 0、hfq 计价、期末按收盘估值并另报一列可清算估值）。只读 Q6 发布版。
**接口**：`run(signal_fn, config) -> result_dir`。产出 orders、fills、rejections、positions、cash、nav 各一份 parquet，外加 `run_meta.json`（代码 sha、发布版 sha、配置 sha）。
**用例（全部合成）**：未成交买入、未成交卖出、T+1 当日不可卖、整手取整、连续涨停买不进、连续跌停卖不出、停牌跨调仓、持有期内退市、现金不足、同名调权。共 10 个。
**完成标准**：10 个用例全过；在真实发布版上用 F1 配置跑通 2022 年（交 Zcode 执行），产出齐全。

## Q11　G1-3 因果截断（约 0.3 天）
**做**：任取 20 个日期 t，分别截断到 t 运行、全期运行，比较 t 日及以前的 orders，必须完全一致。
**完成标准**：20/20 一致。

## Q12　G1-2 独立参考（约 1.5 天）
**做**：另写一份实现：逐日循环，记账用 Fraction 或 Decimal，不 import Q10 的任何记账、成交、费用函数，只共用发布版的读接口和信号输入。
**轨迹**：F1 跑 2022 年；C1 跑 2021 年；固定随机种子从 in_pool 中每月选 10 只，跑 2020 上半年。
**完成标准**：3 条轨迹逐日比对现金、各股持仓股数、NAV，差异 ≤1e-9。不一致就定位到首个出现差异的日期和事件，修好后再比；修不好就列出，记 partial。

## Q13　回测准入门 admission_check（约 0.3 天）
**做**：`admission_check(result_dir) -> {pass, failures[]}`，检查任务书第 7 节的 4 条（发布版 sha、参考实现 sha、独立对账抽样文件存在且差异 ≤1e-9、头部字段齐全）。
**完成标准**：用例 5 个（全过 1 个，4 条各缺一项的 4 个）全过。

## Q14　G1-4 a/b/c/e 真实差分（约 1 天）
**做**：用已冻结的参考实现，对已落盘的真实结果做逐格差分。a 用三因子重跑的相位输出；b 比较复算、合成器、影子三处的方向；c 用复算的 top-K；e 等 C-1 的结果出来后再做。
**完成标准**：每项交一张差分表（matched、mismatched、not_comparable 的计数和明细）。**mismatched 只需分类，不要求解决。**

## Q15　新旧引擎差分验收（约 1 天；等 Zcode 的 Z1 基线）
**做**：新引擎在 F1、F2、C1、F3 上跑 2020–2023 年，与 Z1 的旧引擎结果比较：逐个调仓日的持仓名单重合率；W2、W3 的最差阶段超额之差；各策略之间排序的 Spearman。
**判定**（R-08）：Spearman ≥0.8 且超额差 <3 个百分点 → 旧结果可继续用于筛选；否则 → 旧结果全部标为“待新引擎复算”。
**完成标准**：判定结果加上支撑数字。

---

## 日报格式（每天一次，越短越好）
| 项 | 状态（todo / doing / ready_for_review / partial / blocked） | 关键数字 | 原件路径 |

不写过程叙述，不写重复声明。
