# Zcode 批量任务单（R-20261025-26）

这三项都是机械执行：不设计标准，不判断结论，只交原件和数字。结论由审查方或 GPT 给出。

## 重型任务排队（同一时间只跑一个）
149 COLLECT_DATA（等 GPT 执行单）> 合成器重跑（等 C-1 验收）> Z1 > Z3。
每个重型任务的条件：可用内存 ≥8GB，无其他重型进程，避开所有禁区，每 30 秒采样一次 RSS 并落盘。

## Z2　E 卡数据可行性普查（轻量，现在就做）
目的：在不计算任何收益的前提下，查清后续 E 卡所需的数据是否齐全、时点字段是否可用。
规则：
- 只读连接（`mode=ro`），**只做聚合查询**（COUNT、MIN、MAX、COUNT DISTINCT、按年 GROUP BY），不导出任何行级数值。
- 所有查询必须带日期上限 ≤ 20231229（按该表的日期字段：trade_date、ann_date 或 end_date）。
- 列名以 docs/SCHEMA.md 为准，不猜；某表在 SCHEMA 中不存在的，记 `absent`。
- 不经 7899 或任何本机数据服务。单进程运行，避开禁区。

对下列每张表，按年（2019–2023）输出：行数、不同代码数、日期最小值和最大值、关键时点字段非空率（ann_date / f_ann_date / disclose_date 等，以 SCHEMA 为准），以及同一自然键重复行占比（例如 (ts_code, end_date, report_type) 重复，可用来判断是否保留了修订版本）。

| E 卡 | 表 |
|---|---|
| E26 盈利质量 | income、balancesheet、cashflow、fina_indicator |
| E6 / E21 业绩预告与披露 | forecast、express、disclose_date |
| E7 / E8 / E12 股东与资本运作 | holdertrade（或 stk_holdertrade）、share_float、repurchase、top10_holders |
| E2 / E3 / E9 / E13 资金与交易披露 | moneyflow、margin_detail、top_list、top_inst、block_trade |
| E20 指数事件 | index_weight，以及任何指数成分或调样相关的表 |
| E23 / E25 生命周期与停复牌 | stock_basic（L/D/P）、namechange、suspend_d |
| E28 风险状态 | stk_limit，以及 ST 相关字段所在的表 |

交付：`D:\stockdb\review\temporary_reviewer\FEASIBILITY_CENSUS_20261025\census.csv`、`census.md`（只排表，不写结论）、使用的全部 SQL 原文、运行日志。

## Z1　旧引擎差分基线（重型）
目的：为 11-14 以后的新旧引擎差分验收提前生成旧引擎一侧的结果，届时不必再排队。
- 对象：F1、F2、C1、F3 四个策略，按 SHADOW_PREREG 的冻结配置（方向、K、H）运行；期间 2020-01-01 .. 2023-12-29；W2、W3 分别报告。
- 用现有旧引擎（replicate_zscan 一脉，记录其 sha）。
- 必须落盘：**每个调仓日的持仓名单**、每日组合收益、对照池收益、每个相位的结果。新引擎要逐日比对持仓，只给收益不够。
- 按 1 次试验登记（family=engine_diff_baseline），结果标为“描述性 / 旧引擎”。
- 交付：输出目录及各文件 sha、run_meta（代码 sha、配置 sha、起止时间、峰值 RSS）。

## Z3　52 个存活因子的相关矩阵（重型，优先级最低）
目的：给 GPT 的 R-13(e) 聚类审计提供一份独立数据，也供 E35/E36 使用。
- W2 期间，每日截面 Spearman，取均值；52×52 矩阵。方向按 `frozen.get(name, +1)`。
- 另输出：按 |相关| ≥0.6、用连通分量聚类的结果（R-14 口径）。
- 交付：矩阵 CSV、聚类 JSON、所用代码原文及 sha、run_meta。
