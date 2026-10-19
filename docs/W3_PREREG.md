# W3 预登记：W2 存活特征在 2022–2023 年的逐季滚动检验（开工令 SO-20261012-02 第三阶段）

本文件在任何 W3 真实数据计算之前提交。提交以后不改对象、方向、窗口、阈值；确需修改时另起一份预登记并说明原因，已花的试验照计。

## 1 授权与试验
- 授权 AUTH:FACTORY-LONGRUN-700；family = `w3_rolling_2022_2023`，上限 30。每个对象 1 次试验，运行前由
  `vinf/alpha/longrun.check_stage` 核对，超出即停。任何错误：停止，报告原始错误，不重跑。

## 2 对象与事先固定的方向（共 22 个 + 第二阶段存活者）
| 特征 | 方向 | 来源 |
|---|---|---|
| mom_20 | −1 | sign_prior |
| mom_60 | −1 | sign_prior |
| vol_20 | −1 | sign_prior |
| vol_60 | −1 | sign_prior |
| downside_vol_20 | −1 | sign_prior |
| skew_20 | −1 | sign_prior |
| max_ret_20 | −1 | sign_prior |
| amihud_20 | +1 | sign_prior |
| turnover_20 | −1 | sign_prior |
| turn_shock | −1 | sign_prior |
| intraday_20 | −1 | frozen_signs.json（2020–2021 冻结） |
| e1_spike_fade | −1 | sign_prior |
| e2_holder_drop | +1 | sign_prior |
| e3_inst_net_5 | +1 | sign_prior |
| e3_hot_net_5 | −1 | sign_prior |
| turnover_rate_20 | −1 | sign_prior |
| lu_streak | −1 | sign_prior |
| lu_count_20 | −1 | sign_prior |
| lu_break_20 | −1 | sign_prior |
| lu_seal_5_neg | −1 | 新假设：lu_seal_5 取方向 −1（D-SO1-2；**方向由 2020–2021 年数据决定**；另计 1 次试验） |
| top10_conc_chg | +1 | D-SO1-2（Zcode 本机冻结方向不同时，按本机方向重算，不另计试验） |
| e10_high_break | −1 | sign_prior |

lu_seal_5（方向 +1）本身不进 W3。第二阶段（W2E）存活的事件特征按第 5 节另行检验，各 1 次试验；W2E 判定为
sign_flip 的，方向取 2020–2021 年数据给出的方向并标注。

## 3 窗口与滚动
- 测试段：决策日 20220104..20231229，按自然季度分成 8 个测试块（2022Q1..2023Q4）；出场日不越过 20231229。
- 扩展窗口：每个测试季度的训练段为决策日 20200102 起、到该季度第一个决策日之前 h + 1 行为止（标签不进入测试季度 = purge，
  embargo h = 10 行）。单特征的方向事先固定，训练段不用来改方向；只报告训练段平均 IC 的符号与固定方向是否一致。
- 数据：设计期快照（MANIFEST 校验），不读 2024 年以后任何数据。

## 4 统计与判定（特征）
- 主周期 h = 10；逐日带方向的 rank IC（方向 × IC），股票池为 evaluate.default_universe，截面 < 100 只的日子不计。
- 保守 t = evaluate.conservative_t（NW(2h)、不重叠 t、NW(h−1) 中绝对值最小者）；8 个季度的季度平均 IC。
- **存活**：测试段保守 t ≥ 1.5 **且** 季度平均 IC > 0 的季度 ≥ 5 个；否则**淘汰**（weak_t / unstable_quarters）。
- 另报（不参与判定）：逐日多空（前后各 10%，h = 1）年化 Sharpe；DSR，N = 运行后试验台账的累计试验数（全部家族，含 W2 的 58、
  R3 的 1、本开工令各阶段），试验 Sharpe 方差 = 本阶段各特征逐日多空 Sharpe 的方差。

## 5 判定（第二阶段存活的事件特征）
- 用与 W2E 相同的事件定义和评估器（event_ar_study），窗口换成决策日 20220104..20231229、出场日 ≤ 20231229；
- 主周期 h = 10；可用事件 < 30 → 无法评估；|t| ≥ 1.5 且与方向同号 → 存活；否则淘汰。

## 6 输出
只报“淘汰 / 存活”和原始统计量；W3 存活者是第五阶段组合的输入。
