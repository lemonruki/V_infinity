# W2 预登记（开工令 SO-20261012-01）

**本文件在计算任何真实数据之前提交；提交以后，下面的特征名单、顺序、方向和全部口径都不再修改。**
它的提交哈希写进研究 PR。

## 0 依据与数据

- 开工令：SO-20261012-01（审查方 2026-10-12 16:00，合并定稿）；预算授权：`AUTH:W2-BUDGET-58`（用户 15:58 签发）。
- 数据：私有仓库 `lemonruki/V_infinity_data` 提交 fc3b64a；MANIFEST sha256
  `9881368ec89edfbc783af088793feb7a75de666dff5444bf2a0cfeaa1d70efbc`；导出代码 65ddaff。
  每次加载经 `vinf.data.snapshot` 并先过 `verify`。数据、派生网格、逐股结果都不提交到代码仓库。
- 代码：分支 `claude/w2-elimination`，W2 流水线所在的提交 **989e50f**（`research_pipeline.run_w2`，`scripts/research_run.py --stage w2`）。
- 只用 2020-01-02..2023-12-29 的数据；**W2 只用决策日 ≤ 20211231 的行，远期收益的标签也不越过 20211231**。

## 1 此前是否已有 W2 试验

- 云端：没有。本会话此前所有运行都是合成数据单元测试，试验记录写在临时文件，不在任何正式台账里。本次使用全新的试验台账
  （会话目录 `/home/user/v_infinity_work/trials.jsonl`，不进代码仓库）。
- 本机：云端看不到本机台账（`out/research/experiments.jsonl`）。如果本机此前对这 58 个特征跑过并登记过 W2，请 Zcode 列出，由审查方裁定。

## 2 试验预算与登记（共 59 条）

| 顺序 | 内容 | family | 条数 |
|---|---|---|---|
| 1 | R3 市场状态校准（阈值只用 2020–2021） | `regime_r3` | 1 |
| 2 | W2 淘汰：下面 58 个特征，**每个特征一条**（study = `W2`，n_configs = 1） | `w2_screen_2020_2021` | 58 |
| | 合计（本周预算 59，授权 `AUTH:W2-BUDGET-58`，没有备用额度） | | **59** |

- W2 的 58 条在 integrity（截断一致性，不计算收益）通过以后、计算任何收益之前一次登记完。
- 预算检查按本周全部家族合计：已用（R3 的 1 条）+ 58 ≤ 59。
- **任何特征运行出错就停**，出错原文进报告，不重跑，不另记试验，由审查方裁定。integrity 不通过时也停，此时不登记 W2 试验。
- sign_prior = 0 的特征定方向**不另记试验**（属于该特征的 W2 试验）。
- W2 的 family 名 `w2_screen_2020_2021` 由我按开工令补上（开工令没有写 W2 的 family）；如审查方要求改名，只改登记用的名字，不改名单与口径。

## 3 58 个特征（登记顺序 = 运行顺序 = 冗余判定的先后顺序）

运行时用 `--features` 显式按下表顺序传入。sign_prior：+1 = 值越大预期越好，−1 = 越小越好，0 = 事先不定方向。

| # | 特征 | 类别 | sign_prior | 回看（交易日） | 版本 |
|---|---|---|---|---|---|
| 1 | `mom_5` | price_volume | -1 | 5 | 1 |
| 2 | `mom_20` | price_volume | -1 | 20 | 1 |
| 3 | `mom_60` | price_volume | -1 | 60 | 1 |
| 4 | `mom_120` | price_volume | +1 | 120 | 1 |
| 5 | `rev_1` | price_volume | -1 | 1 | 1 |
| 6 | `vol_20` | price_volume | -1 | 21 | 1 |
| 7 | `vol_60` | price_volume | -1 | 61 | 1 |
| 8 | `downside_vol_20` | price_volume | -1 | 21 | 1 |
| 9 | `skew_20` | price_volume | -1 | 21 | 1 |
| 10 | `max_ret_20` | price_volume | -1 | 21 | 1 |
| 11 | `amihud_20` | price_volume | +1 | 21 | 1 |
| 12 | `turnover_20` | price_volume | -1 | 20 | 1 |
| 13 | `turn_shock` | price_volume | -1 | 60 | 1 |
| 14 | `log_mv` | price_volume | -1 | 0 | 1 |
| 15 | `overnight_20` | price_volume | -1 | 21 | 1 |
| 16 | `intraday_20` | price_volume | +0 | 20 | 1 |
| 17 | `price_pos_60` | price_volume | +0 | 60 | 1 |
| 18 | `e1_spike_fade` | event | -1 | 11 | 1 |
| 19 | `e2_quiet_accum` | event | +1 | 61 | 1 |
| 20 | `e2_holder_drop` | event | +1 | 0 | 1 |
| 21 | `e3_inst_net_5` | flow_chips | +1 | 5 | 1 |
| 22 | `e3_hot_net_5` | flow_chips | -1 | 5 | 1 |
| 23 | `turnover_rate_20` | price_volume | -1 | 20 | 1 |
| 24 | `volume_ratio_5` | price_volume | -1 | 5 | 1 |
| 25 | `pe_pctl_250` | fundamental | -1 | 250 | 1 |
| 26 | `pb_pctl_250` | fundamental | -1 | 250 | 1 |
| 27 | `lu_streak` | event | -1 | 1 | 1 |
| 28 | `lu_count_20` | event | -1 | 20 | 1 |
| 29 | `lu_break_20` | event | -1 | 20 | 1 |
| 30 | `lu_seal_5` | event | +1 | 5 | 1 |
| 31 | `top10_conc` | flow_chips | +0 | 0 | 1 |
| 32 | `top10_conc_chg` | flow_chips | +0 | 0 | 1 |
| 33 | `ni_yoy` | fundamental | +1 | 0 | 1 |
| 34 | `rev_yoy` | fundamental | +1 | 0 | 1 |
| 35 | `sue_ni` | fundamental | +1 | 0 | 1 |
| 36 | `sue_rev` | fundamental | +1 | 0 | 1 |
| 37 | `margin_bal_chg_5` | flow_chips | -1 | 7 | 1 |
| 38 | `margin_bal_chg_20` | flow_chips | -1 | 22 | 1 |
| 39 | `margin_buy_share_20` | flow_chips | -1 | 22 | 1 |
| 40 | `margin_crowding` | flow_chips | -1 | 2 | 1 |
| 41 | `mf_large_net_5` | flow_chips | +1 | 5 | 1 |
| 42 | `mf_large_net_20` | flow_chips | +1 | 20 | 1 |
| 43 | `mf_elg_net_5` | flow_chips | +1 | 5 | 1 |
| 44 | `mf_small_net_20` | flow_chips | -1 | 20 | 1 |
| 45 | `e6_fcst_upgrade_60` | event | +1 | 60 | 1 |
| 46 | `e6_yoy_ann_60` | event | +1 | 60 | 1 |
| 47 | `e7_insider_net_60` | event | +1 | 60 | 1 |
| 48 | `e8_unlock_ahead` | event | -1 | 0 | 2 |
| 49 | `e9_crowd_chg_10` | flow_chips | -1 | 12 | 1 |
| 50 | `e9_crowd_pctl_250` | flow_chips | -1 | 250 | 1 |
| 51 | `e10_seal_ratio` | event | +1 | 0 | 1 |
| 52 | `e10_high_break` | event | -1 | 5 | 1 |
| 53 | `e11_surv_jump` | event | +1 | 140 | 1 |
| 54 | `e12_repurchase_60` | event | +1 | 60 | 1 |
| 55 | `e13_block_deep_20` | event | -1 | 20 | 1 |
| 56 | `e14_winner_rate` | fundamental | +0 | 1 | 1 |
| 57 | `e14_cost_dev` | fundamental | +0 | 1 | 1 |
| 58 | `e14_dense_dist` | fundamental | +0 | 1 | 1 |

类别：price_volume = 量价，event = 事件，flow_chips = 资金筹码，fundamental = 基本面。
sign_prior = 0 的共 7 个：intraday_20、price_pos_60、top10_conc、top10_conc_chg、e14_winner_rate、e14_cost_dev、e14_dense_dist。

## 4 口径（全部事先固定）

**股票池与时间**：evaluate.default_universe（主板、非 ST、非 S 前缀、当天有成交、未退市、价格 ≥ 2 元、总市值 ≥ 10 亿）；
t 日收盘决策，t+1 日开盘成交；h 日远期收益 = ohfq[t+1+h] / ohfq[t+1] − 1，退市记 −1，出场日晚于 20211231 的为缺失。
中性化：不做（sw_l1 是当前截面，不是 PIT，本次不使用）。

**IC**：每天截面 Spearman 秩相关（有效股票 < 100 的日子不计），主周期 h = 10；另报 h = 1、5、20。

**保守 t**：h = 10 的逐日 IC 序列上，取三种 t 中绝对值最小的那个（带符号）：Newey–West（滞后 2h = 20）、
每 h 天取一个点的不重叠 t、Newey–West（滞后 h − 1 = 9）。

**淘汰规则**（`evaluate.elimination`，只淘汰，不挑选）：
1. |保守 t| < **1.5**，或保守 t 缺失 → **淘汰（weak）**；
2. sign_prior ≠ 0、实际 IC 方向与之相反、且 |保守 t| ≥ 1.5 → **存活（sign_flip）**，标记待审查方复核；
3. 按上表顺序，与更早的、未被淘汰的特征平均截面 Spearman 相关（2020–2021，每 5 天取一次）|ρ| > **0.9** → **淘汰（redundant）**；
4. 其余 → **存活（keep）**。

**方向**：sign_prior ≠ 0 的用 sign_prior；sign_prior = 0 的用 W2 窗口内 h = 10 平均 IC 的符号，用 `sign_freeze.freeze_sign`
写进 `vinf/alpha/frozen_signs.json`（窗口 20200101..20211231，有效 IC 日 ≥ 60，平均 IC 恰好为 0 不冻结）。
**top10_conc、top10_conc_chg 不在云端写**，以 Zcode 本机冻结的结果为准；报告里只给出云端算出的方向作参考。

**逐日多空**：分数 = 方向 × 特征值；每天股票池内分数前 10% 减后 10% 的等权 1 日收益（t+1 开盘到 t+2 开盘）；
有效股票 < 20 只的日子为缺失；只取决策日 ≤ 20211231。

**PBO**：58 个特征的逐日多空收益组成矩阵（行 = W2 窗口内至少一个特征有值的交易日，列 = 特征，缺失保留），
CSCV 切成 **10** 段，取所有 5 段作样本内的组合（252 种）；样本内按 均值 / 标准差 选最好的特征，看它在样本外的相对排名 ω，
λ = logit(ω)，PBO = λ ≤ 0 的比例。

**DSR**：每个特征的逐日多空收益各算一次 deflated Sharpe：试验次数 **N = 58**（固定，不随台账变化），
试验 Sharpe 方差 = 58 个特征逐期 Sharpe 的样本方差；另报逐期 Sharpe 最高的特征的 DSR。

**报告**：只放汇总统计（每个特征的 IC 均值、三种 t、IC 天数、逐日多空年化 Sharpe、DSR、淘汰 / 存活），不放逐股数据；
措辞只用“淘汰 / 存活”和原始统计量；结论由审查方裁定。W3（2022–2023）不在本令范围内，本次不计算。

## 5 运行命令（数据目录与台账都在会话目录，不进代码仓库）

```
# R3（family regime_r3，1 条试验）
python scripts/regime_calibrate.py --family regime_r3 --start-order SO-20261012-01 \
    --data snapshot:/home/user/v_infinity_data --trials /home/user/v_infinity_work/trials.jsonl \
    --freeze --out /home/user/v_infinity_work/r3

# W2（58 条试验）
python scripts/research_run.py --stage w2 --family w2_screen_2020_2021 --start-order SO-20261012-01 \
    --data snapshot:/home/user/v_infinity_data --trials /home/user/v_infinity_work/trials.jsonl \
    --budget 59 --budget-auth AUTH:W2-BUDGET-58 --prereg <本文件的提交> --dsr-n 58 \
    --freeze-skip top10_conc,top10_conc_chg --features mom_5,mom_20,mom_60,mom_120,rev_1,vol_20,vol_60,downside_vol_20,skew_20,max_ret_20,amihud_20,turnover_20,turn_shock,log_mv,overnight_20,intraday_20,price_pos_60,e1_spike_fade,e2_quiet_accum,e2_holder_drop,e3_inst_net_5,e3_hot_net_5,turnover_rate_20,volume_ratio_5,pe_pctl_250,pb_pctl_250,lu_streak,lu_count_20,lu_break_20,lu_seal_5,top10_conc,top10_conc_chg,ni_yoy,rev_yoy,sue_ni,sue_rev,margin_bal_chg_5,margin_bal_chg_20,margin_buy_share_20,margin_crowding,mf_large_net_5,mf_large_net_20,mf_elg_net_5,mf_small_net_20,e6_fcst_upgrade_60,e6_yoy_ann_60,e7_insider_net_60,e8_unlock_ahead,e9_crowd_chg_10,e9_crowd_pctl_250,e10_seal_ratio,e10_high_break,e11_surv_jump,e12_repurchase_60,e13_block_deep_20,e14_winner_rate,e14_cost_dev,e14_dense_dist \
    --out /home/user/v_infinity_work/w2
```
