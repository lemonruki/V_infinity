# 组合网格预登记（开工令 SO-20261012-02 第五阶段）

本文件在任何组合配置的真实数据计算之前提交。提交以后**不加配置、不改取值**；确需修改时另起一份预登记并说明原因，已花的试验照计。
代码：`vinf/alpha/combo.py`（`grid()` 与本文件逐条核对，测试保证一致）。

## 1 授权与试验
- AUTH:FACTORY-LONGRUN-700；family = `combo_grid_2022_2023`，上限 120；本网格共 **103** 个配置，每个 1 次试验，运行前由
  `longrun.check_stage` 核对，超出即停。任何错误：停止，报告原始错误，不重跑。

## 2 输入
- 特征：第三阶段 W3 的存活者 ∪ 第四阶段库内 W3 的存活者，方向用各自预登记里固定的方向（先乘好，再做截面排名），类别：
  主登记表特征用登记表的类别，库公式按来源（alpha101 / alpha191 / alpha158）各为一类。特征集合由两份 W3 结果决定，不再增删。
  第二阶段按事件研究口径检验的事件特征（W3 里的事件部分）没有逐日连续的分数，不进组合网格，只在总表里报告。
  存活特征少于 2 个时不跑网格，报告审查方。
- 数据：设计期快照 v2（Zcode 推送、云端 verify 之后）；决策日 ≥ 20200102（预热段只作特征输入）；不读 2024 年以后任何数据。
- R3 状态：冻结阈值（spec_hash cade5f13878c3503）下的综合状态 risk_on / neutral / risk_off；unknown 记 neutral。

## 3 网格（共 103 个配置，≤ 120）
取值：
- 方法 16 种：ew（等权排名）、icw（IC 加权：训练段逐特征平均 IC，负值截为 0，全非正时退回等权）、
  ridge α ∈ {0.01, 0.1, 1.0}（目标 ||y−Xw||² + α·n·||w||²）、lasso α ∈ {0.0001, 0.001, 0.01}、
  enet α ∈ {0.0001, 0.001, 0.01}（l1_ratio = 0.5；目标 (1/2n)||y−Xw||² + α(l1|w|₁ + (1−l1)/2||w||²)），
  lgbm 浅 / 中 / 深（{'shallow': {'num_leaves': 7, 'max_depth': 3, 'n_estimators': 200}, 'medium': {'num_leaves': 15, 'max_depth': 5, 'n_estimators': 300}, 'deep': {'num_leaves': 63, 'max_depth': 8, 'n_estimators': 500}}，共同参数 {'learning_rate': 0.03, 'min_child_samples': 500, 'subsample': 0.7, 'subsample_freq': 1, 'colsample_bytree': 0.7, 'reg_lambda': 10.0, 'verbose': -1, 'n_jobs': 4, 'random_state': 0}；没装 LightGBM 直接报错，不降级），
  hier_ew（类内等权 → 类间等权）、hier_ridge（类内等权 → 类间 Ridge α = 0.1）；后两者与 all-in-one 的 ew、ridge_0.1 对照。
- 标签：1、5、10、20 日，与 multi（5、10、20 日截面排名的均值再排名；purge 按 20 日）。
- 状态处理：none；feature（线性 / 分层 Ridge 用“特征 × 状态哑变量”交互项，LightGBM 直接加 3 个状态哑变量）；
  split（按训练日的状态分开训练，测试日用对应状态的模型；该状态训练样本 < 1000 行时用合并训练的模型）。
- 组合：R2 PortfolioEngine 默认执行口径（主板、t+1 开盘先卖后买、开盘涨停不买、ST / 价格 / 市值门槛同 ExecConfig 默认），
  持有 H ∈ {5, 10, 20} 天 × K ∈ {5, 10} 只（最多 10 只）。

怎样选出这 103 个（不做全因子 16 × 5 × 3 × 6 = 1440 个）：
- **A 方法 × 标签（80 个）**：16 种方法 × 5 种标签，状态 none，持有与标签匹配（1 日 → 5 天，5 → 5，10 → 10，20 → 20，multi → 10），K = 10；
- **B 状态处理（8 个）**：能用状态信息的 4 种方法（ridge_0.1、enet_0.001、lgbm 中、hier_ridge）× {feature, split}，标签 10 日，H10K10；
  对照是 A 里同方法的 none 配置；
- **C 组合构建（15 个）**：3 种代表方法（ew、ridge_0.1、lgbm 中）× 6 种 H × K，标签 10 日，状态 none；与 A 重复的 H10K10 不再计。

### A
| # | 配置 | 方法 | 强度 / 档位 | 标签 | 状态处理 | 持有 H | 持股 K |
|---|---|---|---|---|---|---|---|
| 1 | `ew|h1|none|H5K10` | ew | — | 1 | none | 5 | 10 |
| 2 | `ew|h5|none|H5K10` | ew | — | 5 | none | 5 | 10 |
| 3 | `ew|h10|none|H10K10` | ew | — | 10 | none | 10 | 10 |
| 4 | `ew|h20|none|H20K10` | ew | — | 20 | none | 20 | 10 |
| 5 | `ew|hmulti|none|H10K10` | ew | — | multi | none | 10 | 10 |
| 6 | `icw|h1|none|H5K10` | icw | — | 1 | none | 5 | 10 |
| 7 | `icw|h5|none|H5K10` | icw | — | 5 | none | 5 | 10 |
| 8 | `icw|h10|none|H10K10` | icw | — | 10 | none | 10 | 10 |
| 9 | `icw|h20|none|H20K10` | icw | — | 20 | none | 20 | 10 |
| 10 | `icw|hmulti|none|H10K10` | icw | — | multi | none | 10 | 10 |
| 11 | `ridge_0.01|h1|none|H5K10` | ridge | 0.01 | 1 | none | 5 | 10 |
| 12 | `ridge_0.01|h5|none|H5K10` | ridge | 0.01 | 5 | none | 5 | 10 |
| 13 | `ridge_0.01|h10|none|H10K10` | ridge | 0.01 | 10 | none | 10 | 10 |
| 14 | `ridge_0.01|h20|none|H20K10` | ridge | 0.01 | 20 | none | 20 | 10 |
| 15 | `ridge_0.01|hmulti|none|H10K10` | ridge | 0.01 | multi | none | 10 | 10 |
| 16 | `ridge_0.1|h1|none|H5K10` | ridge | 0.1 | 1 | none | 5 | 10 |
| 17 | `ridge_0.1|h5|none|H5K10` | ridge | 0.1 | 5 | none | 5 | 10 |
| 18 | `ridge_0.1|h10|none|H10K10` | ridge | 0.1 | 10 | none | 10 | 10 |
| 19 | `ridge_0.1|h20|none|H20K10` | ridge | 0.1 | 20 | none | 20 | 10 |
| 20 | `ridge_0.1|hmulti|none|H10K10` | ridge | 0.1 | multi | none | 10 | 10 |
| 21 | `ridge_1.0|h1|none|H5K10` | ridge | 1.0 | 1 | none | 5 | 10 |
| 22 | `ridge_1.0|h5|none|H5K10` | ridge | 1.0 | 5 | none | 5 | 10 |
| 23 | `ridge_1.0|h10|none|H10K10` | ridge | 1.0 | 10 | none | 10 | 10 |
| 24 | `ridge_1.0|h20|none|H20K10` | ridge | 1.0 | 20 | none | 20 | 10 |
| 25 | `ridge_1.0|hmulti|none|H10K10` | ridge | 1.0 | multi | none | 10 | 10 |
| 26 | `lasso_0.0001|h1|none|H5K10` | lasso | 0.0001 | 1 | none | 5 | 10 |
| 27 | `lasso_0.0001|h5|none|H5K10` | lasso | 0.0001 | 5 | none | 5 | 10 |
| 28 | `lasso_0.0001|h10|none|H10K10` | lasso | 0.0001 | 10 | none | 10 | 10 |
| 29 | `lasso_0.0001|h20|none|H20K10` | lasso | 0.0001 | 20 | none | 20 | 10 |
| 30 | `lasso_0.0001|hmulti|none|H10K10` | lasso | 0.0001 | multi | none | 10 | 10 |
| 31 | `lasso_0.001|h1|none|H5K10` | lasso | 0.001 | 1 | none | 5 | 10 |
| 32 | `lasso_0.001|h5|none|H5K10` | lasso | 0.001 | 5 | none | 5 | 10 |
| 33 | `lasso_0.001|h10|none|H10K10` | lasso | 0.001 | 10 | none | 10 | 10 |
| 34 | `lasso_0.001|h20|none|H20K10` | lasso | 0.001 | 20 | none | 20 | 10 |
| 35 | `lasso_0.001|hmulti|none|H10K10` | lasso | 0.001 | multi | none | 10 | 10 |
| 36 | `lasso_0.01|h1|none|H5K10` | lasso | 0.01 | 1 | none | 5 | 10 |
| 37 | `lasso_0.01|h5|none|H5K10` | lasso | 0.01 | 5 | none | 5 | 10 |
| 38 | `lasso_0.01|h10|none|H10K10` | lasso | 0.01 | 10 | none | 10 | 10 |
| 39 | `lasso_0.01|h20|none|H20K10` | lasso | 0.01 | 20 | none | 20 | 10 |
| 40 | `lasso_0.01|hmulti|none|H10K10` | lasso | 0.01 | multi | none | 10 | 10 |
| 41 | `enet_0.0001|h1|none|H5K10` | enet | 0.0001 | 1 | none | 5 | 10 |
| 42 | `enet_0.0001|h5|none|H5K10` | enet | 0.0001 | 5 | none | 5 | 10 |
| 43 | `enet_0.0001|h10|none|H10K10` | enet | 0.0001 | 10 | none | 10 | 10 |
| 44 | `enet_0.0001|h20|none|H20K10` | enet | 0.0001 | 20 | none | 20 | 10 |
| 45 | `enet_0.0001|hmulti|none|H10K10` | enet | 0.0001 | multi | none | 10 | 10 |
| 46 | `enet_0.001|h1|none|H5K10` | enet | 0.001 | 1 | none | 5 | 10 |
| 47 | `enet_0.001|h5|none|H5K10` | enet | 0.001 | 5 | none | 5 | 10 |
| 48 | `enet_0.001|h10|none|H10K10` | enet | 0.001 | 10 | none | 10 | 10 |
| 49 | `enet_0.001|h20|none|H20K10` | enet | 0.001 | 20 | none | 20 | 10 |
| 50 | `enet_0.001|hmulti|none|H10K10` | enet | 0.001 | multi | none | 10 | 10 |
| 51 | `enet_0.01|h1|none|H5K10` | enet | 0.01 | 1 | none | 5 | 10 |
| 52 | `enet_0.01|h5|none|H5K10` | enet | 0.01 | 5 | none | 5 | 10 |
| 53 | `enet_0.01|h10|none|H10K10` | enet | 0.01 | 10 | none | 10 | 10 |
| 54 | `enet_0.01|h20|none|H20K10` | enet | 0.01 | 20 | none | 20 | 10 |
| 55 | `enet_0.01|hmulti|none|H10K10` | enet | 0.01 | multi | none | 10 | 10 |
| 56 | `lgbm_shallow|h1|none|H5K10` | lgbm | shallow | 1 | none | 5 | 10 |
| 57 | `lgbm_shallow|h5|none|H5K10` | lgbm | shallow | 5 | none | 5 | 10 |
| 58 | `lgbm_shallow|h10|none|H10K10` | lgbm | shallow | 10 | none | 10 | 10 |
| 59 | `lgbm_shallow|h20|none|H20K10` | lgbm | shallow | 20 | none | 20 | 10 |
| 60 | `lgbm_shallow|hmulti|none|H10K10` | lgbm | shallow | multi | none | 10 | 10 |
| 61 | `lgbm_medium|h1|none|H5K10` | lgbm | medium | 1 | none | 5 | 10 |
| 62 | `lgbm_medium|h5|none|H5K10` | lgbm | medium | 5 | none | 5 | 10 |
| 63 | `lgbm_medium|h10|none|H10K10` | lgbm | medium | 10 | none | 10 | 10 |
| 64 | `lgbm_medium|h20|none|H20K10` | lgbm | medium | 20 | none | 20 | 10 |
| 65 | `lgbm_medium|hmulti|none|H10K10` | lgbm | medium | multi | none | 10 | 10 |
| 66 | `lgbm_deep|h1|none|H5K10` | lgbm | deep | 1 | none | 5 | 10 |
| 67 | `lgbm_deep|h5|none|H5K10` | lgbm | deep | 5 | none | 5 | 10 |
| 68 | `lgbm_deep|h10|none|H10K10` | lgbm | deep | 10 | none | 10 | 10 |
| 69 | `lgbm_deep|h20|none|H20K10` | lgbm | deep | 20 | none | 20 | 10 |
| 70 | `lgbm_deep|hmulti|none|H10K10` | lgbm | deep | multi | none | 10 | 10 |
| 71 | `hier_ew|h1|none|H5K10` | hier_ew | — | 1 | none | 5 | 10 |
| 72 | `hier_ew|h5|none|H5K10` | hier_ew | — | 5 | none | 5 | 10 |
| 73 | `hier_ew|h10|none|H10K10` | hier_ew | — | 10 | none | 10 | 10 |
| 74 | `hier_ew|h20|none|H20K10` | hier_ew | — | 20 | none | 20 | 10 |
| 75 | `hier_ew|hmulti|none|H10K10` | hier_ew | — | multi | none | 10 | 10 |
| 76 | `hier_ridge_0.1|h1|none|H5K10` | hier_ridge | 0.1 | 1 | none | 5 | 10 |
| 77 | `hier_ridge_0.1|h5|none|H5K10` | hier_ridge | 0.1 | 5 | none | 5 | 10 |
| 78 | `hier_ridge_0.1|h10|none|H10K10` | hier_ridge | 0.1 | 10 | none | 10 | 10 |
| 79 | `hier_ridge_0.1|h20|none|H20K10` | hier_ridge | 0.1 | 20 | none | 20 | 10 |
| 80 | `hier_ridge_0.1|hmulti|none|H10K10` | hier_ridge | 0.1 | multi | none | 10 | 10 |

### B
| # | 配置 | 方法 | 强度 / 档位 | 标签 | 状态处理 | 持有 H | 持股 K |
|---|---|---|---|---|---|---|---|
| 1 | `ridge_0.1|h10|feature|H10K10` | ridge | 0.1 | 10 | feature | 10 | 10 |
| 2 | `ridge_0.1|h10|split|H10K10` | ridge | 0.1 | 10 | split | 10 | 10 |
| 3 | `enet_0.001|h10|feature|H10K10` | enet | 0.001 | 10 | feature | 10 | 10 |
| 4 | `enet_0.001|h10|split|H10K10` | enet | 0.001 | 10 | split | 10 | 10 |
| 5 | `lgbm_medium|h10|feature|H10K10` | lgbm | medium | 10 | feature | 10 | 10 |
| 6 | `lgbm_medium|h10|split|H10K10` | lgbm | medium | 10 | split | 10 | 10 |
| 7 | `hier_ridge_0.1|h10|feature|H10K10` | hier_ridge | 0.1 | 10 | feature | 10 | 10 |
| 8 | `hier_ridge_0.1|h10|split|H10K10` | hier_ridge | 0.1 | 10 | split | 10 | 10 |

### C
| # | 配置 | 方法 | 强度 / 档位 | 标签 | 状态处理 | 持有 H | 持股 K |
|---|---|---|---|---|---|---|---|
| 1 | `ew|h10|none|H5K5` | ew | — | 10 | none | 5 | 5 |
| 2 | `ew|h10|none|H5K10` | ew | — | 10 | none | 5 | 10 |
| 3 | `ew|h10|none|H10K5` | ew | — | 10 | none | 10 | 5 |
| 4 | `ew|h10|none|H20K5` | ew | — | 10 | none | 20 | 5 |
| 5 | `ew|h10|none|H20K10` | ew | — | 10 | none | 20 | 10 |
| 6 | `ridge_0.1|h10|none|H5K5` | ridge | 0.1 | 10 | none | 5 | 5 |
| 7 | `ridge_0.1|h10|none|H5K10` | ridge | 0.1 | 10 | none | 5 | 10 |
| 8 | `ridge_0.1|h10|none|H10K5` | ridge | 0.1 | 10 | none | 10 | 5 |
| 9 | `ridge_0.1|h10|none|H20K5` | ridge | 0.1 | 10 | none | 20 | 5 |
| 10 | `ridge_0.1|h10|none|H20K10` | ridge | 0.1 | 10 | none | 20 | 10 |
| 11 | `lgbm_medium|h10|none|H5K5` | lgbm | medium | 10 | none | 5 | 5 |
| 12 | `lgbm_medium|h10|none|H5K10` | lgbm | medium | 10 | none | 5 | 10 |
| 13 | `lgbm_medium|h10|none|H10K5` | lgbm | medium | 10 | none | 10 | 5 |
| 14 | `lgbm_medium|h10|none|H20K5` | lgbm | medium | 10 | none | 20 | 5 |
| 15 | `lgbm_medium|h10|none|H20K10` | lgbm | medium | 10 | none | 20 | 10 |

## 4 训练与测试
- 扩展窗口：训练行 = 决策日 20200102 起、到测试季度第一个决策日之前 h_label + 1 + 5 行为止（purge + embargo），
  训练样本每 max(h_label, 5) 天取一行；按自然季度滚动重训，测试段 2022Q1..2023Q4（决策日 20220104..20231229，标签出场日 ≤ 20231229）。
- 特征与标签都是股票池（evaluate.default_universe）内的截面排名。

## 5 输出（每个配置；只报原始统计量）
- OOS IC（Pearson）与 rank IC 的均值、rank IC 的保守 t；逐日多空（前后各 10%，h = 1）年化均值与 Sharpe；
  Top-K 组合（PortfolioEngine）测试段年化收益、年化 Sharpe、最大回撤、换手；容量（各调仓日前 K 名成交额中位数 × 1% × K 的中位数）；
  按 R3 状态分组的 rank IC 均值与多空均值（描述性）。
- 全部配置一个 PBO（CSCV，10 段，逐日多空矩阵，只用所有配置都有值的交易日）；
  DSR：N = 运行时试验台账的累计试验数（全部家族），试验 Sharpe 方差 = 各配置逐日多空 Sharpe 的方差。
- 最优配置 = Top-K 组合测试段年化 Sharpe 最高的配置；它在 2022–2023 的表现**用于挑选，不是独立证据**，报告里明确标注。
- 封存段候选（最多 3 个）：按 Top-K 组合年化 Sharpe 从高到低，每个方法族（线性 / LightGBM / 分层）至多取 1 个，最多 3 个。
  封存段检验只在本机由 Zcode 执行，云端不读 2024 年以后的数据。

## 6 裁定 D-SO2-3（10-13 00:40）：报告补充两项（只描述，不改第 3 节的配置、第 5 节的候选规则）
- 每个配置的市值暴露：Top-K 组合测试段每天持仓股票 log 总市值的池内百分位的平均（0.5 = 中性）；以及分数逐日对
  log 总市值回归取残差后的 rank IC（市值中性 rank IC）。
- 组合引擎的交易成本口径（Engine2 默认 ExecConfig，报告里列出）：佣金万 2.5（买卖双边，最低 5 元）；印花税卖出 0.1%
  （20230828 起 0.05%）；过户费 0.002%（20220429 起 0.001%）；滑点每边 0.1%。逐日多空是不计成本的毛收益。
  默认没有计成本时（佣金、滑点或印花税为 0）运行直接报错停下。

## 7 D-SO2-5 中断与重跑（审查方裁定，2026-10-13 04:40）
- **中断原因**：2026-10-13 第一次运行（代码 20819f0），A 块 80 个配置算完并各登记 1 次试验后，第 81 个配置
  `ridge_0.1|h10|feature|H10K10`（“R3 状态作为输入”）先构造整张“特征 × 状态”交互张量（99 × 3 = 297 列 × 970 天 × 3295 只，
  float32 约 3.8GB，拼接时峰值约翻倍），超过会话 15GB 内存上限，进程被系统杀掉（rc = 137）。原始错误见
  `docs/SO-20261012-02/COMBO_FAILURE.md`。
- **修复内容（不改任何计算口径）**：交互项只为当前训练、打分的行构建（`combo._row_design`，与旧的整张张量逐元素相同）；
  每个配置算完立即追加写入 `combo_progress.jsonl`；建好排名张量后释放特征网格。配置网格、特征列表、标签、成本、
  候选选择规则全部照旧，本预登记第 1–6 节不改。
- **等价性**：合成数据上，A 块（`ridge_0.1|h10|none|H10K10`）与 B 块（ridge / enet / hier_ridge / lgbm 的 `feature` 配置）
  用旧路径（整张张量）和新路径各算一次，分数与全部输出差异 < 1e-9（`tests/test_combo.py`）。
- **真实数据内存探测**：一个 B 块配置只构建特征并训练第一个窗口，量峰值内存；不计算、不打印、不保存任何收益或 IC 指标，
  不记试验。峰值超过 12GB 就停下报告。
- **重跑**：全部 103 个配置从头确定性重跑。台账里已登记的前 80 个不新增条目，逐个核对 rank IC 与台账差异 < 1e-9，
  任何一个对不上就停下报告；通过后在台账末尾为每个追加一条“已复算、结果一致”的标记行（source = recheck，n_configs = 0，
  不计试验，原记录不改）。后 23 个各记 1 次：第五阶段合计 103 次，开工令合计 639 次。再次出错：停下报告原文，不再重跑。
- **组合输入里没有 e10_seal_ratio（说明）**：W3 存活 23 个主特征，其中 e10_seal_ratio 是按事件研究口径检验的稀疏事件特征
  （只在当天收盘涨停、封单比例有值的股票上有值，绝大多数股票-日为空；W3 里也是用事件研究而不是逐日截面 IC 检验的）。
  组合网格的方法都需要逐日、全截面的连续分数（截面排名后进入线性 / 树模型），按本预登记第 2 节，事件口径的存活者不进组合网格，
  只在总表里报告。所以组合输入是 22 个主特征 + 77 个库公式 = 99 个。
- **D-SO2-6 补充（审查方裁定，2026-10-13 06:15）**：第一次重跑停在第 36 个配置 `lasso_0.01|h1|none|H5K10`（台账与复算的 rank IC
  都是 NaN，见 `docs/SO-20261012-02/COMBO_RERUN_STOP.md`）。
  - 核对规则补充：台账值和复算值都是 NaN，并且复算的逐日多空 Sharpe 与台账差异 < 1e-9，算一致；只有一边是 NaN 或 Sharpe 对不上，
    仍然停下报告。不改任何计算。
  - 分数恒定的配置（机械标准）：训练窗口内全部系数都是 0，或测试期内超过 99% 的交易日分数横截面标准差为 0；满足任一条就标注
    “系数全为 0，分数为常数，无信息量”。每个配置的报告输出各训练窗口的非零系数个数（诊断信息，不算试验）。这些配置计入 PBO，
    但不能当封存段候选（前 K 名只取决于并列排序）；最优配置按同一机械标准排除，保持“最优配置 = 第一个候选”。这是机械排除，
    不是按表现挑选，候选规则的其余部分不变。
  - 从第 36 个配置接着跑：前 35 个已核对一致、台账已有标记，沿用中断前写出的结果（`combo_run.py --resume`），不重新核对、
    不重算，因此这 35 个没有非零系数诊断（报告里标“沿用”）。再出错就停下报告，不重跑。

## 8 D-SO2-7 第 1 条已撤回（D-SO2-7 审查方裁定 2026-10-13 15:00；D-SO2-8 撤回 2026-10-13 15:50）
- **D-SO2-7 第 1 条（已撤回）**：曾新增机械标准“挑选期（2022-01-04..2023-12-29）扣费后 Top-K 年化须高于同期主板等权基准年化，
  才送封存段”，据此把第 ③ 个候选 `hier_ridge_0.1|hmulti|none|H10K10` 去掉。
- **撤回原因（D-SO2-8 第 1 条）**：审查方当时用的基准（约 +0.4%/年）是随手算的；按本仓库实现的口径（前一交易日在池、收盘到收盘、
  退市记 −1）基准年化 −0.27%，第 ③ 个候选（+0.06%）反而高于基准。基准年化对口径很敏感：在 −0.27%（收盘到收盘）到 +0.25%
  （开盘到开盘）之间，第 ③ 个候选在不同口径下结论相反。用一个对口径敏感的数字临时加规则，本身就不对，所以撤回。
- **现行规则**：回到本预登记第 5 节原本的候选规则，3 个候选都送封存段：① `enet_0.0001|h20|none|H20K10`、
  ② `lgbm_shallow|hmulti|none|H10K10`、③ `hier_ridge_0.1|hmulti|none|H10K10`。
- `scripts/longrun_summary.py` 的 `--bench` 过滤保留代码，但不启用。挑选期的基准对比表与口径对比表保留在
  `docs/SO-20261012-02/COMBO_RESULTS.md`，都是**描述性的，不用于挑选**。
- 封存段的基准口径（D-SO2-8 第 2 条定死：开盘到开盘、股票池按前一交易日判定、持有期内退市记 −1、不扣费）、通过条件与
  失败处理见 `docs/HOLDOUT_PREREG.md`。
