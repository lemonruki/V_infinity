# Alpha 工厂 v0：交付说明（审查方 2026-10-11 在云端编写；Zcode 负责接入和真实数据运行）

这份交付是“工厂设备”（框架），**不是 alpha**。它包括特征登记、截断一致性测试、统一检验流水线、组合模型和过拟合度量。代码在云端用合成数据测通（22/22 通过，并且在把警告当错误的严格模式下也通过）；另经一轮独立代码审查，审查发现的问题已修正（见第六节）。代码还没有接触过真实数据库。

## 一、文件清单
| 路径 | 作用 |
| --- | --- |
| `vinf/alpha/__init__.py` | 包说明 |
| `vinf/alpha/registry.py` | W1 特征登记：元数据 + 计算函数；重名报错；输入白名单（C0b，见下）；导出登记表 |
| `vinf/alpha/features_basic.py` | 首批 17 个量价特征（只依赖 load_base + augment_base 的网格） |
| `vinf/alpha/truncation.py` | W1 截断一致性测试（防未来函数的硬门槛） |
| `vinf/alpha/evaluate.py` | W2 统一检验：远期收益、Rank IC、Newey-West t、衰减、十分组、换手、扣成本、相关矩阵、淘汰规则 |
| `vinf/alpha/model.py` | W3 组合模型：等权 / 岭回归 / 可选 LightGBM；滚动训练加清洗；S10 守卫；层级升级规则 |
| `vinf/alpha/overfit.py` | PBO（CSCV）、deflated Sharpe、纯噪声最大 Sharpe 的期望 |
| `vinf/alpha/monitor.py` | W5 衰减监控 |
| `vinf/alpha/trials.py` | 试验登记（family 必填）和每周预算检查 |
| `scripts/alpha_factory_run.py` | 真实数据入口：`--mode integrity` / `--mode evaluate` |
| `tests/test_alpha_factory.py`、`tests/alpha_synth.py` | 单元测试（交付时 22 个，仓库现为 26 个）和带真信号的合成数据入口 |
| `tests/synth_base.py`、`tests/test_synth_base.py` | C2 合成 base：键、单位、旗标口径与真实 load_base + augment_base 一致，含停牌、涨跌停、ST、退市、新股、S 前缀、除权；`alpha_synth.make_base` 底层用它 |
| `FEATURE_REGISTRY.md` | 特征登记表，由 `python scripts/export_registry.py` 自动生成（C1）；CI 用 `--check` 核对没有过期 |
| `.github/workflows/tests.yml` | CI（C1）：Python 3.12，跑 `pytest -q` 和 `pytest -q -W error`，并检查登记表未过期、跑完工作区干净 |

**交付里没有 `vinf/__init__.py`**，接入时沿用仓库现有的那个，不要覆盖。

## 二、接入步骤（Zcode）
1. 把 `vinf/alpha/`、`scripts/alpha_factory_run.py`、两个测试文件复制进仓库 `D:\stockdb\vinf_factors` 的对应位置。
2. 在本机 venv 里跑 `pytest tests/test_alpha_factory.py -q`，要求全部通过（仓库现为 26 个），贴出原文。
   - 本机是 Python 3.14 和 pandas 3.x。如果有兼容问题，**只改框架代码，不改测试的判定标准**，改动附 DIFF。
3. 真实数据完整性检查（**现在就可以跑**，不计算收益）：
   `python scripts/alpha_factory_run.py --mode integrity`
   - 要求 17/17 通过截断一致性测试，贴出 `truncation.json` 的摘要；
   - 记录加载用时和峰值内存。
4. `--mode evaluate` 必须等审查方发开工令以后才能运行（开工条件见 ALPHA_FACTORY_PLAN 第〇节）。
5. 安全审查：跑一遍 security_scan，提交 git，并附 DIFF。

## 三、关键口径（EVAL_PIPELINE_SPEC 要点）
- **时间约定**：t 日收盘决策，t+1 日开盘成交（和 Engine2 一致）。持有 h 天的远期收益 = `ohfq[t+1+h] / ohfq[t+1] - 1`。
  - 入场：t+1 日停牌，或者 t+1 日开盘涨停（有 `limit_up_open` 网格时），这一天的收益记为缺失，因为买不进。
  - 出场：出场日停牌的，用持有期内最后一个有效开盘价；持有期内退市的，收益记 −1（按退市归零处理，避免幸存者偏差）。
  - 封存：出场日晚于封存线的标签一律记为缺失，2023 年末的决策不会用到 2024 年的价格。
- **日期**：统一转成 YYYYMMDD 字符串（字符串、整数、Timestamp 都接受；无法识别的格式直接报错）。
- **股票池**：主板、非 ST、非 S 前缀、当天有成交、未退市、价格 ≥ 2 元、总市值 ≥ 10 亿。
- **IC**：逐日的截面 Spearman 相关；截面有效股票少于 100 只的那天不计。t 值取“保守 t”：Newey-West（滞后 2h）、每 h 天取一点的不重叠 t、Newey-West（滞后 h−1）三者中绝对值最小的一个。独立审查实测，只用滞后 h−1 时，名义 5% 的检验实际约有 11% 会误判为显著。
- **主周期是 h = 10**，事先固定。另外报告 1、5、20 天的衰减。
- **分组**：每 h 天做一次不重叠的十分组，统计多空差、顶组换手率、单边 0.1%（双边 0.2%）成本后的年化收益，以及单调性。
- **淘汰窗口**：只用 2020-01-02 到 2021-12-31，早于 W3 的第一个测试段，避免“用测试期挑特征”。
- **淘汰规则（只淘汰，不挑选）**：
  - 主周期保守 |t| < 1.5 → weak；
  - 实际方向和事先假设相反 → sign_flip（保留，但要人工复核理由）；
  - 和登记顺序更早的保留特征 |相关| > 0.9 → redundant。

## 四、关键口径（MODEL_PROTOCOL 要点）
- **滚动训练**：用扩展窗口，第一个测试段从 2022-01-04 开始，每 60 个交易日一段，最后一段**不晚于 20231229**。
- **清洗**：训练行 t 必须满足 t + 1 + h < 测试起点 s，也就是标签期不能和测试期重叠（有单元测试断言）。
- **特征和标签**：逐日截面排名，缩放到 [−0.5, 0.5]，缺失记 0。训练样本每 h 天取一行。
- **层级升级规则**：L1 等权 → L2 岭回归 → L3 LightGBM。上一级要在测试段 IC 上高出至少 0.005，并且差值的保守 t ≥ 2，才允许升级。
- **封存段**：测试段一旦超过 20231229，必须传 `holdout_family`，并经过 `check_holdout_access`（只能用一次）。不传就直接报错。
- **最终候选还要报告**：PBO（CSCV，切 10 段）< 0.2；考虑本家族全部试验次数以后的 deflated Sharpe ≥ 0.95。
- **试验登记**：每次评估或训练都调用 `trials.register(family=...)`。一组网格记一条，写明配置数；每周预算 50。

## 五、已知限制
- LightGBM 是可选项。设备上没装时，调用 L3 会**直接报错**，不会静默退回到 L2。要不要装，等 L2 的结果出来再决定。
- 内存：特征张量用 float32，预分配后逐个填入。5000 只股票 × 1000 天 × 20 个特征大约 400MB。特征增加到 100 个时，要分块处理，或者训练样本按每 h 天抽一行。
- 首批特征只有量价类。日内结构、资金筹码、事件、基本面、市场状态这些类别，等对应数据就位以后另开文件登记，每个都要先通过截断一致性测试。

## 六、独立审查后的修正（2026-10-11）
| 问题 | 修正 |
| --- | --- |
| W2 淘汰用到了 W3 的测试年份 | 淘汰窗口截到 20211231，报告里写明窗口 |
| 只用 NW 滞后 h−1 时 t 值偏大 | 改用保守 t（三种 t 取绝对值最小者）；NW 计算时缺失值留在原位，不压缩序列 |
| 测试段末尾的标签读到了 2024 年价格 | 出场日晚于封存线的标签记为缺失 |
| 日期如果是 Timestamp，会静默算错 | 统一用 `norm_dates`，无法识别的格式报错 |
| 入场可行性和退市处理 | t+1 停牌或开盘涨停 → 缺失；持有期内退市 → −1；出场日停牌 → 用最后有效价 |
| 预算没有强制、可以跳过完整性检查 | `--mode evaluate` 先检查 INTEGRITY_PASS 和本周预算 |
| DSR 遇到常数序列会输出 1.0 | 改为返回缺失 |
| 文件句柄没有关闭 | 全部改用 `with open` |
| 岭回归用 float32 累加 | fit 内部转成 float64 |
| 特征张量峰值内存翻倍 | 先预分配，再逐个填入 |
| PBO 的边界情况 | 全空的配置剔除；样本外缺失按最差处理；时期数太少直接报错 |

**留给 Zcode 在真实数据上确认的事项**：
- `delist`、`st_kind`、`s_prefix`、`board` 这几个网格是不是 point-in-time 的。截断一致性测试只能保证特征函数本身不用未来数据，**保证不了这些输入网格**。
- 输入白名单（C0b）：特征只能读 `registry.ALLOWED_INPUTS` 里的 point-in-time (T, N) 网格，并且只能读自己在 `sources` 里声明过的键。`dl_map`（未来退市日）、`dividends`（未来除权事件）等键不随截断变化，截断测试查不出读它们的特征，所以在 `register` 和 `Feature.compute` 两处都直接拒绝，理由列在 `registry.FORBIDDEN_INPUTS`。新增网格进白名单前，先在 `docs/SCHEMA.md` 写清口径并确认它是 PIT 的。
- `register_experiment` 写入记录的格式，是否和 `trials.week_usage` 解析的格式一致（`ts` 字段是 `YYYY-MM-DD HH:MM:SS`，`params` 里要有 `family` 和 `n_configs`）。
