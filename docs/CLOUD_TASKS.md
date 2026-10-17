# 云端任务清单（审查方 2026-10-11 制定）

规则：一个任务一个 PR；只用合成数据；PR 合并以前由 Zcode 拉到本机，用真实数据验收，再由审查方核对。

- [x] **C0 让测试在云端（Linux、无本机数据库）全绿**（审查方 2026-10-11 23:40 在干净的 Python 3.13 环境实测）：
  - `pytest -q` 结果是 24 failed / 350 passed / 156 skipped。失败的测试来自 test_dryrun_routing、test_frozen、test_lastpull、test_news、test_news_hang、test_pipeline_jobs、test_planfill、test_vinf_ops，原因都是运行时连接了写死的 `D:/stockdb/tushare_relay.db`，或者依赖 Windows 路径。
  - `pytest -q -W error` 在收集阶段就报错：`pytest.mark.slow` 没有注册。
  - 修法：
    1. 真正需要本机数据库的测试，标上 `needs_db`；
    2. 注册 `slow` marker；
    3. 能改成用临时 sqlite 夹具的，优先改用夹具，让这些测试在云端也真的在跑；
    4. **不改生产代码的行为，不改断言**。
  - PR 里逐个列出每个测试的处理方式和理由。
  - Zcode 在本机做静态扫描，列出了可能要处理的测试文件，见 `docs/C0_TARGET_LIST.md`。清单只作参考，以 Linux 上实际失败的测试为准。
  - 安全扫描测试会在仓库根目录生成 `reports/security/…`，跑完测试后这些文件在 git 里显示为未跟踪。修法二选一：改成写到 tmp_path，或者在 .gitignore 里加根锚定的 `/reports/`。
  - 验收：两条命令都是 0 failed、0 error，并且跑完以后 `git status` 是干净的。
- [x] **C0b 特征输入白名单**（Zcode 的一维数组审计发现）：base 里的 `dl_map`（未来退市日）和 `dividends`（未来除权事件）不随截断测试一起截断，特征如果读它们，未来信息查不出来。
  - 在 `vinf/alpha/registry.py` 加允许输入的网格白名单。只放 point-in-time 的 T×N 网格，`dl_map`、`dividends` 等明确禁止。
  - `register` 时检查 `inputs`，`Feature.compute` 只把白名单里的键传给特征函数。
  - 补测试。
- [x] **C1 仓库落位**：
  - 按 `docs/README_ALPHA_FACTORY.md` 把 alpha_factory_v0 放进 `vinf/alpha/`；
  - 加 GitHub Actions：Python 3.12，运行 `pytest -q` 和 `pytest -q -W error`；
  - 加 `scripts/export_registry.py`，导出 `FEATURE_REGISTRY.md`。
- [x] **C2 合成数据升级**：按 `docs/SCHEMA.md` 生成形状、单位与真实表一致的合成网格，包括停牌、涨跌停、ST、退市、新股、S 前缀。所有测试都改用它。
- [x] **C3 第二批特征（日频数据类）**：每个特征都要有截断测试和事先假设的方向：
  - 融资融券（融资余额变化、融资买入占比、拥挤度）；
  - 资金流（大单、超大单净流入）；
  - daily_basic（换手率、量比、估值分位）；
  - 涨停生态（连板、炸板、封单）；
  - 十大股东变动（按 ann_date，point-in-time）；
  - 财务（按公告日对齐的增速、业绩超预期 SUE）。
- [x] **C4 事件研究框架**：给 E1–E15 用。
  - 事件日按公告日对齐，配对照组（同行业、同市值档、同日期的非事件股）；
  - 输出 CAR 曲线、t 值（聚类到日期）、按年份的稳定性；
  - 事件也必须服从 S10 切分。
- [x] **C5 组合模型增强**：
  - 特征中性化选项（行业、市值）；
  - L2 岭回归的 alpha 通过嵌套滚动选择（不能偷看测试段）；
  - 每个滚动块输出特征重要性和换手。
- [x] **C6 组合到持仓的桥接**：把模型分数接到 Engine2 的输入格式（前 2000 名分数 → 计划），按 Engine2 口径（t+1 开盘成交、手数、费用）在合成数据上回放。接口签名以 `docs/SCHEMA.md` 和 `vinf/bt/engine2.py`（如果已同步到仓库）为准。
- [x] **C7 衰减监控和周报**：W5 衰减监控按周批量运行，输出 markdown 周报，内容包括滚动 IC、报警、前推账户与随机分布的对照。
- [x] **C8 PIT 申万一级行业网格**（审查方 2026-10-11 新增）：基于 `index_member_all`（in_date / out_date）构造 PIT 申万一级行业网格，接入事件研究对照组和 C5 的中性化；表结构按 Tushare 官方字段写，运行时检查缺列。

## R1：alpha 研究的前半段做成代码（审查方 2026-10-11 布置；不跑真实数据）
- [x] **R1a `scripts/research_run.py`**：一条命令完成 integrity、W2 淘汰、W3 滚动组合、PBO、DSR，输出标准化 markdown 报告和 JSON；必须带 `--start-order`，family 必填，自动登记试验、检查预算。
- [x] **R1b E6–E9**（高优先级）：按 `docs/ALPHA_CANDIDATES.md` 写成特征或事件定义，sign_prior、理由、PIT 规则事先写定。
- [x] **R1c1 E1–E3**（资金行为类）。
- [x] **R1c2 E10–E14**。
- [x] **R1d E4、E5**：5 分钟线类，只写定义、不登记（等 R2 回补和质检）。
- E15 暂缓（要先做事件分类）。

## D1：设计期数据快照（审查方 2026-10-11 布置，排在 R2 之前）
- [x] **D1a 导出脚本 `scripts/export_research_snapshot.py`**（Zcode 在本机运行）：base 网格 + PITGrids 原始表 + 日历，
  只到 20231229；封存硬约束写成断言，失败不留半成品；parquet（zstd，单文件 ≤ 90MB 分片）+ MANIFEST.json；`--pilot`。
  - **快照标签规则**（用户 2026-10-12）：每次正式导出快照（不含 `--pilot`），都给 MANIFEST.json 里记录的 commit
    打标签 `snapshot-export-<7 位短哈希>` 并推送到 GitHub，在任何 rebase / 强制推送之前完成，确保清单记录的提交永久可查。
    云端推不了标签时，先用 `claude/snapshot-export-<短哈希>` 分支保留这个提交，再由本机补推标签。
    已有：`snapshot-export-1e7746d`（云端已推保留分支 `claude/snapshot-export-1e7746d`，标签待 Zcode 在本机补推）。
- [x] **D1b 云端加载器 `vinf/data/snapshot.py`**：按 MANIFEST 校验后加载，接口与 load_base / PITGrids 一致；
  `research_run.py --data snapshot:<路径>`；CLAUDE.md 写明快照只用于设计期研究。

## R2：组合与执行层参数研究工具（D1 之后）
- [x] **R2 `scripts/param_study.py`**：接在 Engine2 上；参数网格事先登记计入试验；参数平原分析与随机组合对照；前推账户配置（H30K10）只读；新组合登记新家族。

## R3：市场状态分类模块（用户 2026-10-12 布置）
- [x] **R3 `vinf/alpha/regime.py` + `scripts/regime_calibrate.py`**：用 base 构造按时间对齐、事先定义的市场状态
  （等权指数趋势、涨跌家数、涨停跌停家数、成交额分位、波动率分位）；定义与阈值事先写定、登记，阈值只在 2020–2021 年设定，
  2022–2023 年只报告；输出接 R2 的仓位调节（regime_r3）和 C7 周报；“状态切换只用当天收盘以前信息”的重放测试。

每个任务的 PR 描述末尾都要列出“需要 Zcode 在真实数据上确认的事项”。
