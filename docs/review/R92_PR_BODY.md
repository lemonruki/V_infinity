# R93修正通知

R93撤销R87/R92中missing_quote须人工确认并阻断整户的要求；改为逐股跳过递补/卖出顺延及告警。前日全日S与当天有效零价空盘口可标presumed_continuing，保留证据，不称当日确证。以下是R92历史说明；冲突处以R93_ASSUMPTIONS.md和R93_PR_BODY.md为准，不改变审查方原始裁定文件。

生产链把“竞价价格为0”当停牌，可能跳过有效候补并让卖出顺延状态丢失。本PR合并原PR #46的可靠性修复，以及R87–R92的三状态、Engine2递补、逐股估值来源、D3池内告警和G0-8协议/登记工具兼容修复。保持draft，交审查方逐文件审；不包含生产安装、账本回写、注册表迁移、配置切换或任务改动。

具体触发：`auction_px=0`且有有效买卖一价/量时为`no_auction_match`，买入按原2K排名跳过并递补；卖出保留持仓，下一官方交易日再试。没有足够报价证据为`missing_quote`，限定重试后仍缺失则告警，换仓不自动放行。只有独立官方真值才可标`suspended`。当日收盘估值与竞价是否成交分开，逐只股票保存实际标记价格与来源。

| 文件 | 来源与新增行为 | 对自然链的影响 |
|---|---|---|
| `vinf/bt/engine2.py` | 原PR46/R76成交cash事件，数学不再追加修改 | 执行日逐笔BUY/SELL和费用保留；不换A/B引擎 |
| `vinf/bt/auction.py` | 受审R89候选接入；三状态、稳定持仓身份、下一官方交易日、持久顺延队列；复用Engine2.fill_day/_sell_one | 不用连续竞价替代竞价；非换仓日仅卖到期顺延仓，不重新买全组合 |
| `vinf/bt/auction_io.py` | R87/88/91源证据和重试；日期/竞价时钟校验；5秒、最多2次、单次至多800只且优先账户相关股票；原CSV不覆盖，旁车保存原CSV SHA与重试解析原文 | 只在09:29:30前补读；没有当前报价证明就不交易；不读取盘后价格救上午成交 |
| `vinf/bt/auction_thresholds.py` | R91冻结阈值：池内每日0–12条no_match、missing=0 | >12或任意missing/other进ALERT，只提醒不改变排名/参数 |
| `vinf/bt/executor.py` | 原PR46执行事件/null NAV；R89顺延book入state并恢复；两组开盘标志同义补齐；逐股valuation字段 | AM只记pending；PM仍用真实收盘及原缺失回退；不变V31四开关；新增非换仓AM事件标志防PM重复分红 |
| `vinf/bt/frozen.py` | 原PR46兼容null/executions；保留逐股valuation_price/source和完整state | 仅新行新增字段；旧hash/历史行不改 |
| `vinf/bt/planfill.py` | 原R81非换仓不依赖前日计划；新持久顺延在非换仓AM也可执行；AM幂等及PM事件去重 | 换仓缺计划仍失败；计划本身和生成相位不变 |
| `vinf/ops/jobs.py` | 原数据库准备阶段重试/漏跑检查；竞价L1保留供应商日期时钟，废止零报价=停牌代理，按三状态读取/重试和两账户共享审计证据；D3告警去重 | 09:26快照新增列、09:27模拟成交消费；两个账户分开执行；21:35仍先close_mark再生成/同步计划 |
| `vinf/ops/prod_reliability.py`、`runner.py`、`notify.py` | 保留原R81/R82/R85：纯读重试、共享超时预算、ALERTS_PROD按任务/事件时刻去重并置顶、漏跑告警 | 不重试账本写入；不更改既有任务/外层看门狗 |
| `vinf/data/bars5m.py`、`vinf/ops/bars5m_jobs.py`、`scripts/bars5m_qa_fix.py` | 保留原R82：n_cmp=0为pass=null/not_executed、区分空源/键失配，外层exit2 | 不报通过或质量失败；非空坏值仍失败，17:10权威QA仍独立 |
| `vinf/research/protocol.py` | R73已审同版本候选：补全registry_for_file/read_chain/verify_chain/commit_registry/chain_path/_file_sha256等兼容API；按唯一ID计次/同键多open拒绝；D01 holdout只许有限非负额度，-1显式拒绝 | 不扩大已有范围、allowed_modules、额度或豁免；真实登记文件/链不在本PR |
| `scripts/registry_tool.py`、`scripts/registry_audit.py` | 同版本工具/audit；备份、文件与链SHA核验、原子提交、守卫正常计次审计 | 只安装源码不执行add/migrate/annotate；部署前另做真实只读verify |
| `scripts/accept_c5_walkforward.py` | R73 D02A：本仓根导入及identity-only | 缺本仓依赖就拒绝，绝不回退cloud；本PR不运行真实C5 |
| 测试、`docs/review/R92_*`、`docs/evidence/R92/` | 旧R85合成用例+实际生产day/job接入测试+G0-8 B表/D01/D02新旧对照，全部.py编译 | 真实账本、数据库、注册表、网络和队列锁均不参与测试 |

逐文件before/after SHA、来源、受影响任务及回滚动作见`docs/review/R92_FILE_REVIEW.json`。该表包含原PR46仍保留的生产文件；新提交只追加本批差分，不force push。

时点边界：现合同的`suspend_d`当天行16:50才可用。09:27只查前一日已可得的记录作交叉证据，不将前日停牌沿用为今天确证，不读当日盘后表倒填。没有AM官方确证的零包为missing_quote，限定重试/告警和人工处理；不冒充全市场停牌认证。供应商09:25:00撮合时钟有效，接收窗口为09:25:30–09:29:30；旧CSV缺上游日期时钟须重查，不能用于历史重放。见`docs/review/R92_ASSUMPTIONS.md`。

验证与原文：正常、严格、编译的实际状态、原始stdout/stderr/JUnit、G0-8逐例新旧差分、源身份由`docs/evidence/R92/ACCEPTANCE.json`及固定检查入口给出。缺产物NOT_READY2，内容不合格FAIL1，合格PASS0；含已知应失败样例。源码完成但真实自然任务尚未验证，不预报上线通过。

本次最终合成结果：正常64/64、严格64/64；两档各包含G0-8的48格旧/新隔离对照（192个短子进程合计），实际生产模块路径逐一核验。原始计时正常134.38秒、严格130.37秒；它们不是生产任务运行耗时。所有包内.py逐件编译清单在同一ACCEPTANCE内。

G0-8夹具修正：数值库先作普通依赖加载，再对协议/工具的业务阶段启用隔离审计，避免pandas在Windows下的系统版本探测被误当作业务子进程。标准库secrets.py不是凭据文件，Windows NUL是无持久化的空设备；除此没有新增路径/进程豁免。负例明确验证凭据目录、真实外部写入、SQLite、网络和业务子进程仍被拒绝。此变化只在合成夹具，未更改生产守卫；前三次失败原件在本地acceptance下保留，不计通过。

每晚计划影响：21:35顺序、因子仓完整性门、冻结计划内容、两账户同步和所有K/H/费用/资金配置不变。新增的是PM/close_mark逐股估值来源以及仍在持的卖出顺延状态；不会把顺延卖出变成一次新调仓或生成第二份计划。D3告警不能自动批准missing_quote交易。

回滚：源码用revert本PR的追加提交及原PR46，恢复前保留所有新账本、状态、原CSV、审计旁车、ALERTS_PROD、registry_changes和unseal_log。不能回卷plans/fills或恢复旧注册表来重置额度。新增顺延book是有效持仓状态，回退执行器前应暂停新交易写入并交审查方处理，不默默丢弃；已有null行需先确认旧读者兼容。G0-8回退源码前停用新工具写入口，保留真实链，不把旧协议的首匹配缺陷带回运行。安装/任务改动仍须用户另行批准。
