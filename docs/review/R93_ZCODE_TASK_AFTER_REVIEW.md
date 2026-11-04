# R93：复审通过之后才执行；当前只交代码审查

推进关闭条件：真实注册表兼容性、两账户2交易日影子差分，以及安装前运维前置。R93尚未复审通过；不要现在运行真实检查、采集或影子，不安装PR #46。

1. 审查方通过后提供REVIEW_APPROVAL.json：approved=true、reviewed_commit等于PUBLICATION_RECEIPT.json的commit、release_sha256等于本包RELEASE实算SHA，并写明裁定/审查者。没有该文件或身份不符，以下入口均拒绝；Zcode不得自行捏造批准。
2. 非关键生产任务运行中的自然空档，运行`CHECK_REAL_REGISTRY.cmd`一次。仅调用同版本verify，核当前真实unseal_registry/chain，列出duplicate_ids、multiple_open、counted_without_id；前后记录SHA/长度。无任何add/migrate/计次/解封调用。源在检查期间被自然任务改变则NOT_READY，不说是本脚本改写，也不清日志求一致。
3. PASS后于22:11以后或次日09:20以前运行`PREPARE_TWO_DAY_SHADOW.cmd`。只复制小型源码及两个账户plans/fills/state到全新zcode_shadow，生产最新状态须已final；不搬业务库、不复制大文件。准备失败保留目录，不删除重试。原生产、R92和所有旧失败件均保留。
4. 接下来的两个实际交易日，每日09:26运行`SHADOW_AM.cmd`：独立影子runtime采新格式CSV，保留供应商日期时钟/L1，09:27在账户副本执行。真实采集受原netthrottle共享退避，不另建空状态绕过限速；正常S10审计/计次仍走真实合法登记，不改guard/caller/注册范围。若实际模块白名单拒绝，交原文审查，不借用别的家族或补注册项。影子报价、账本、报警均在zcode_shadow，不改正式账户，不替换线上CSV，不动定时任务，不自动下单。
5. 当日生产fill_pm已结束且daily已到、21:35前，运行`SHADOW_PM.cmd`，保留原件和完整状态。不因生产job exit0就猜close已到；deferred_to_2135不是完成。失败/半写影子目录保留，不重跑AM或改历史行。自然生产对账本的并发追加以前后快照记录，不把它冒充为影子写生产。
6. 两日后运行`CHECK_TWO_DAY_SHADOW.cmd`，逐账户、逐日比较现金/持仓/建卖成交/NAV，保留双方源SHA。旧生产无executions字段时明确UNOBSERVABLE_PRODUCTION_EXECUTIONS，不能按0笔判相等。所有差异逐条用原始新CSV、missing原因、顺延簿和估值来源解释，交审查方；比较完成仅READY_FOR_REVIEW，不是安装批准。两日不足/缺final行NOT_READY。

只回原件路径/SHA、真实退出码和脚本结果；不自行改判。任务要避开资源冲突，生产正常运行优先，不为影子杀任何进程。新代码导入/预算失败同样留原文，不换解释器或来源库。

## 用户安装授权之后的窗口与回滚（本包没有安装入口）

按R93第5条：必须在fill_pm真实完成之后、21:35计划之前安装，核两个账户当日final/NAV非pending且任务非deferred；否则当日不装。整个生产源码包同一窗口一致替换，保证当晚计划、次日09:26生产者/09:27消费者同版本。不得先单独装新消费者读取旧CSV。

安装器届时固定真实before SHA、逐文件原字节备份、写后after核验及收据；若生产baseline有变化，停下，不自建before覆盖旧快照。源码回滚恢复该次安装前实际生产备份，不把PR父提交假称成已安装版本；回滚前停止新的交易写入须另依授权处理。保留所有新plans/fills/state、报价、unseal/registry chain、告警及收据，不回卷账本、不清额度。新增顺延持仓状态须先交审查者核对并安排兼容读取，不能回退后静默忽略；null不改写0。注册表核对不通过时不自动迁移或重建链。
