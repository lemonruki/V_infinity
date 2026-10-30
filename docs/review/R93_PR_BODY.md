竞价缺报价原先会抛ManualConfirmationRequired，连带阻断整个账户。本追加提交按R93撤销R87的整户人工确认要求：missing_quote只让该股票不可交易，买入跳过递补，卖出保留并在下一官方交易日重试；其他股票照常执行，按代码/原因当天ALERT。PR继续draft，**不批准安装**。

决策日全天停牌S且无timing，加上当天有效竞价包明确零价/空买卖盘时，标suspended/presumed_continuing并保存原证据；不是当日官方确证，不读16:50的未来快照。有实际正价或双边盘口时，不沿用该推定。源包过期/缺失也不能借前日S掩盖missing。no_auction_match仍按R89递补/顺延，估值和成交分类分开。

| 文件 | R93追加内容 | 链路影响 |
|---|---|---|
| vinf/bt/auction.py | 去除人工放行异常，三种不可交易卖出进入顺延簿；presumed证据与确认分开 | 不因一只长期停牌或缺报价冻结账户；引擎费用/整手/候补顺序不变 |
| vinf/bt/auction_io.py | 将前日S推定证据与当日上午已验证包结合，仍限定重试与时钟 | 原CSV不覆盖，无连续竞价回填 |
| vinf/bt/executor.py | 删除整户missing预检；为所有不可交易持仓取得官方next_due | AM nav=null，其他有效买卖继续，真实错误仍失败 |
| vinf/ops/jobs.py | 全部missing代码按原因分组告警、写审计旁车，池外持仓不漏报 | ALERT与任务执行是否成功分开；不以告警偷偷停止整户 |
| vinf/ops/notify.py | 计划摘要读者使用with关闭文件；不读取fills.nav | 输出与计划逻辑不变，null兼容证据见读者清单 |
| tests、tools/review/r93_shadow.py、docs | 逐股缺报价/顺延/推定、null读者、已知失败例；复审门、真实只读登记核对及两日副本差分机械入口 | 本轮只跑合成，真实入口尚未执行，无安装逻辑 |

R93第2条：当前真实登记表必须由Zcode在复审之后只读verify，核无重复open、计次条目唯一ID、文件/链身份；不能用10-24快照替代。见docs/review/R93_ZCODE_TASK_AFTER_REVIEW.md。R93第3条：所有已定位fills读者及通知/报告非消费者的证据、测试、搜索边界/SHA见docs/review/R93_NAV_NULL_COMPATIBILITY.md及源码扫描索引。

第4条仍待执行：两个自然交易日，两个账户副本、实际09:26新格式影子CSV，经正常合法S10路径读取并记录，不改生产账本/配置/任务。逐项对比现金、持仓、成交与NAV；生产没有executions时记不可观察，不能假称成交全等。所有差异需逐条解释并交审查方。合成通过不替代真实两日结果。

第5条安装必须另获用户授权，且只在**fill_pm真实完成之后、21:35之前**。两账户需当日final、非pending且任务非deferred；不足窗口则不装。整包统一版本，保证当晚计划与次日竞价生产/消费一致。注册表不合格不自动migrate，不改冻结配置或任务。

回滚：使用该次获准安装前真实生产字节备份及before SHA恢复源码，不把未部署PR父版当作生产baseline。保留新账本、顺延state、报价、告警、unseal与registry链，不能回卷或重置额度；先核新增顺延状态与null读者兼容，再由审查方安排回退，不丢持仓、不把null改0。Git历史仅追加，不force push。

编译、正常/严格结果和逐文件来源/SHA由docs/evidence/R93/ACCEPTANCE.json与docs/review/R93_FILE_REVIEW.json提供。真实登记核对、两日影子、安装均尚未进行。本追加没有修改线上注册表、生产代码、账本或调度。


最终字节验收：全部64份.py编译通过；正常75/75、严格75/75。含实际Engine2递补、两个账户missing/no_match、缺报价及推定停牌卖出跨日恢复、null读者和复审门负例。原文见同包ACCEPTANCE.json及acceptance最终目录，合成验收SHA256=0e2fc05eca23e58219915b79737c058a6bfea2f8a3dc11b9160f75cac95de282。此前未冻结源码阶段的两份拒绝结果已在原目录保留，不计为最终验收。
