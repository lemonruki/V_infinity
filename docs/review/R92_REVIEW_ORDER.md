# R92逐文件审查顺序（候选，不是安装令）

推进G0生产可靠性、G1真实前推执行；按R92把PR46和R87–R91合并审查。

1. 先核auction.py、auction_io.py、auction_thresholds.py：分类、不借16:50停牌表作AM证据、固定重试/池阈值；方案B不得出现。
2. 再核executor.py、planfill.py、frozen.py：实际Engine2递补、卖出队列跨进程/跨网格身份、非换仓AM卖出/PM去重、估值来源入实际hash链。
3. 核jobs.py：09:26供应商日期时钟、原始代理字段保留；09:27读/重试/报警/两个账户调用。无人工确认不得把missing_quote当作普通可交易或停牌；无重新采全市场/改任务。
4. 核protocol.py、registry_tool.py、registry_audit.py、accept_c5_walkforward.py：六API兼容、唯一ID、有限holdout、C5同仓，真实注册表未改。
5. 核原PR46未改部分：纯DB读重试、关键告警去重/置顶、非换仓缺计划不级联、空QA未执行。
6. 对照FILE_REVIEW.json逐文件SHA及TEST原文；独立检查CHECK_DELIVERY。合成通过不等于自然链通过，未装生产。

合并后仍应另签安装令：先新工具对真实注册表只读verify，任何ID/链不合格即停，不自动迁移。源码/快照生产者和消费者同批安装于下一次09:26之前，原任务时间不改；不能在当日上午用旧格式CSV试跑来补历史成交。回滚遵循PR正文，不回滚账户或额度。
