# R82 空对照诊断

证据等级：源码顺序直接检验通过；历史所有空集逐次原因未验证。

`vinf/ops/bars5m_jobs.py job_bars5m_collect`在15:03结束采集后立即调用`_synthesize`。原`vinf/data/bars5m.py qa_vs_daily`仅查同日且代码集合匹配的daily；此时16:50的pull_1650尚未启动。原`scripts/bars5m_qa_fix.py`的头部已经明确记录该时序原因，并在17:10读取已落盘bar重新质检。因此收盘采集exit4与17:10QA通过可以同时发生，不能由前者证明分钟数据坏值。

候选保留同日过滤，不改日期找邻日凑对照。第一条查询空时，只做同日`SELECT 1 ... LIMIT 1`：同日零行标source_missing_for_date；同日有行但匹配零行标code_key_mismatch（含代码集无交集，不推断一定是格式错）。本轮未读取业务行来回填历史根因。合成测试含正确日期但错代码、正确代码但旧日期、同日源空、有效源、坏价。

空集输出`pass=null`、`qa_status=not_executed`、中文“质检未执行”，保留空集原因和比较数。runner在合成无其他失败时返回2；未执行不创建质量认证。close_complete=False仍使合成失败，不能被空QA遮蔽。研究P-MIN1仍须有真正的非空质量通过证据及分钟数据整理，不能凭本PR合成测试启动。
