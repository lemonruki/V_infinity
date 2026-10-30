# R93 §3：fills.nav=null 读者核对

范围：当前vinf_factors生产入口、PR #46新增入口，以及D盘源码工作树的直接fills路径/属性引用。只读源码，不读真实fills或行情。NAV_READER_SOURCE_SCAN.json列出检索边界、41份匹配源码及SHA，其中当前生产目录5份；其他36份是工作树/镜像，不是本PR部署目标。动态外部程序、未交付代码不能据此宣称兼容。

| 读者 | 实际读取／null处理 | 证据与用例 |
|---|---|---|
| vinf/bt/frozen.py `_last_hash`、`verify_chain` | 前者只取hash；后者对原JSON重算哈希，不float(nav)，null原样参与哈希，不写成0 | `test_null_nav_chain_phase_restore_and_final_zero_are_compatible`；原历史前缀不重写用例 |
| vinf/bt/planfill.py `_am_exec_line_exists`、`_day_already_marked` | 读state.rebalance/nav_pending/am_events_applied；pending不会被当成收盘结果；不依赖nav的真假值，合法final=0仍是final | 同上；原非换仓缺计划、AM/PM去重用例 |
| vinf/bt/executor.py `restore_from_ledger` | 从state.cash/positions/inception恢复，不对row.nav做类型转换；缺轴显式失败 | 同上以及`test_ledger_restore_never_silently_drops_a_holding` |
| PR新增vinf/ops/jobs.py `job_fill_am` | 从最后一条state取持仓代码，不读取nav数值；返回的AM记录允许None | 实际双账户job测试，missing与no_match两档均写pending null且幂等 |
| scripts/r9_checkpoint.py 0927分支 | 原样读取/截取JSON文本，只数行和打印；不将nav强制转float | 复制原件SHA绑定的AST分支在内存夹具执行，`test_r9_raw_observer_preserves_null_without_numeric_cast`；不执行整个运维脚本或数据库分支 |
| scripts/executor_equiv_2025h2.py | 账本遍历取state及trades，navs[t]来自16:55 nav_only调用的收盘返回值；AM只检查nav_pending，不把AM null送收益计算 | 源码111–128、142–160；本轮不重跑封存2025回放。AM/PM真实接口合成已覆盖此数据流 |
| 新tools/review/r93_shadow.py `last_final`、`compare_rows` | 明确排除None与pending，保留真正final=0；缺收盘记录返回NOT_READY，不补0；成交字段不存在为不可观察而非空成交 | null/final0与缺产物负例、逐字段差分测试 |

通知与报告的核对也必须区分来源：`vinf/ops/notify.py _plan_summary_lines`读plans.jsonl而非fills，不使用账户nav；合成同时提供pending null fills，计划摘要正常。该函数仅修正文件句柄为with关闭，输出语义不变。`send_morning_report/send_evening_report`调用计划摘要和状态摘要，不从fills生成收益。`vinf/bt/report.py`处理回测run_result['nav']数组，不是冻结账户fills消费者，不能把它的数组类型约束套到上午账本。

工作树镜像未安装新writer，也不作为本次生产部署目标；本表不授权它们读取新生产账本或运行封存回放。以后新增NAV统计消费者应只消费final行，保留缺口/pending，禁止`nav or 0`、把None填0、把缺收盘当收益归零。
