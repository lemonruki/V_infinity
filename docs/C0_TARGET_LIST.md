# C0 靶子清单（Zcode 供云端 C0 用，2026-10-11 23:48）
REVIEW_105 §二：24 个测试在运行时连写死的本机路径（库存在所以本机全绿）。
本清单按「直接硬编码 + 传递依赖」两条线扫出靶子超集（未必恰好 24 个，云端以
Linux 实跑失败清单为准）：

**直接硬编码本机路径（未标 needs_db）**
- tests/test_golden_a1016.py —— D:/stockdb/gpt279/factor_library_longterm.db、v∞监控日报 JSON

**传递依赖（import 的模块在运行时触碰本机路径/DB/注册表/账本目录）**
| 文件 | 依赖 |
|---|---|
| test_bars5m.py | vinf.ops（任务根路径/日志） |
| test_dryrun_routing.py | vinf.ops |
| test_exec_rules.py | vinf.research.protocol（unseal_registry 绝对路径） |
| test_gate_canary.py | vinf.research.protocol |
| test_notify_gate.py | vinf.ops（ALERTS 路径） |
| test_pipeline_jobs.py | vinf.ops（_pull_exit4_gate 连库） |
| test_pit.py | research_engine + protocol |
| test_planfill.py | vinf.bt.planfill（LEDGER_DIR/DRYRUN 目录默认本机） |
| test_protocol_ledger.py | vinf.research.protocol |
| test_r3_queue.py | vinf.factors.store + vinf.ops |
| test_store_qa.py | vinf.factors.store（VINF_FACTOR_STORE 默认本机 out/） |
| test_vinf_ops.py | vinf.ops |

**修法边界（审查方 §二）**：不改生产行为、不改断言；临时 sqlite/夹具优先；
路径默认值建议改为「环境变量 + 测试用 tmp_path 注入」，或把模块级绝对常量改为
函数内惰性解析（保持本机默认不变）。
