# 生产目录 Git 取证报告 (REVIEW_131-1, 只读, 2026-10-18 04:10)

依据: REVIEW_131 指令"查清楚(只读,现在做,最优先)"。全部证据来自 `git reflog --date=iso` /
`git diff --stat` / `git show --stat` / `schtasks /query` / `grep`, 零写入。

## 一、分支切换与提交时间线 (10-10 起)

| 时刻 | 事件 |
|---|---|
| 10-10 ~ 10-13 23:36 | 全程在 **master** 分支; 最后一笔 eb5f291 (10-13 23:36, "AERP L1 close script + store-apps/notify-evening fix scripts", 纯新增3个脚本: aerp_l1_close_unseal.py / 2个ps1) |
| **10-14 00:44:24** | `checkout: moving from master to zscan-lib-20261014` — 研究分支从 master@eb5f291 切出 |
| 10-14 00:52 ~ 10-15 02:39 | zscan-lib 上 40 笔研究提交 (终端 f41fe40) |
| 10-15 02:39 ~ 10-18 02:21 | HEAD 停在 f41fe40 (zscan-lib) |
| 10-18 02:21:59 | `checkout: moving from zscan-lib-20261014 to review-122-survivors-spec`, 3笔提交至 **f2e0176 (当前HEAD)** |

## 二、plan(21:35)/fill(09:27) 每日运行的代码状态

| 交易日 | fill 09:27 运行于 | plan 21:35 运行于 | 备注 |
|---|---|---|---|
| 10-12 一(实盘首日) | master@0bebf1f (06:37) | master@789a7e9 (18:03) | 20:45 factor_store_update NameError(缺import)→因子仓未更新, 当晚计划用10/9旧分数; **21:41 P0修复 = vinf/ops/jobs.py +1行 import, 全周唯一一笔生产代码实质变更** |
| 10-13 二 | master@0c7e760 (10-12 23:12) | master@69665ed (19:14) | 23:36 eb5f291 收官(纯新增, 不改既有代码) |
| 10-14 三 | zscan-lib@1f7e077 (07:08) | zscan-lib@5dc5fbd (21:08) | 00:44 已切研究分支。**09:27:36 与 09:28:40 两笔提交落在 fill 启动后 36秒/98秒**, 但 `git show --name-only` 证实只动 scripts/zscan_1619_register.py 与 scripts/zscan_lib_run.py(研究脚本); fill 的 import 在启动头几秒已完成, 生产路径字节未变 |
| 10-15 四 | zscan-lib@f41fe40 (02:39) | **plan 失败** (integrity_gate 超时, 盘中研究任务挤压资源) | |
| 10-16 五 | zscan-lib@f41fe40 — 无计划 → 两账户零成交 | (同状态) | |

## 三、生产路径差异 (核心结论)

`git diff --stat eb5f291..f2e0176 -- vinf/ops/ vinf/bt/ vinf/data/ vinf/factors/ scripts/rebuild.py scripts/jobs.py`:

```
 vinf/data/pit_grids.py | 877 ++++++... (新增文件)
 1 file changed, 877 insertions(+)
```

- **零修改、零删除**; 唯一新增 pit_grids.py (研究用 PIT 网格)。
- grep 证实 vinf/ops/、vinf/bt/、vinf/factors/、scripts/jobs.py、scripts/rebuild.py **无任何位置导入 pit_grids 或 vinf.alpha** — 该文件仅被 scripts/zscan_*.py 研究脚本引用, 对生产惰性。
- **结论: 分支污染是状态/纪律问题, 不是行为问题。** 10-14 00:44 起生产定时任务运行在研究分支检出之下, 但 plan/fill/采集执行的生产代码字节与 master 完全一致; 10-12→10-16 生产行为的唯一实质变化是 10-12 晚有意的 P0 修复(+1行import)。已实现的损害(10-15 plan 失败→10-16 零成交)来自盘中研究进程挤压(integrity_gate 超时), 与代码差异无关 (INCIDENT_1015_1016 已记录)。

## 四、未提交工作区 (取证时点)

- 修改未提交: `vinf/alpha/{registry,zscan_batch3,zscan_meta}.py` (REVIEW_126-128 封存守卫修复), `scripts/r2_bars5m_v2.py`, 10+ 研究脚本, docs, logs, out/research。
- **无任何生产路径文件处于未提交修改状态。**
- eval/ 下约 40 个 10-06/07 研究产物为未提交删除(删除时点不可考, 不影响生产)。
- 生产定时任务完好: fill_am 09:27 / fill_pm 16:55 / plan 21:35 / factor_store_update 20:45 / factor_1705/2100 / pull / notify / bars5m / auction 全部"就绪"。
- R9: **不存在任何 VINF R9 计划任务(含禁用的)** — r9_checkpoint.py 只是脚本(10-11 提交), 从未注册, 之前靠手动执行, 10-14 起研究占满注意力后中断 (REVIEW_131-4 的原因说明)。

## 五、恢复含义 (REVIEW_131-2, 待 AUTH:PROD-RESTORE-BASELINE, 周一 07:30)

1. 先等/停两个后台研究任务 (pool_baseline PID 26524; segment curves 已重启带检查点) — checkout 会从工作区删除 zscan 分支已提交的研究文件, 不与运行中进程纠缠。
2. 未提交的 vinf/alpha 守卫修复**必须先提交到 review-122-survivors-spec** — 否则 git 拒绝 checkout(本地修改会被分支切换覆盖)。
3. `git checkout master` (→eb5f291)。因生产路径字节本就一致, **切换零行为变化**; schtasks 无需改动。
4. 验证: git status 干净(仅允许未跟踪研究文件) + plan 干跑对比 10-13 输出。
5. 恢复后再做: bars5m_qa 注册 (REVIEW_131-3, AUTH 已签) + R9 三时点计划任务注册 (REVIEW_131-4)。

## 六、诚实声明

- 表中"运行于 commit X"= 该时刻 HEAD 的已提交状态; 未提交工作区在历史时点的内容无法从 git 完全重构。但当前时点生产路径零未提交修改, 且 10-14 后分支上没有任何生产路径提交, 交叉印证历史时点生产字节亦未漂移。
- 10-12 当晚 plan 使用 10/9 旧因子分数(20:45 任务失败所致)是实盘首日的真实瑕疵, 与本取证无关但一并记录。
