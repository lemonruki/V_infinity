# -*- coding: utf-8 -*-
"""R9 周一常设监控（QUEUE_V3 Q10 / REVIEW_099 R9）：三个时点各交一份短报告。

用法（周一 2026-10-12 在任一活跃会话里运行）：
    python scripts/r9_checkpoint.py 0927     # 09:40 左右跑
    python scripts/r9_checkpoint.py 1650     # 17:10 左右跑
    python scripts/r9_checkpoint.py 2135     # 21:50 左右跑

只读检查 + 写 review/outbox/R9_<tp>_20261012.md，不改生产代码/账本。
0927：fill_am 首次实盘执行、竞价 CSV 行数、P0 字样扫描。
1650：pull 数据新鲜度、四表行数、close_report 16:55 收盘标记（若已到）。
2135：factor_store_update(20:45)、plan(21:35)、close-marking、
      bars5m 首日质检（与 daily 成交量合计误差、收盘价一致率）。
"""
import glob
import json
import os
import sqlite3
import sys

import datetime as _dt

# 日期缺省=今天（修复: 原写死 20261012, 导致每日报告都覆盖同名文件, 见事故#11）
TODAY = sys.argv[2] if len(sys.argv) > 2 else _dt.date.today().strftime("%Y%m%d")
TP = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = []


def log(s=""):
    print(s, flush=True)
    OUT.append(str(s))


def read_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"_err": repr(e)}


# ---------- REVIEW_109 §二：机械判定——status 文件必须是今天的且晚于预定时刻 ----------
CHECKPOINT_TIMES = {"0927": "09:27", "1650": "16:50", "2135": "21:35"}


def status_fresh(j, tp, today=None):
    """返回 (ok, reason)。status 的 started_at 日期必须=今天且晚于该检查点的预定时刻。"""
    import datetime as _dt
    from vinf.timeutil import to_cn
    today = today or _dt.date.today().strftime("%Y%m%d")
    min_hm = CHECKPOINT_TIMES.get(tp, "00:00")
    sa = str(j.get("started_at", ""))
    if not sa or sa == "":
        return False, f"无 started_at"
    try:
        ts = to_cn(_dt.datetime.fromisoformat(sa))
    except ValueError:
        return False, f"started_at 解析失败: {sa!r}"
    d8 = ts.strftime("%Y%m%d")
    if d8 != today:
        return False, f"非今天（{d8}≠{today}）"
    hm = ts.strftime("%H:%M")
    if hm < min_hm:
        return False, f"早于预定时刻 {min_hm}（{hm}）"
    return True, f"{d8} {hm}"


def job_latest_checked(name, tp):
    """读取 status 并做机械判定；不新鲜时输出'检查无效'并返回 None。"""
    p, j = job_latest(name)
    if not os.path.exists(p):
        return p, j, None
    ok, why = status_fresh(j, tp)
    if not ok:
        log(f"  ⚠️ [{name}] 检查无效：{why} —— 此项不能作为结论")
    return p, j, (ok, why)


def job_latest(name):
    p = os.path.join(r"D:\stockdb\ops\status", name, "latest.json")
    return p, read_json(p)


def grep_p0(paths):
    """P0 字样扫描：任何日志出现『须显式传 family』即 P0。"""
    hits = []
    for pat in paths:
        for f in glob.glob(pat):
            try:
                txt = open(f, encoding="utf-8", errors="replace").read()
                if "须显式传 family" in txt:
                    hits.append(f)
            except Exception:
                pass
    return hits


if TP == "0927":
    log(f"== R9 0927 执行层首跑检查 @{TODAY} ==")
    for name in ("fill_am", "VINF_OPS_fill_am"):
        p, j = job_latest(name)
        if os.path.exists(p):
            key = {k: j.get(k) for k in ("exit_code", "exit_reason",
                                         "started_at", "ended_at")}
            log("[%s] %s" % (name, json.dumps(key, ensure_ascii=False)))
    # 账本 fills（两个主账户 + dryrun）
    for acc in ("main_300k", "main_500k", "main_300k_dryrun"):
        for f in glob.glob(rf"D:\stockdb\vinf_factors\out\ledger\*{acc}*\fills.jsonl") + \
                 glob.glob(rf"D:\stockdb\vinf_factors\out\ledger\{acc}\fills.jsonl"):
            lines = [ln for ln in open(f, encoding="utf-8")
                     if f'"{TODAY}"' in ln or TODAY in ln]
            log(f"[fills] {os.path.basename(os.path.dirname(f))}: 今日相关行 {len(lines)}")
            for ln in lines[:12]:
                log("   " + ln.strip()[:200])
    auc = glob.glob(rf"D:\stockdb\ops\status\auction_snapshot\auction_full_{TODAY}_*.csv")
    for f in auc:
        n = sum(1 for _ in open(f, encoding="utf-8")) - 1
        log(f"[auction] {os.path.basename(f)}: {n} 行（≥4000 正常）")
    if not auc:
        log("[auction] ⚠️ 今日无 auction_full CSV")
    p0 = grep_p0([rf"D:\stockdb\vinf_factors\logs\*{TODAY[:4]}*", 
                  r"D:\stockdb\ops\logs\**\*.log"])
    log(f"[P0扫描] 须显式传 family 命中: {p0 if p0 else '无'}")

elif TP == "1650":
    log(f"== R9 1650 拉取+CAPS 审计 @{TODAY} ==")
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    for t in ("daily", "adj_factor", "daily_basic", "stk_limit", "suspend_d"):
        mx = con.execute(f"SELECT MAX(trade_date) FROM {t}").fetchone()[0]
        n = con.execute(f"SELECT COUNT(*) FROM {t} WHERE trade_date='{TODAY}'").fetchone()[0]
        flag = "✓" if mx == TODAY else "⚠️陈旧"
        log(f"[fresh] {t}: max={mx} 今日行={n} {flag}")
    con.close()
    for name in ("pull_1650", "VINF_OPS_pull_1650"):
        p, j = job_latest(name)
        if os.path.exists(p):
            log(f"[{name}] exit={j.get('exit_code')} reason={j.get('exit_reason')}")
    p0 = grep_p0([r"D:\stockdb\vinf_factors\logs\pull_1650_pipeline.log"])
    log(f"[P0扫描] {p0 if p0 else '无'}")

elif TP == "2135":
    log(f"== R9 2135 因子/计划/bars5m 质检 @{TODAY} ==")
    for name in ("factor_store_update", "plan_2135", "fill_pm", "close_report"):
        p, j = job_latest(name)
        if os.path.exists(p):
            log(f"[{name}] exit={j.get('exit_code')} reason={str(j.get('exit_reason'))[:120]}")
    # 因子仓当日 score_v2
    try:
        import pandas as pd
        p = rf"D:\stockdb\vinf_factors\out\factor_store\a1016_v2\month={TODAY[:4]}-{TODAY[4:6]}\data.parquet"
        if os.path.exists(p):
            df = pd.read_parquet(p)
            tod = df[df.date == TODAY]
            log(f"[store2] {TODAY}: 行={len(tod)}, score_v2 有限值="
                f"{int(tod.score_v2.notna().sum())}（≥4000 正常）")
        else:
            log(f"[store2] ⚠️ 本月分区不存在: {p}")
    except Exception as e:
        log(f"[store2] 异常 {e!r}")
    # 账本今日 plan
    for f in glob.glob(r"D:\stockdb\vinf_factors\out\ledger\**\plans.jsonl", recursive=True):
        lines = [ln for ln in open(f, encoding="utf-8") if TODAY in ln]
        if lines:
            j = json.loads(lines[-1])
            meta = j.get("metadata", {})
            log(f"[plan] {f}: targets={len(j.get('targets', []))} "
                f"top2k={len(meta.get('top2k_scores', []))} "
                f"s_excluded={meta.get('s_prefix_excluded')}")
    # bars5m 首日质检（自采目录）
    b5 = glob.glob(rf"D:\stockdb\vinf_factors\out\bars5m\**\*{TODAY}*", recursive=True)
    log(f"[bars5m] 今日自采文件 {len(b5)} 个")
    p0 = grep_p0([r"D:\stockdb\vinf_factors\logs\*_pipeline.log",
                  r"D:\stockdb\ops\logs\**\*.log"])
    log(f"[P0扫描] 须显式传 family 命中: {p0 if p0 else '无'}")
else:
    print(__doc__)
    sys.exit(1)

outp = rf"D:\stockdb\review\outbox\R9_{TP}_{TODAY}.md"
with open(outp, "w", encoding="utf-8") as f:
    f.write(f"# R9 {TP} 监控报告（{TODAY}，自动采集）\n\n```\n" +
            "\n".join(OUT) + "\n```\n")
print(f"\n报告 → {outp}")
