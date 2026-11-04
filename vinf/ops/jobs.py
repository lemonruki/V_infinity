# -*- coding: utf-8 -*-
"""第一批迁移任务（PLAN_ROLES_MIGRATION 第一节表）：
- news_collect：新闻全部渠道（07:00–24:00 每 30 分钟提案）
- health_check：拉取/因子/新闻按时性与新鲜度 + 磁盘内存（08:00 与 22:00）
- holdings_snapshot：持仓快照（交易日 15:30；包装 review 脚本，执行前校验 sha）
"""
import hashlib
import glob as _glob
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, r"D:\stockdb\vinf_factors")

from vinf.timeutil import now_cn, to_cn

from .runner import JobSpec, PROJECT, VENV_PY
from .prod_reliability import (read_job_budget, read_retry, bounded_connection,
                               check_required_starts)
from .bars5m_jobs import job_bars5m_collect, job_bars5m_wd

NEWS_DB = r"D:\stockdb\news\news.db"
OLD_OPS_STATUS = r"D:\stockdb\ops\status"          # 既有 VINF_pull_*/factor_* 平铺 JSON
PROJECT_OUT = r"D:\stockdb\vinf_factors\out"
HOLDINGS_SCRIPT = r"D:\stockdb\review\scripts\holdings_snapshot_v1_1.py"
HOLDINGS_SHA = "c17927b06fc8be0b2aced4fe6f48659b2a48f44499be6c7911787c93cb926364"
HOLDINGS_CODES_FILE = r"D:\stockdb\ops\holdings_codes.txt"
HOLDINGS_OUT_BASE = r"D:\stockdb\review\evidence"


def _step(name, ok, **kw):
    d = {"name": name, "ok": bool(ok)}
    d.update(kw)
    return d


def job_news_collect(rec):
    from vinf.news.collector import Collector
    from vinf.news.channels import (Eastmoney724Source, Sina724Source, WallstreetcnSource,
                                     ThsKuaixunSource, CninfoSource, SecEdgarSource,
                                     FedRssSource)
    from vinf.data.core import connect_ro
    from vinf.news.sessions import TradeCalendar
    cal_con = connect_ro()
    srcs = [cls() for cls in (Eastmoney724Source, Sina724Source, WallstreetcnSource,
                              ThsKuaixunSource, CninfoSource, SecEdgarSource, FedRssSource)]
    c = Collector(cal_con=cal_con)                 # Collector 内部自建 TradeCalendar
    rid = c.run(srcs, slot="ops", ch_timeout_s=120, watchdog_s=540)
    row = c.con.execute("SELECT * FROM runs WHERE run_id=?", (rid,)).fetchone()
    c.con.close()
    cal_con.close()
    n_by = json.loads(row["n_by_source"] or "{}")
    cov = json.loads(row["coverage"] or "{}")
    errs = json.loads(row["errors"] or "[]")
    errs_detail = [{"source": e.get("source"), "error": str(e.get("error"))[:160]}
                   for e in errs]
    steps = []
    for name, n in n_by.items():
        e_this = [e for e in errs if e.get("source") == name]
        is_dns = any("gaierror" in str(e.get("error", "")) or
                     "getaddrinfo" in str(e.get("error", "")) for e in e_this)
        is_timeout = any("timeout" in str(e.get("error", "")) for e in e_this)
        cov_n = cov.get(name) or {}
        skipped = cov_n.get("disabled") is True
        # REVIEW_073 0.3：disabled 有意停用不算失败；no_data 只在高频源+
        # 活跃时段才算失败。只有异常/超时/覆盖率异常才 exit 4。
        if skipped:
            ok, reason = True, "disabled（有意停用）"
        elif is_dns:
            ok, reason = False, "dns_error"
        elif is_timeout:
            ok, reason = False, "timeout"
        elif e_this:
            ok, reason = False, "error"
        elif n == 0 and cov_n.get("coverage", 0) == 0:
            high_freq = name in ("east_724", "sina_724", "wallstreetcn",
                                 "ths_kuaixun")
            hour = now_cn().hour
            if high_freq and 7 <= hour <= 23:
                ok, reason = False, "no_data_in_active_hours"
            else:
                ok, reason = True, "no_data_off_hours"
        else:
            ok, reason = True, ""
        # REVIEW_084 五.2：非核心渠道失败只记渠道级警告，不算任务失败
        # 核心渠道 = cninfo（公告）+ 持仓相关；其余（fed/edgar/ths 等）失败降级
        CORE_CHANNELS = {"cninfo", "east_724", "sina_724"}
        if not ok and name not in CORE_CHANNELS:
            ok = True
            reason = f"channel_warn（非核心）: {reason}"
        steps.append(_step(f"src_{name}", ok=ok, reason=reason, rows=n,
                           coverage=cov_n,
                           error=(e_this[0].get("error", "")[:120] if e_this else "")))
    steps.append(_step("run_status", row["status"] == "ok", status=row["status"]))
    # REVIEW_065 〇.4：每条错误的渠道名与摘要写进状态（可查看）
    errs_detail = [{"source": e.get("source"), "error": str(e.get("error"))[:160]}
                   for e in errs]
    metrics = {"total_inserted": int(sum(n_by.values())), "run_status": row["status"],
               "window_from": row["window_from"], "window_to": row["window_to"],
               "n_errors": len(errs), "errors_detail": errs_detail}
    return {"steps": steps, "metrics": metrics, "errors_detail": errs_detail}


def _ops_due_checks(now):
    """VINF_OPS 计划任务漏跑检测（SCHED_REVIEW 三.3：该跑的没有当日状态就报警；
    已跑但失败的，其自身告警已发，这里只记 exit 码不再重复判失败）。"""
    due_ops = {"auction_full": (9, 30),           # auction_snapshot 已停用（10/8 AUTH:405Z7）
               "sector_snapshot": (15, 25), "holdings_snapshot": (15, 35),
               "notify_evening": (22, 47)}
    steps = []
    for name, (hh, mm) in due_ops.items():
        if (now.hour, now.minute) < (hh, mm):
            continue                                  # 未到点，不查
        lp = os.path.join(OLD_OPS_STATUS, name, "latest.json")
        ran_today, detail = False, {"expect": name}
        if os.path.isfile(lp):
            try:
                j = json.load(open(lp, encoding="utf-8"))
                st = to_cn(datetime.fromisoformat(j["started_at"]))
                ran_today = st.date() == now.date()
                detail.update(started=j["started_at"], exit=j.get("exit_code"))
            except Exception as e:
                detail["err"] = repr(e)
        steps.append(_step(f"opsrun_{name}", ran_today, **detail))
    return steps


def job_health_check(rec):
    steps = []
    now = now_cn()
    today = now.strftime("%Y%m%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y%m%d")
    # 1) 既有拉取/因子计划任务（REVIEW_080 ④：拉取改看数据新鲜度，不看退出码——
    #    按月刷新没跑完时 pull exit 4 但日频数据已齐，按退出码会天天误报）
    due = {"factor_1705": (17, 25), "factor_2100": (21, 20)}
    ack = {}
    ack_path = os.path.join(OLD_OPS_STATUS, "ACKNOWLEDGED.md")
    if os.path.isfile(ack_path):
        for ln in open(ack_path, encoding="utf-8"):
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 3:
                ack[parts[0]] = (parts[1], parts[2])       # key -> (原因, 审查结论编号)
    for name, (hh, mm) in due.items():
        not_due = (now.hour, now.minute) < (hh, mm)
        expect_day = yesterday if not_due else today
        # 对抗审查 20261010 P1-1：factor 任务已收进 vinf.ops 运行器（c2），
        # 旧平铺 status 文件（run_job.py 写）停更——改读运行器的
        # status/<job>/latest.json（started_at 当日 + exit_code 判定）。
        p = os.path.join(OLD_OPS_STATUS, name, "latest.json")
        ok = False
        detail = {"expect": p}
        if os.path.isfile(p):
            try:
                j = json.load(open(p, encoding="utf-8"))
                st = to_cn(datetime.fromisoformat(j["started_at"]))
                ran_today = st.date() == (now - timedelta(days=1) if not_due else now).date()
                ok = ran_today and j.get("exit_code") in (0, 2)
                detail.update({"exit": j.get("exit_code"),
                               "finished": j.get("ended_at", "")})
            except Exception as e:
                ok, detail = False, {"err": repr(e)}
        key = f"{name}_{expect_day}"
        if not ok and key in ack:
            ok = True                                   # 已核实无害：不再重复告警
            detail["acknowledged"] = ack[key]
        steps.append(_step(name, ok, note="旧版对照", **detail))
    # 1a) 拉取任务 → 数据新鲜度（REVIEW_080 ④：max(trade_date)==今天）
    if (now.hour, now.minute) >= (17, 10):
        try:
            from vinf.data.core import connect_ro as _cro
            _c = _cro()
            _fresh = {t: _c.execute(f"SELECT MAX(trade_date) FROM {t}").fetchone()[0]
                      for t in ("daily", "adj_factor", "daily_basic", "stk_limit",
                                "suspend_d")}
            _c.close()
            steps.append(_step("pull_data_fresh", all(v == today for v in _fresh.values()),
                               **_fresh))
        except Exception as e:
            steps.append(_step("pull_data_fresh", False, err=repr(e)[:80]))
    # 1b) VINF_OPS 计划任务漏跑检测（SCHED_REVIEW 三.3）
    steps += _ops_due_checks(now)
    if (now.hour, now.minute) >= (21, 40):
        from .runner import OPS_ROOT, _is_trade_day
        trade_day, _ = _is_trade_day()
        if trade_day:
            starts = check_required_starts(OPS_ROOT, now,
                unseal_file=os.path.join(PROJECT, "out", "research", "unseal_log.jsonl"))
            steps += [_step("started_" + job, info["started"], **info)
                      for job, info in starts.items()]
    # 2) 新闻：最近一次 run 的新鲜度与状态（≤90 分钟应有成功运行）
    try:
        con = sqlite3.connect(f"file:{NEWS_DB}?mode=ro", uri=True)
        r = con.execute("SELECT started_at, status FROM runs "
                        "ORDER BY started_at DESC LIMIT 1").fetchone()
        con.close()
        if r is None:
            steps.append(_step("news_last_run", False, note="无运行记录"))
        else:
            st = to_cn(datetime.fromisoformat(r[0]))
            age_min = (now_cn() - st).total_seconds() / 60
            # running 且未超时 → 正常（REVIEW 23:05）
            if r[1] == "running" and age_min <= 15:
                steps.append(_step("news_last_run", True, status="running",
                                   age_min=round(age_min, 1)))
            else:
                steps.append(_step("news_last_run",
                                   r[1] == "ok" and age_min <= 90,
                                   status=r[1], age_min=round(age_min, 1)))
    except Exception as e:
        steps.append(_step("news_last_run", False, err=repr(e)))
    # 3) 时区（SYSTEM_SPEC v1.7 §3.1：本机必须 China Standard Time）
    try:
        tz = subprocess.run(["tzutil", "/g"], capture_output=True, text=True,
                            timeout=15).stdout.strip()
        steps.append(_step("timezone_cn", tz == "China Standard Time", tz=tz))
    except Exception as e:
        steps.append(_step("timezone_cn", False, err=repr(e)))
    # 4) 磁盘：D 盘剩余
    import psutil
    du = psutil.disk_usage("D:\\")
    # REVIEW_071 三.3：磁盘阈值改为 <30G 一般 / <15G 重要（60G 对本机太高）
    free_gb = du.free / 1e9
    steps.append(_step("disk_D", free_gb >= 30, free_gb=round(free_gb, 1),
                       level="重要" if free_gb < 15 else "一般"))
    # 5) 内存
    vm = psutil.virtual_memory()
    steps.append(_step("memory", vm.available / 1e9 >= 2,
                       available_gb=round(vm.available / 1e9, 1), used_pct=vm.percent))
    # 6) cninfo 当日入库检查（REVIEW_066：交易日 16:00 后 cninfo 为 0 → 告警）
    try:
        from .runner import _is_trade_day
        td_ok, td_info = _is_trade_day()
        if td_ok and (now.hour, now.minute) >= (16, 0):
            con2 = sqlite3.connect(f"file:{NEWS_DB}?mode=ro", uri=True)
            n_cn = con2.execute(
                "SELECT COUNT(*) FROM items WHERE source='cninfo' "
                "AND substr(collect_time,1,10)=?",
                (now.strftime("%Y-%m-%d"),)).fetchone()[0]
            con2.close()
            steps.append(_step("cninfo_today", n_cn > 0, n_items=n_cn,
                               note="交易日16:00后cninfo为0→告警"))
        else:
            steps.append(_step("cninfo_today", True,
                               note=f"非检查时段（交易日={td_ok}, {now.strftime('%H:%M')}）"))
    except Exception as e:
        steps.append(_step("cninfo_today", False, err=repr(e)[:80]))
    metrics = {"n_failed": sum(1 for s in steps if not s["ok"]),
               "disk_free_gb": round(du.free / 1e9, 1),
               "mem_avail_gb": round(vm.available / 1e9, 1)}
    return {"steps": steps, "metrics": metrics}


def job_holdings_snapshot(rec):
    # sha 校验（审查方脚本，先验指纹再执行）
    sha = hashlib.sha256(open(HOLDINGS_SCRIPT, "rb").read()).hexdigest()
    if sha != HOLDINGS_SHA:
        return {"steps": [_step("sha_check", False, expect=HOLDINGS_SHA[:12], got=sha[:12])],
                "metrics": {"aborted": "sha_mismatch"}}
    # REVIEW_076：持仓一律以 HOLDINGS_USER csv 为准（旧硬编码兜底含 001225，
    # 用户清单没有——已废弃；codes.txt 也不再读，避免双源漂移）
    codes = sorted(_holdings_codes())
    if not codes:
        return {"steps": [_step("holdings_source", False,
                                note=f"{HOLDINGS_USER_CSV} 无有效行")],
                "metrics": {"aborted": "no_holdings"}}
    out = os.path.join(HOLDINGS_OUT_BASE, "holdings_" + now_cn().strftime("%Y%m%d"))
    r = subprocess.run([sys.executable, HOLDINGS_SCRIPT, "--codes", ",".join(codes),
                        "--out", out], capture_output=True, text=True, timeout=1500)
    tail = (r.stdout or r.stderr).strip().splitlines()[-5:]
    n_files = sum(len(fs) for _, _, fs in os.walk(out)) if os.path.isdir(out) else 0
    return {"steps": [_step("sha_check", True),
                      _step("snapshot", r.returncode == 0, rc=r.returncode,
                            out=out, n_files=n_files, tail=tail)],
            "metrics": {"rc": r.returncode, "n_files": n_files, "n_codes": len(codes)}}




# ===== 第二批：替代 AutoClaw 三个数据采集任务（MIGRATION_DECISIONS 二，2026-10-07）=====
# 旧脚本 collectors289.py 只读盘点（2026-10-07）：
#   auction_snapshot: event_data.db 表(date,code,name,open,prev_close,bid,ask,ts)，
#     流动性 top100（full_market_daily.db close*volume≥20260901），新浪 hq，0915-0930 窗口
#   announcements:   (code,title,notice_date,ts_collected)，东财 np-anotice，top300 各 20 条
#   industry_daily:  (date,board,code,name,chg,ts)，腾讯 rank——旧代码 bug：board 恒空、
#     chg 实存 zxj 价格指数。已积累文件全部保留。
EVENT_DB = r"D:\stockdb\event_data.db"
FM_DB = r"D:\stockdb\gpt262\full_market_daily.db"


def job_auction_snapshot(rec):
    """集合竞价快照（交易日 9:20）：**独立表 auction_snapshot_ops**（REVIEW_062 三.1：
    不与 AutoClaw 旧任务写同一张表，避免 09:20 双写冲突；跨表比对）。同字段同股票池
    同源，窗口守卫 09:15–09:30。"""
    hhmm = now_cn().strftime("%H%M")
    if not ("0915" <= hhmm <= "0930"):
        return {"steps": [_step("window", True, note=f"非竞价时段({hhmm})，本窗口跳过")],
                "metrics": {"skipped": hhmm}}
    import urllib.request
    fm = sqlite3.connect(f"file:{FM_DB}?mode=ro", uri=True)
    top100 = [r[0] for r in fm.execute(
        "SELECT code, SUM(close*volume) s FROM bars WHERE date>='20260901' "
        "GROUP BY code ORDER BY s DESC LIMIT 100")]
    fm.close()
    syms = ",".join(("sh" if c.startswith(("6", "9")) else "sz") + c for c in top100)
    req = urllib.request.Request(
        f"https://hq.sinajs.cn/list={syms}",
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
    txt = urllib.request.urlopen(req, timeout=15).read().decode("gbk", errors="replace")
    today = now_cn().strftime("%Y%m%d")
    ts = now_cn().strftime("%F %T")
    db = sqlite3.connect(EVENT_DB)
    db.execute("CREATE TABLE IF NOT EXISTS auction_snapshot_ops(date TEXT, code TEXT, name TEXT, "
               "open REAL, prev_close REAL, bid REAL, ask REAL, ts TEXT, "
               "PRIMARY KEY(date, code, ts))")
    n = 0
    for line in txt.strip().split("\n"):
        if '="' not in line:
            continue
        var = line.split("=")[0].split("_")[-1]
        code = var[2:]
        fields = line.split('="')[1].rstrip('";\r\n').split(",")
        if len(fields) > 7:
            try:
                db.execute("INSERT OR REPLACE INTO auction_snapshot_ops VALUES(?,?,?,?,?,?,?,?)",
                           (today, code, fields[0], float(fields[1] or 0),
                            float(fields[2] or 0), float(fields[6] or 0),
                            float(fields[7] or 0), ts))
                n += 1
            except Exception:
                pass
    db.commit()
    db.close()
    return {"steps": [_step("snapshot", n >= 50, rows=n, ts=ts)],
            "metrics": {"rows": n, "universe": len(top100)}}


# ===== 09:26 全市场竞价采集（ZCODE_BRIEF_AUCTION926_20261008，AUTH:405Z6-AUCTION926）=====
# 只写文件不写库；窗口 09:25:30–09:29:30（09:30 起是连续竞价，价格不再是撮合价）。
# 09:31 后重跑本 job 触发 spot_check 补核（撮合价 vs 开盘价）。
AUCTION_FULL_DIR = r"D:\stockdb\ops\status\auction_snapshot"
HOLDINGS_USER_CSV = r"D:\stockdb\review\inbox\HOLDINGS_USER_20261006.csv"
AUCTION_FULL_COLS = ["code", "name", "prev_close", "auction_px", "auction_vol", "auction_amt",
                     "bid1_px", "bid1_vol", "ask1_px", "ask1_vol",
                     "at_limit_up", "at_limit_down", "limit_up", "limit_down",
                     "limit_src", "suspended", "is_holding", "ts", "quote_date", "quote_time",
                     "legacy_suspended_proxy", "quote_status", "suspension_verification"]


def _parse_sina_hq(txt):
    """解析新浪 hq 批量响应 → {bare_code: {...}}。字段位次（新浪 A 股标准）：
    0名称 1今开 2昨收 3现价 4最高 5最低 6买一价 7卖一价 8成交量(股) 9成交额
    10买一量 20卖一量。"""
    out = {}
    for line in txt.strip().split("\n"):
        if '="' not in line:
            continue
        var = line.split("=")[0].split("_")[-1]
        f = line.split('="')[1].rstrip('";\r\n').split(",")
        if len(f) < 21:
            continue
        try:
            out[var[2:]] = dict(
                name=f[0], open=float(f[1] or 0), prev_close=float(f[2] or 0),
                price=float(f[3] or 0), high=float(f[4] or 0), low=float(f[5] or 0),
                bid1_px=float(f[6] or 0), ask1_px=float(f[7] or 0),
                vol=float(f[8] or 0), amt=float(f[9] or 0),
                bid1_vol=float(f[10] or 0), ask1_vol=float(f[20] or 0),
                quote_date=f[30] if len(f)>30 else None,
                quote_time=f[31] if len(f)>31 else None)
        except ValueError:
            continue
    return out


def _auction_symbol(c):
    return ("sh" if c.startswith("6") else "sz") + c


def _holdings_codes():
    import csv as _csv
    if not os.path.isfile(HOLDINGS_USER_CSV):
        return set()
    out = set()
    with open(HOLDINGS_USER_CSV, encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f):
            c = (r.get("code") or "").strip()
            if len(c) == 6 and c.isdigit():
                out.add(c)
    return out


def _auction_universe():
    """全 A（stock_basic_L）排除北交所（8/4/9 开头）∪ 用户持仓 CSV。"""
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        rows = [r[0] for r in con.execute("SELECT ts_code FROM stock_basic_L")]
    finally:
        con.close()
    codes = {ts[:6] for ts in rows if ts[:6][0] not in ("8", "4", "9")}
    holdings = _holdings_codes()
    return sorted(codes | holdings), holdings


def _stk_limit_day(today):
    """当日涨跌停对照：先 relay（昨日及以前），再官方 API 当日行（REVIEW_074 一.2：
    交易日约 08:40 发布，09:26 任务先拉官方、只入内存不写库）。"""
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        lim = {ts[:6]: (up, dn) for ts, up, dn in con.execute(
            "SELECT ts_code, up_limit, down_limit FROM stk_limit WHERE trade_date=?", (today,))}
    finally:
        con.close()
    if lim:
        return lim, "relay"
    try:
        import tushare as ts
        token = open(r"D:\stockdb\secrets\tushare_official.key.txt",
                     encoding="utf-8").read().strip()
        ts.set_token(token)
        df = ts.pro_api().stk_limit(trade_date=today)
        if df is not None and len(df):
            return {str(r.ts_code)[:6]: (float(r.up_limit), float(r.down_limit))
                    for r in df.itertuples()}, "api_today"
    except Exception as e:
        print(f"[stk_limit] 官方当日拉取失败，回退推算：{repr(e)[:100]}", flush=True)
    return {}, "unavailable"


# 推算兜底的涨跌幅比例表（REVIEW_074 一.2：不写死单一值，按日期取规则）。
# 主板：1996-12 起 ±10%，ST ±5%；创业板 2020-08-24 前 ±10%（ST 5%）后 ±20%；
# 科创板 2019-07-22 开板起 ±20%。推算仅兜底，limit_src 逐行标明。
_LIMIT_PCT_TABLE = [
    ("20200824", {"main": 0.10, "main_st": 0.05, "chinext": 0.20, "star": 0.20}),
    ("19961216", {"main": 0.10, "main_st": 0.05, "chinext": 0.10, "star": 0.20}),
]


def _limit_pct(code, date8):
    """按日期与板块取推算比例。科创板（2019-07 开板）恒 20%。"""
    from vinf.data.st import classify  # 延迟导入（名字用于 ST 判定）
    rules = _LIMIT_PCT_TABLE[-1][1]
    if date8 >= "20200824":
        rules = _LIMIT_PCT_TABLE[0][1]
    board = ("star" if code.startswith("68") else
             "chinext" if code.startswith("30") else "main")
    if board == "main":
        return rules["main_st"] if classify(_CURRENT_NAME.get(code, "")) >= 1 else rules["main"]
    return rules[board]


_CURRENT_NAME = {}          # 采集阶段回填 code→当日名称，供 _limit_pct 查 ST


def _limit_est(code, prev_close, date8):
    """官方与库内都无当日行时的最后兜底（limit_src 标明推算）。"""
    if prev_close <= 0:
        return 0.0, 0.0, "est:no_prev_close"
    pct = _limit_pct(code, date8)
    return (round(prev_close * (1 + pct), 2), round(prev_close * (1 - pct), 2),
            f"est:{pct:.0%}")


def _auction_fetch_quotes(codes):
    """分批拉新浪 hq（≤800/批，netthrottle 全局 1 请求/秒）。返回 (quotes, 失败步骤)。"""
    from vinf import netthrottle
    quotes, fails = {}, []
    syms = [_auction_symbol(c) for c in codes]
    for i in range(0, len(syms), 800):
        url = "https://hq.sinajs.cn/list=" + ",".join(syms[i:i + 800])
        try:
            raw = netthrottle.get(url, timeout=20, headers={
                "User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
            quotes.update(_parse_sina_hq(raw.decode("gbk", errors="replace")))
        except Exception as e:
            fails.append(_step(f"fetch_batch_{i // 800}", False, err=repr(e)[:100]))
    return quotes, fails


def _auction_write_csv(rows, path):
    """先写临时文件再改名（brief 一节：原子落盘）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    import csv as _csv
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(AUCTION_FULL_COLS)
        w.writerows(rows)
    os.replace(tmp, path)


def job_auction_full(rec):
    import random
    from vinf.timeutil import iso_cn
    now = now_cn()
    hhmmss = now.strftime("%H%M%S")
    today = now.strftime("%Y%m%d")
    rc_path = os.path.join(AUCTION_FULL_DIR, f"auction_full_{today}_recheck.json")
    in_window = "092530" <= hhmmss <= "092930"

    # ---- 补核阶段：非采集窗口且 09:31 后，核今日撮合价 vs 开盘价 ----
    if not in_window:
        pending = None
        if os.path.isfile(rc_path):
            try:
                pending = json.load(open(rc_path, encoding="utf-8"))
            except Exception:
                pending = None
        if pending and pending.get("status") == "pending" and hhmmss >= "093100":
            codes = [s["code"] for s in pending["samples"]]
            try:
                quotes, _ = _auction_fetch_quotes(codes)
            except Exception as e:
                return {"steps": [_step("spot_check", False, err=repr(e)[:100])],
                        "metrics": {"spot_check": "fetch_error"}}
            detail, ok = [], True
            for s in pending["samples"]:
                op = quotes.get(s["code"], {}).get("open", 0.0)
                m = op > 0 and abs(op - s["auction_px"]) < 0.005
                ok = ok and m
                detail.append({"code": s["code"], "auction_px": s["auction_px"],
                               "open": op, "match": m})
            pending.update(status="done" if ok else "failed", checked=iso_cn(), result=detail)
            json.dump(pending, open(rc_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            return {"steps": [_step("spot_check", ok, detail=detail)],
                    "metrics": {"spot_check_ok": ok, "n": len(detail)}}
        return {"steps": [_step("window", True,
                                note=f"非竞价采集时段({now:%H:%M:%S})，跳过")],
                "metrics": {"skipped": hhmmss}}

    # ---- 采集阶段 ----
    steps = []
    codes, holdings = _auction_universe()
    quotes, fails = _auction_fetch_quotes(codes)
    steps += fails
    lim, lim_src_all = _stk_limit_day(today)
    _CURRENT_NAME.clear()
    _CURRENT_NAME.update({c: q["name"] for c, q in quotes.items()})
    ts_iso = iso_cn()
    rows, n_susp = [], 0
    for c in codes:
        q = quotes.get(c)
        if q is None:
            continue
        legacy_susp_proxy = (q["open"] == 0 and q["price"] == 0 and q["high"] == 0
                and q["low"] == 0 and q["vol"] == 0 and q["amt"] == 0)
        # A zero auction price is evidence of no match when L1 is present;
        # do not replace it with another field and fabricate a match.
        px = q["price"]
        from vinf.bt.auction import classify as classify_auction
        source_day = str(q.get("quote_date") or "").replace("-", "")
        source_clock = str(q.get("quote_time") or "").replace(":", "")
        quote_state = classify_auction(dict(q, px=px,
            source_valid=source_day==today and "092500"<=source_clock<="092930"), None)
        susp = quote_state["suspended"]  # Zero quote is never evidence of official suspension.
        n_susp += int(susp)
        if c in lim and lim[c][0]:
            up, dn, src = lim[c][0], lim[c][1], f"stk_limit:{lim_src_all}"
        else:
            up, dn, src = _limit_est(c, q["prev_close"], today)
        at_up = int(px > 0 and up > 0 and round(px, 2) == round(up, 2))
        at_dn = int(px > 0 and dn > 0 and round(px, 2) == round(dn, 2))
        rows.append([c, q["name"], q["prev_close"], px, int(q["vol"]), q["amt"],
                     q["bid1_px"], int(q["bid1_vol"]), q["ask1_px"], int(q["ask1_vol"]),
                     at_up, at_dn, up, dn, src, int(susp), int(c in holdings), ts_iso,
                     q.get("quote_date"), q.get("quote_time"), int(legacy_susp_proxy), quote_state["status"],
                     "current_suspend_d_not_available_before_1650"])
    out_path = os.path.join(
        AUCTION_FULL_DIR, f"auction_full_{today}_{now.strftime('%H%M')}.csv")
    _auction_write_csv(rows, out_path)

    # ---- 自检（brief 一节：任何一项不达标 → exit 4）----
    steps.append(_step("row_count", len(rows) >= 4500, rows=len(rows), expect=">=4500"))
    n_active = sum(1 for r in rows if not r[15])
    n_zero = sum(1 for r in rows if not r[15] and r[3] == 0)
    zrate = n_zero / max(n_active, 1)
    steps.append(_step("zero_px_rate", n_active > 0 and zrate < 0.05,
                       rate=round(zrate, 4), n_active=n_active, n_zero=n_zero,
                       n_suspended=n_susp, expect="<5%（剔除停牌）"))

    # spot_check 抽样（有竞价成交的股票，确定性抽样便于复核）
    cand = [r[0] for r in rows if r[4] > 0]
    sample = random.Random("auction_full_" + today).sample(cand, min(5, len(cand)))
    samples = [{"code": c, "auction_px": next(r[3] for r in rows if r[0] == c)} for c in sample]
    with open(rc_path, "w", encoding="utf-8") as stream:
        json.dump({"date": today, "status": "pending", "samples": samples,
                   "csv": os.path.basename(out_path), "created": ts_iso},
                  stream, ensure_ascii=False, indent=1)
    steps.append(_step("spot_check_pending", True, codes=sample,
                       note="09:31 后重跑 auction_full 补核（撮合价 vs 开盘价）"))
    return {"steps": steps,
            "metrics": {"rows": len(rows), "universe": len(codes), "holdings": len(holdings),
                        "n_suspended": n_susp, "zero_px_rate": round(zrate, 4),
                        "limit_stk": sum(1 for r in rows if str(r[14]).startswith("stk_limit")),
                        "limit_src": lim_src_all,
                        "at_limit_up": sum(r[10] for r in rows),
                        "at_limit_down": sum(r[11] for r in rows),
                        "out": os.path.basename(out_path)}}


SECTOR_SOURCE = "东财行业板块"                 # 与申万一级区分（REVIEW_062 三.2）


def _sector_db():
    import sqlite3
    db = sqlite3.connect(EVENT_DB)
    db.execute("CREATE TABLE IF NOT EXISTS sector_daily(date TEXT, board_name TEXT, "
               "board_code TEXT, close REAL, pct_chg REAL, source TEXT, ts TEXT, "
               "PRIMARY KEY(date, board_code))")
    return db


def _sector_boards():
    """东财行业板块清单。先过全局域限速/退避守卫（拒连期抛 DomainBlocked →
    调用方跳过并记录，不换镜像不绕过）；失败记 3 小时退避 + ALERTS。"""
    import akshare as ak
    from vinf.netthrottle import guard, report_failure
    guard("push2.eastmoney.com")
    try:
        b = ak.stock_board_industry_name_em()
    except Exception as e:
        report_failure("push2.eastmoney.com", repr(e))
        raise
    return [(str(r["板块名称"]), str(r["板块代码"])) for _, r in b.iterrows()]


def _sector_fetch(db, name, code, start, end, log):
    """限速拉取单板块区间并入库（每板块 1 请求；调用方控制整体节奏 2s/请求）。
    返回本次写入行数。"""
    import akshare as ak
    import time as _t
    _t.sleep(2.0)                                     # REVIEW_062：每 2 秒 1 个请求
    try:
        h = ak.stock_board_industry_hist_em(symbol=name, start_date=start,
                                            end_date=end, period="日k", adjust="")
    except Exception:
        return 0
    n = 0
    ts = now_cn().strftime("%F %T")
    for _, row in h.iterrows():
        d = str(row["日期"]).replace("-", "")
        db.execute("INSERT OR REPLACE INTO sector_daily VALUES(?,?,?,?,?,?,?)",
                   (d, name, code, float(row["收盘"]), float(row["涨跌幅"]),
                    SECTOR_SOURCE, ts))
        n += 1
    if n:
        db.commit()
    log(f"[sector] {name}({code}) {start}~{end}: {n}行")
    return n


def job_sector_snapshot(rec):
    """行业板块日频·定时增量（交易日 15:20）：每板块近 10 天，限速 2s/请求。
    东财处于拒连退避期时跳过并记录（exit 4 + ALERTS），不卡死不绕过。
    全量回补不走本任务，由人工运行 python -m vinf.ops sector-backfill。"""
    from vinf.netthrottle import DomainBlocked
    from vinf.timeutil import iso_cn
    try:
        db = _sector_db()
        boards = _sector_boards()
    except (DomainBlocked, Exception) as e:    # REVIEW_074 三.1：退避/拒连→exit 2 + 一般告警
        reason = "em_blocked" if isinstance(e, DomainBlocked) else "em_refused"
        try:
            with open(os.path.join(OLD_OPS_STATUS, "ALERTS.md"), "a",
                      encoding="utf-8") as f:
                f.write("{}\tsector_snapshot\t一般(跳过)\t{}: {}\n".format(
                    iso_cn(), reason, str(e)[:100]))
        except Exception:
            pass
        print(f"[sector_snapshot] 东财不可用（{reason}），跳过（exit 2）：{e}", flush=True)
        raise SystemExit(2)
    steps = [_step("board_list", len(boards) >= 20, n_boards=len(boards))]
    today = now_cn().strftime("%Y%m%d")
    start = (now_cn() - timedelta(days=10)).strftime("%Y%m%d")
    total = 0
    for name, code in boards:
        total += _sector_fetch(db, name, code, start, today,
                               lambda m: print(m, flush=True))
    db.close()
    steps.append(_step("rows_written", total > 0, rows=total, mode="increment"))
    return {"steps": steps, "metrics": {"rows_this_run": total, "n_boards": len(boards),
                                        "mode": "increment", "source": SECTOR_SOURCE}}


def run_sector_backfill():
    """行业板块全量回补（人工运行，非交易时段；断点续跑：每板块从库内最大日期次日起）。
    限速每板块 2 秒；31 板块 × 全历史通常 31 个请求（每板块区间一次）。"""
    from vinf.netthrottle import DomainBlocked
    try:
        db = _sector_db()
        boards = _sector_boards()
    except DomainBlocked as e:
        print(f"[backfill] 东财退避期，本次不试（不绕过）：{e}", flush=True)
        return 0
    print(f"[backfill] {len(boards)} 板块，断点续跑", flush=True)
    total = 0
    for i, (name, code) in enumerate(boards):
        mx = db.execute("SELECT MAX(date) FROM sector_daily WHERE board_code=?",
                        (code,)).fetchone()[0]
        start = (datetime.strptime(mx, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")             if mx else "20190101"
        end = now_cn().strftime("%Y%m%d")
        if start > end:
            print(f"[backfill] ({i+1}/{len(boards)}) {name} 已至 {mx}，跳过", flush=True)
            continue
        n = _sector_fetch(db, name, code, start, end, lambda m: None)
        total += n
        print(f"[backfill] ({i+1}/{len(boards)}) {name}: {n}行 累计{total}", flush=True)
    db.close()
    print(f"[backfill] 完成，共写入 {total} 行", flush=True)
    return total



def job_notify_evening(rec):
    """22:45 晚报：SUMMARY + 当天告警 + 次日计划状态（C1 第一阶段）。"""
    from vinf.ops.notify import send_evening_report, _smtp_config
    cfg = _smtp_config()
    if cfg is None:
        return {"steps": [_step("smtp_config", False, note="secrets\\smtp.json 未配置")],
                "metrics": {"mode": "unconfigured"}}
    ok, err = send_evening_report()
    return {"steps": [_step("send", ok, error=err[:120] if err else "")],
            "metrics": {"sent": ok}}


# ===== G3 变更包新任务（SCHED_REVIEW 四.b/d/g：先只交 dry-run，注册待整包授权）=====


# 会与 SQLite TRUNCATE checkpoint 抢 IO 的长时研究/回补进程特征
_HEAVY_PROC_MARKS = ("backfill", "engine2_", "t1b_hext", "t1b_grid", "st1_engine2",
                     "st1_", "null_100", "a10_1619", "a1_substitutions",
                     "a1_filter_hits", "a2_engine2", "a2_ew", "backtest",
                     "rebaseline", "build_scores", "canary", "hext5",
                     "r2_bars5m")   # AUTH:DBMAINT-FIX(2026-10-19): R2回补此前不被识别致维护与回补并行


def _research_lock_alive():
    """REVIEW 23:15：研究脚本启动时写 ops/locks/research_running.lock（PID+脚本名），
    结束时删。维护和备份检查此锁（核对 PID 存活），不依赖名单。
    （2026-10-10 修复：旧版 docstring 里 '\r' 被编辑器转成真实回车把行拆断。）"""
    from .runner import OPS_ROOT
    lock = os.path.join(OPS_ROOT, "locks", "research_running.lock")
    if not os.path.exists(lock):
        return False
    try:
        parts = open(lock, encoding="utf-8").read().strip().split(None, 1)
        pid = int(parts[0])
        import psutil
        psutil.Process(pid)
        return True
    except (OSError, ValueError, IndexError, Exception):
        return False


def _heavy_procs_running(min_age_s=300):
    """列出在跑的重负载研究/回补进程（MASTER_PLAN 五）。只认存活 ≥min_age_s 的
    进程——REVIEW_079 夜间教训：瞬时监控 grep 也会匹配特征串，曾让维护白等 1 小时。"""
    found = []
    try:
        import psutil
        import time as _t
        now = _t.time()
        for p in psutil.process_iter(["cmdline", "pid", "create_time"]):
            cl = p.info.get("cmdline") or []
            s = " ".join(str(c) for c in cl)
            if any(m in s for m in _HEAVY_PROC_MARKS) and "vinf.ops" not in s:
                try:
                    if now - p.info["create_time"] < min_age_s:
                        continue
                except Exception:
                    pass
                found.append((p.info.get("pid"), s[:80]))
    except Exception:
        pass
    return found


def _backfill_running():
    return bool(_heavy_procs_running())


def job_db_maintenance(rec):
    """23:30：WAL checkpoint(TRUNCATE) + 磁盘报告 + 抽样 quick_check
    （SCHED_REVIEW 四.b：防 WAL 再涨到 10GB）。回补运行中跳过。
    周日多做 relay 全量 quick_check（平时只做 news 小库）。"""
    # REVIEW_084 二.2：研究进程在跑 → 直接跳过（exit 2），不等待
    procs = _heavy_procs_running()
    research_lock = _research_lock_alive()
    if procs or research_lock:
        print(f"[db_maintenance] 研究进程在跑（marks={procs[:2]}, lock={research_lock}），跳过", flush=True)
        raise SystemExit(2)
    steps = [_step("guard", True)]
    
    import psutil
    du_d = psutil.disk_usage("D:\\")
    du_c = psutil.disk_usage("C:\\")
    steps.append(_step("disk_report", True, d_free_gb=round(du_d.free / 1e9, 1),
                       c_free_gb=round(du_c.free / 1e9, 1),
                       ok_d=du_d.free / 1e9 >= 30))
    for db_path in (r"D:\stockdb\tushare_relay.db", r"D:\stockdb\news\news.db"):
        try:
            db = sqlite3.connect(db_path, timeout=300)
            wal = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            db.close()
            steps.append(_step(f"checkpoint_{os.path.basename(db_path)}", True,
                               busy_frames=wal[1] if wal else None))
        except Exception as e:
            steps.append(_step(f"checkpoint_{os.path.basename(db_path)}", False,
                               err=repr(e)[:100]))
    # 抽样 quick_check：news 小库每天；relay 只周日（全量 35 分钟太重）
    checks = [r"D:\stockdb\news\news.db"]
    if now_cn().weekday() == 6:
        checks.append(r"D:\stockdb\tushare_relay.db")
    for db_path in checks:
        try:
            db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            r = db.execute("PRAGMA quick_check").fetchone()[0]
            db.close()
            steps.append(_step(f"quick_check_{os.path.basename(db_path)}", r == "ok",
                               result=str(r)[:40]))
        except Exception as e:
            steps.append(_step(f"quick_check_{os.path.basename(db_path)}", False,
                               err=repr(e)[:100]))
    return {"steps": steps,
            "metrics": {"d_free_gb": round(du_d.free / 1e9, 1),
                        "c_free_gb": round(du_c.free / 1e9, 1)}}


def job_data_qc(rec):
    """21:20（交易日）：B3 日检 → 判定“数据就绪/数据不全（今日不出计划）”。
    先只出报告（SCHED_REVIEW 四.d）。"""
    from vinf.bt.quality import daily_check
    from vinf.data.core import connect_ro
    td = now_cn().strftime("%Y%m%d")
    con = connect_ro()
    try:
        checks = daily_check(con, td)
    except Exception as e:
        con.close()
        return {"steps": [_step("daily_check", False, err=repr(e)[:120])],
                "metrics": {"ready": False}}
    con.close()
    checks = checks.get("checks", checks) if isinstance(checks, dict) else checks
    steps = [_step(c["name"], c["ok"], **{k: v for k, v in c.items()
                                          if k not in ("name", "ok")})
             for c in checks]
    ready = all(c["ok"] for c in checks)
    out = os.path.join(PROJECT_OUT, f"DATA_QC_{td}.md")
    os.makedirs(PROJECT_OUT, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# DATA_QC {td}（{'就绪' if ready else '数据不全，今日不出计划'}）\n\n")
        for c in checks:
            f.write(f"- {'✓' if c['ok'] else '✗'} {c['name']} "
                    f"{json.dumps({k: v for k, v in c.items() if k not in ('name', 'ok')}, ensure_ascii=False)}\n")
    steps.append(_step("report_written", True, path=os.path.basename(out)))
    return {"steps": steps, "metrics": {"ready": ready, "trade_date": td}}


BACKUP_ROOT = r"C:\claude stock\vinf_backup"


def job_factor_store_update(rec, target_date=None):
    """20:45（交易日）：当日日频表已到当天即重算本月分区（score_v2 日更，B1/B2）。
    守卫（REVIEW_079 二.4 + Q7.1）：完整性门禁（四表一致 + 行数 ≥97% +
    index_daily 当日有行）——通过才重算。
    R3（REVIEW_099 三）：目标日期参数 target_date，None=当天；也可用
    --date=YYYYMMDD（argv）或环境变量 VINF_FSU_DATE 指定，用于补算指定交易日。"""
    import time as _t
    from vinf.factors.store import build_month
    from vinf.data.integrity import integrity_check_standalone
    from vinf.data.core import connect_ro   # P0 修复 2026-10-12：原缺失导致 NameError
    target = target_date
    if target is None:
        target = os.environ.get("VINF_FSU_DATE") or None
    if target is None:
        for a in sys.argv[1:]:
            if a.startswith("--date="):
                target = a.split("=", 1)[1]
    if target is not None:
        target = str(target)
        if not (len(target) == 8 and target.isdigit()):
            raise SystemExit(f"factor_store_update: 非法目标日期 {target!r}（YYYYMMDD）")
    today = target or now_cn().strftime("%Y%m%d")
    ym = today[:4] + "-" + today[4:6]
    steps = []

    # Q7.1 完整性门禁（替代旧的 max(trade_date) 检查，更严格）
    ok_gate, gate_detail = integrity_check_standalone(today)
    steps.append(_step("integrity_gate", ok_gate,
                       fail=gate_detail.get("fail", ""), **{
                           k: v for k, v in gate_detail.items()
                           if k not in ("fail", "pass")}))
    if not ok_gate:
        print(f"[factor_store_update] 完整性门禁未过: {gate_detail.get('fail', '')}"
              f"，跳过（exit 2）", flush=True)
        raise SystemExit(2)
    con = connect_ro()
    try:
        t0 = _t.time()
        n = build_month(con, ym)
        dur = round(_t.time() - t0, 1)
    finally:
        con.close()
    # Q7.2 成功条件（REVIEW_099 三改正）：**当天** score_v2 有限值 ≥ 4000 行
    # （不是整月行数——整月永远满足）
    from vinf.factors.store import load_store2 as _ls2
    st_today = _ls2(start=today, end=today)
    n_today_finite = int(st_today["score_v2"].notna().sum()) if len(st_today) else 0
    ok_rows = n_today_finite >= 4000
    steps.append(_step("month_rebuilt", ok_rows, month=ym, rows=n,
                       today_score_finite=n_today_finite, seconds=dur))
    return {"steps": steps,
            "metrics": {"month": ym, "rows": n, "build_seconds": dur,
                        "gate": gate_detail}}


def job_backup_daily(rec):
    """23:45 不可再生数据日备（SCHED_REVIEW 四.g，用户指定 C:\\claude stock）。
    活库用 VACUUM INTO（不用文件复制）；文件区直接拷；manifest 带 sha256；
    产物库跑 integrity_check；保留 7 天日备 + 4 份周备（只删自产文件）。
    relay_lastpull.db 只在内容变化时拷一次（首次 2.4G，先查 C: 剩余空间）。"""
    import hashlib
    import shutil
    steps = []
    # REVIEW_084 二.2：备份不依赖维护完成（去掉锁等待）
    steps.append(_step("maintenance_lock", True, note="不依赖"))
    day = now_cn()
    daily_dir = os.path.join(BACKUP_ROOT, "daily", day.strftime("%Y%m%d"))
    weekly = day.weekday() == 6
    wk_dir = os.path.join(BACKUP_ROOT, "weekly", day.strftime("%G-W%V"))
    os.makedirs(daily_dir, exist_ok=True)

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    manifest = []

    # 1) 活库：VACUUM INTO
    live = {"news.db": r"D:\stockdb\news\news.db",
            "event_data.db": r"D:\stockdb\event_data.db"}
    for name, src in live.items():
        dst = os.path.join(daily_dir, name)
        try:
            db = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
            db.execute("VACUUM INTO ?", (dst,))
            db.close()
            vdb = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
            ic = vdb.execute("PRAGMA integrity_check").fetchone()[0]
            vdb.close()
            steps.append(_step(f"vacuum_{name}", ic == "ok", integrity=str(ic)[:40]))
            manifest.append((name, os.path.getsize(dst), sha256(dst)))
        except Exception as e:
            steps.append(_step(f"vacuum_{name}", False, err=repr(e)[:100]))

    # 2) 文件区：冻结账本 + accounts + ops/status + review（含 inbox/outbox）
    file_areas = {"frozen": r"D:\stockdb\vinf_factors\out\frozen",
                  "accounts": r"D:\stockdb\vinf_factors\accounts",
                  "ops_status": r"D:\stockdb\ops\status",
                  "review": r"D:\stockdb\review"}
    for name, src in file_areas.items():
        if not os.path.isdir(src):
            continue
        dst = os.path.join(daily_dir, name)
        try:
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst,
                            ignore=shutil.ignore_patterns("__pycache__", "*.tmp"))
            n = sum(len(fs) for _, _, fs in os.walk(dst))
            steps.append(_step(f"copy_{name}", True, files=n))
            manifest.append((name, sum(
                os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(dst) for f in fs), None))
        except Exception as e:
            steps.append(_step(f"copy_{name}", False, err=repr(e)[:100]))

    # 3) relay_lastpull.db：内容变化才拷（sha 对比上次 manifest），先查 C: 空间
    rl = r"D:\stockdb\relay_lastpull.db"
    if os.path.isfile(rl):
        prev = os.path.join(BACKUP_ROOT, "relay_lastpull.sha256")
        cur = sha256(rl)
        old = open(prev, encoding="utf-8").read().strip() if os.path.isfile(prev) else ""
        need = cur != old
        sz = os.path.getsize(rl) / 1e9
        c_free = shutil.disk_usage("C:\\").free / 1e9
        if need and c_free < sz + 2:
            steps.append(_step("relay_lastpull", False,
                               note=f"C: 剩 {c_free:.0f}G < 需 {sz:.0f}G+2G，未拷"))
        elif need:
            dst = os.path.join(BACKUP_ROOT, "relay_lastpull.db")
            shutil.copy2(rl, dst)
            open(prev, "w", encoding="utf-8").write(cur)
            steps.append(_step("relay_lastpull", True, size_gb=round(sz, 2)))
            manifest.append(("relay_lastpull.db", os.path.getsize(rl), cur))
        else:
            steps.append(_step("relay_lastpull", True, note="未变化，跳过"))

    with open(os.path.join(daily_dir, "manifest.csv"), "w", encoding="utf-8") as f:
        f.write("name,size,sha256\n")
        for n, s, h in manifest:
            f.write(f"{n},{s},{h or ''}\n")
    if weekly:
        if os.path.isdir(wk_dir):
            shutil.rmtree(wk_dir)
        shutil.copytree(daily_dir, wk_dir)
        steps.append(_step("weekly_copy", True, path=wk_dir))

    # 4) 轮换：日备留 7、周备留 4（只删 BACKUP_ROOT 里自产目录）
    def rotate(sub, keep):
        p = os.path.join(BACKUP_ROOT, sub)
        if not os.path.isdir(p):
            return 0
        ds = sorted(os.listdir(p))
        for d in ds[:-keep] if len(ds) > keep else []:
            shutil.rmtree(os.path.join(p, d))
        return max(len(ds) - keep, 0)
    rotate("daily", 7)
    rotate("weekly", 4)
    steps.append(_step("rotation", True))
    return {"steps": steps, "metrics": {"files": len(manifest), "weekly": weekly}}





def job_notify_morning(rec):
    """08:00 早报（C1 第二步）：隔夜任务+计划+公告+质检。"""
    from vinf.ops.notify import send_morning_report, _smtp_config
    cfg = _smtp_config()
    if cfg is None:
        return {"steps": [_step("smtp_config", False, note="未配置")],
                "metrics": {"mode": "unconfigured"}}
    ok, err = send_morning_report()
    return {"steps": [_step("send", ok, error=err[:120] if err else "")],
            "metrics": {"sent": ok}}


# ---------- c2/c4：拉取/因子管线收进运行器（SAT_CHANGESET v3 §1，G3 已授权）----------
# 字面量固定字典（REVIEW_088 三裁定写法）：任务名 → 写死的日志路径与脚本命令，
# 名字不在字典里直接报错。c4：子进程用 sys.executable（任务注册即 .venv）。
# needs_trade_day=False（v3 ⑥）：拉取必须七天运行——旧任务是每周工作日类型
# （DaysOfWeek=62），WEEKEND_ONLY 的按月刷新表在旧调度下永远不会执行。

_PIPELINE_LOGS = {
    "pull_1650": r"D:\stockdb\vinf_factors\logs\pull_1650_pipeline.log",
    "pull_2040": r"D:\stockdb\vinf_factors\logs\pull_2040_pipeline.log",
    "factor_1705": r"D:\stockdb\vinf_factors\logs\factor_1705_pipeline.log",
    "factor_2100": r"D:\stockdb\vinf_factors\logs\factor_2100_pipeline.log",
}
_PIPELINE_SCRIPTS = {
    "pull_1650": (r"D:\stockdb\gpt398\gpt398_master_pull_v6r11d.py",
                  ["--source", "official", "--max-minutes", "12"]),
    "pull_2040": (r"D:\stockdb\gpt398\gpt398_master_pull_v6r11d.py",
                  ["--source", "official", "--max-minutes", "12"]),
    "factor_1705": (r"D:\stockdb\ops\gpt286b_runner_p1.py", []),
    "factor_2100": (r"D:\stockdb\ops\gpt286b_runner_p1.py", []),
}
# R3：子进程硬超时（秒）= JobSpec.timeout_s − 60s 余量；到点 taskkill /T /F
_PIPELINE_TIMEOUTS = {
    "pull_1650": 840,        # spec 900
    "pull_2040": 840,        # spec 900
    "factor_1705": 1940,     # spec 2000
    "factor_2100": 1940,     # spec 2000
}
# 预算 12 分钟 + 任务超时 900s（余量 300s，与旧组合 15min/1200s 结构等价——
# 对抗审查 P2-1：8min/600s 余量仅 120s，pass 间歇 60s + 单元超时 90s 可穿）。
# pull 引擎网络为主内存小：mem 门 0.3GB（防 1.0GB 门在周末重载时静默饿死
# stockm 刷新——对抗审查 P2-2）。


def _pull_exit4_gate():
    """pull 引擎 exit 4（预算截断）的成败判定（审查方 07:00）：
    - 交易日：日频四表（daily/adj_factor/daily_basic/stk_limit）max(trade_date)
      == 最近交易日 → 成功；否则失败。
    - 非交易日：只看按月刷新进度，不作为失败。
    返回 (ok, note)。"""
    import sqlite3
    today = now_cn().strftime("%Y%m%d")
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    try:
        latest_td = con.execute(
            "SELECT MAX(cal_date) FROM trade_cal WHERE is_open=1 AND cal_date<=?",
            (today,)).fetchone()[0]
        is_trade_day = bool(con.execute(
            "SELECT COUNT(*) FROM trade_cal WHERE cal_date=? AND is_open=1",
            (today,)).fetchone()[0])
        bad = {}
        for t in ("daily", "adj_factor", "daily_basic", "stk_limit"):
            mx = con.execute(f"SELECT MAX(trade_date) FROM {t}").fetchone()[0]
            if mx != latest_td:
                bad[t] = mx
    finally:
        con.close()
    if not bad:
        return True, f"budget_truncated_daily_fresh@{latest_td}"
    if not is_trade_day:
        return True, ("budget_truncated_nontradeday(monthly-progress-only), "
                      f"stale={bad}")
    return False, f"budget_truncated_daily_STALE@{latest_td}, bad={bad}"


def _pipeline_job(rec, name):
    """拉取/因子管线包装：stdout/stderr 追加写固定日志（带运行头），退出码透传。
    exit 4 语义（审查方 07:00 收紧）：pull 仅当日频四表新鲜（交易日）或本就
    非交易日时算成功；factor 的 4 一律失败（可能是真错误）。
    R3（REVIEW_099 三）：子进程硬超时到点用 taskkill /T /F **杀整个进程树**
    ——旧版 subprocess.run 无超时，runner 看门狗只杀 jobs.py 本体，
    引擎子进程会变孤儿继续拉。超时=JobSpec.timeout_s−60s 余量。"""
    logp = _PIPELINE_LOGS.get(name)
    if logp is None:
        raise ValueError(f"未知管线任务名: {name!r}（不在 _PIPELINE_LOGS 字典）")
    script, args = _PIPELINE_SCRIPTS[name]
    tmo = _PIPELINE_TIMEOUTS.get(name)
    t0 = time.time()
    timed_out = False
    with open(logp, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {name} run {time.strftime('%F %T')} =====\n")
        lf.flush()
        p = subprocess.Popen([sys.executable, "-X", "utf8", script, *args],
                             cwd=r"D:\stockdb", stdout=lf, stderr=subprocess.STDOUT)
        try:
            p.wait(timeout=tmo)
        except subprocess.TimeoutExpired:
            timed_out = True
            lf.write(f"\n[{name}] 子进程超时 {tmo}s → taskkill /T /F {p.pid}\n")
            lf.flush()
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)],
                           capture_output=True, timeout=60)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    elapsed = round(time.time() - t0)
    if timed_out:
        return {"steps": [_step("exit", False, code=p.returncode, elapsed=elapsed,
                                log=logp,
                                note=f"timeout({tmo}s) taskkill整树 pid={p.pid}")],
                "metrics": {"exit_code": p.returncode, "elapsed_s": elapsed,
                            "timeout_s": tmo, "killed_tree": True,
                            "gate": "timeout_kill"}}
    ok = p.returncode == 0
    note = ""
    if p.returncode == 4 and name.startswith("pull"):
        ok, note = _pull_exit4_gate()
    return {"steps": [_step("exit", ok, code=p.returncode,
                            elapsed=elapsed, log=logp, note=note)],
            "metrics": {"exit_code": p.returncode, "elapsed_s": elapsed,
                        "gate": note or ("ok" if ok else "fail")}}


def job_pull_1650(rec):
    """c2：日频优先拉取主跑（引擎 r11d：day/nday 前置、WEEKEND_ONLY、
    sw_daily/namechange_nday 新行）。七天运行。"""
    return _pipeline_job(rec, "pull_1650")


def job_pull_2040(rec):
    """c2：晚间补跑（进度式：已拉空单元不重拉）。七天运行。"""
    return _pipeline_job(rec, "pull_2040")


def job_factor_1705(rec):
    """c2：因子日终 runner（REVIEW 21:10 二：relay 整表补齐，无新浪逐只拉）。
    非交易日的退出点是幂等守卫（全量加载约 83s 后 factor 已是最新 → exit 0），
    不是 trade_cal 守卫（周末 TODAY=库内最新交易日=周五，开市日不触发）。"""
    return _pipeline_job(rec, "factor_1705")


def job_factor_2100(rec):
    """c2：因子晚间补跑（runner 自带新鲜度闸门，幂等）。"""
    return _pipeline_job(rec, "factor_2100")


# ---------- B1/B2：plan / fill_am / fill_pm / close_report（AUTH:B1B2-REG / CLOSE-REG）----------

def _prev_trade_date(day):
    """上一交易日（trade_cal 里 is_open=1 且 cal_date<day 的最大值）。
    REVIEW_092 2.2：fill 必须按决策日（=上一交易日）取计划，不是执行日。
    日历不可用时返回 None——调用方按失败处理，不静默。"""
    try:
        con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
        row = con.execute(
            "SELECT MAX(cal_date) FROM trade_cal "
            "WHERE CAST(is_open AS INTEGER)=1 AND cal_date<?", (str(day),)).fetchone()
        con.close()
        return row[0] if row and row[0] else None
    except Exception:
        return None


# 竞价门禁最长等待（秒）——测试里 monkeypatch 成 0，避免真等 3 分钟
_AUCTION_GATE_WAIT_S = 180


@read_job_budget(510)
def job_plan(rec):
    """B1：21:35 生成次日计划（决策基于当日截面，写入冻结账本）。
    REVIEW_095 二：**开头先做双账户收盘记账**（此时 16:50 的日线必到；
    fill_pm 16:55 若数据未到只写 ALERTS，由本任务补记；幂等——当天已记
    则跳过），然后再生成计划。
    REVIEW_092 2.3：成功条件 = 计划确实产出且目标数 ≥K。失败 ALERTS+发信。
    REVIEW_093 三.2：metrics 带各阶段用时。"""
    from vinf.bt import planfill as PF
    os.environ.setdefault("VINF_NOTIFY", "prod")   # REVIEW_089 五.1：发信要带
    t0 = time.time()
    today = now_cn().strftime("%Y%m%d")
    # ---- 收盘记账前置（REVIEW_095 二）----
    marks_ok, marks_detail = True, []
    try:
        for acc, cap in (("main_300k", 300_000), ("main_500k", 500_000)):
            try:
                mrec, _ = PF.execute_day_for_account(
                    acc, cap, decision_date=_prev_trade_date(today),
                    exec_date=today, quotes=None, nav_only=True)
                done = bool(mrec) and not mrec.get("skipped")
                marks_detail.append(f"{acc}:{'记' if done else '幂等跳过'}")
            except Exception as e:
                marks_ok = False
                marks_detail.append(f"{acc}:失败 {e!r}"[:80])
                from .notify import send_alert
                send_alert("plan", f"{acc} 收盘记账失败: {e!r}"[:200],
                           sender="user_action")
    except Exception as e:
        marks_ok = False
        marks_detail.append(f"记账前置异常: {e!r}"[:80])
    try:
        plan, ledger = PF.plan_next_day("main_300k", 300_000, board_permission="main")
        n_tg = len(plan["targets"]) if plan else 0
        ok = plan is not None and n_tg >= 10
        # REVIEW_092 §2 第 3 条：main_500k 同相位同目标（资金在执行层区分），
        # 计划按字节同步（hash 比对幂等）
        ok_500k = False
        if ok:
            try:
                PF._mirror_plan_to_dryrun("main_300k", plan["decision_date"],
                                          PF.LEDGER_DIR, PF.LEDGER_DIR,
                                          dst_account="main_500k")
                ok_500k = True
            except Exception as e:
                from .notify import send_alert
                send_alert("plan", f"main_500k 计划同步失败: {e!r}"[:200],
                           sender="user_action")
        if not ok:
            from .notify import send_alert
            send_alert("plan", f"计划未产出足够目标（n_targets={n_tg}），"
                               "晚间计划邮件将不含新计划", sender="user_action")
        return {"steps": [_step("close_mark", marks_ok, detail=";".join(marks_detail),
                                elapsed=0),
                          _step("plan", ok and ok_500k, n_targets=n_tg,
                                n_500k_ok=ok_500k,
                                elapsed=round(time.time() - t0))],
                "metrics": {"elapsed_s": round(time.time() - t0),
                            "n_targets": n_tg,
                            "main_500k_synced": ok_500k,
                            "close_marked": marks_ok,
                            "timing": (plan or {}).get("timing", {})}}
    except Exception as e:
        from .notify import send_alert
        send_alert("plan", f"plan 异常: {e!r}"[:200], sender="user_action")
        return {"steps": [_step("plan", False, error=repr(e)[:120])],
                "metrics": {"error": str(e)[:120]}}


def job_fill_am(rec):
    """B1：09:27 用竞价数据模拟成交（fill_am）。
    REVIEW_092 2.1：CSV 路径 = AUCTION_FULL_DIR 下当日最新
    auction_full_{today}_*.csv（旧版路径里 "\\a" 被编辑器转成 0x07 控制字符，
    且文件名写死 _0926——auction_full 按实际启动分钟命名）。
    REVIEW_092 2.2：决策日 = 上一交易日（trade_cal），不是今天。"""
    from vinf.bt.planfill import fill_from_auction
    os.environ.setdefault("VINF_NOTIFY", "prod")   # REVIEW_089 五.1
    t0 = time.time()
    run_timestamp = rec.get("started_at") or now_cn().isoformat()
    today = now_cn().strftime("%Y%m%d")
    decision_date = _prev_trade_date(today)
    if decision_date is None:
        from .notify import send_alert
        send_alert("fill_am", "trade_cal 不可用，无法确定决策日", sender="user_action")
        return {"steps": [_step("fill", False, error="trade_cal_unavailable")],
                "metrics": {"error": "no_trade_cal"}}
    # 2.1：当日最新的竞价 CSV（{HHMM} 命名，排序取最大；_recheck.json 不会匹配）
    pattern = os.path.join(AUCTION_FULL_DIR, f"auction_full_{today}_*.csv")
    csvs = sorted(_glob.glob(pattern))
    deadline = now_cn() + timedelta(seconds=_AUCTION_GATE_WAIT_S)
    while not csvs and now_cn() < deadline:
        time.sleep(30)
        csvs = sorted(_glob.glob(pattern))
    if not csvs:
        from .notify import send_alert
        send_alert("fill_am", f"竞价数据未就绪（{pattern} 无匹配），今天模拟成交延后",
                   sender="user_action")
        return {"steps": [_step("auction_gate", False, pattern=pattern)],
                "metrics": {"gate": "auction_data_not_ready"}}
    csv = csvs[-1]
    try:
        # REVIEW_093 三.1（REVIEW_092 §2.4）：执行层等价测试通过前，
        # 成交只写 _dryrun 账本——正式账本一个字节不动。
        # 等价测试通过（EXECUTION_LAYER_READY=True，2026-10-11 见
        # review/evidence/094/executor_equiv_2025h2.txt）后走生产执行层
        # （复用 Engine2，先卖后买/费用/整手，双账户）。
        from vinf.bt import planfill as PF
        if PF.EXECUTION_LAYER_READY:
            # Retain L1/book/date evidence; never map zero price to suspension.
            from vinf.bt import auction as AQ, auction_io as QIO
            from vinf.data.core import connect_ro
            from vinf.ops.prod_reliability import bounded_connection, append_production_alert
            accounts = (("main_300k", 300_000), ("main_500k", 500_000))
            relevant = set()
            for acc, _ in accounts:
                ledger = PF.FrozenLedger(acc, root=PF.LEDGER_DIR)
                plan = ledger.get_plan(decision_date)
                if plan: relevant.update(str(c) for c in plan.get("targets", []))
                if os.path.isfile(ledger.fill_file):
                    latest = None
                    for line in PF._text_lines(ledger.fill_file):
                        if line.strip(): latest = json.loads(line)
                    if latest:
                        relevant.update(str(p["code"]) for p in (latest.get("state") or {}).get("positions", []))
            with bounded_connection(connect_ro()) as con:
                official = AQ.suspension_context(con, decision_date, today, now_cn())
            prepared = QIO.prepare(csv, today, official=official, required_codes=relevant,
                                   fetch=_auction_fetch_quotes, clock=now_cn, sleep=time.sleep)
            quotes = prepared["quotes"]
            pool = AQ.pool_summary(quotes, prepared["states"])
            missing_by_reason = {}
            for code,state in sorted(prepared["states"].items()):
                if state["status"] == "missing_quote":
                    missing_by_reason.setdefault(state["reason"],[]).append(code)
            audit = QIO.archive_attempt(AUCTION_FULL_DIR, today, dict(
                original_csv=prepared["original_csv"], retries=prepared["retries"],
                suspension_crosscheck=prepared["suspension_crosscheck"], pool=pool,
                missing_by_reason=missing_by_reason,
                required_statuses={c:prepared["states"][c] for c in sorted(relevant)}))
            quote_context = dict(original_csv=prepared["original_csv"], audit=audit, pool=pool,
                                 missing_by_reason=missing_by_reason,
                                 relevant_statuses={c:prepared["states"][c] for c in sorted(relevant)})
            if pool["status"] == "ALERT" or missing_by_reason:
                from .notify import send_alert
                reason = "D3/quote ALERT: " + json.dumps(dict(pool=pool,missing_by_reason=missing_by_reason,quote_audit=audit), ensure_ascii=False)
                send_alert("fill_am", reason, sender="user_action")
            n_ok, errs, n_skip = 0, [], 0
            for acc, cap in accounts:
                try:
                    rec, ph = PF.execute_day_for_account(
                        acc, cap, decision_date=decision_date,
                        exec_date=today, quotes=quotes,
                        close_px_available=False, quote_context=quote_context)   # AM never knows the close.
                    if rec is None:
                        n_skip += 1                 # 非换仓执行日
                    else:
                        n_ok += 1
                except Exception as e:
                    errs.append(f"{acc}: {e!r}"[:120])
            ok = (n_ok + n_skip) == 2 and not errs
            if pool["status"] == "ALERT" or missing_by_reason or errs:
                reason = json.dumps(dict(D3=pool["reasons"], counts=pool["counts"], errors=errs,
                                         missing_by_reason=missing_by_reason,quote_audit=audit), ensure_ascii=False)
                append_production_alert(os.environ.get("VINF_OPS_ROOT",r"D:\stockdb\ops"),
                                        "fill_am", run_timestamp,
                                        4 if errs else "D3", reason)
            if not ok:
                from .notify import send_alert
                send_alert("fill_am",
                           f"执行层未完成（decision={decision_date}）: {errs}",
                           sender="user_action")
            return {"steps": [_step("fill", ok, csv=csv, decision_date=decision_date,
                                    n_accounts=n_ok, n_no_rebalance=n_skip,
                                  quote_audit=audit, D3_pool=pool,
                                    errors=errs,
                                    elapsed=round(time.time() - t0))],
                    "metrics": {"elapsed_s": round(time.time() - t0),
                                "decision_date": decision_date,
                                "n_accounts_ok": n_ok,
                                "n_no_rebalance": n_skip}}
        PF._mirror_plan_to_dryrun("main_300k", decision_date)
        result = fill_from_auction("main_300k", decision_date, csv,
                                   root=PF.DRYRUN_LEDGER_DIR)
        ledger_used = PF.DRYRUN_LEDGER_DIR
        fills, stats = result if result else (None, {"error": "no_result"})
        # 2.3：成功 = 确实写入了一行 fills（旧版 bool(元组) 恒真）
        ok = fills is not None and "error" not in stats
        if not ok:
            from .notify import send_alert
            send_alert("fill_am",
                       f"fill 未写入（decision={decision_date}）: {stats}",
                       sender="user_action")
        return {"steps": [_step("fill", ok, csv=csv, decision_date=decision_date,
                                ledger=ledger_used,
                                elapsed=round(time.time() - t0))],
                "metrics": {"elapsed_s": round(time.time() - t0),
                            "decision_date": decision_date,
                            "n_bought": stats.get("n_bought"),
                            "ledger": ledger_used,
                            "csv": csv}}
    except Exception as e:
        from .notify import send_alert
        send_alert("fill_am", f"fill 异常: {e!r}"[:200], sender="user_action")
        return {"steps": [_step("fill", False, error=repr(e)[:120])],
                "metrics": {"error": str(e)[:120]}}


@read_job_budget(240)
def job_fill_pm(rec):
    """B1：16:55 收盘记账（fill_pm）。
    执行层（EXECUTION_LAYER_READY=True）后：每日按收盘价记净值（停牌按
    Engine2 口径）双账户入账本。等价测试通过前：只写 ALERTS（REVIEW_093
    三.4），不发邮件、不假装执行。"""
    t0 = time.time()
    today = now_cn().strftime("%Y%m%d")
    decision_date = _prev_trade_date(today)
    from vinf.bt import planfill as PF
    if not PF.EXECUTION_LAYER_READY:
        from .notify import send_alert
        send_alert("fill_pm", "收盘记账待生产执行层上线（REVIEW_092 §2.2），"
                              f"今日未记账（decision={decision_date}）")
        return {"steps": [_step("fill_pm", False,
                                note="close_marking_pending_execution_layer",
                                decision_date=decision_date,
                                elapsed=round(time.time() - t0))],
                "metrics": {"pending": "execution_layer"}}
    # REVIEW_095 二：16:55 先查 daily 是否已含今天——pull_1650 预算 12 分钟，
    # 常常还没拉齐。没有 → 只写 ALERTS（已知状态，非故障），21:35 的
    # job_plan 开头会补记（幂等）。有 → 照常记账。
    def read_daily_max():
        with bounded_connection(sqlite3.connect(
                r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)) as con:
            return con.execute("SELECT MAX(trade_date) FROM daily").fetchone()[0]
    mx = read_retry(read_daily_max, label="fill_pm.daily_max")
    if mx != today:
        from .notify import send_alert
        send_alert("fill_pm", f"daily 尚无 {today}（MAX={mx}），收盘记账"
                              "顺延至 21:35 job_plan 补记")
        return {"steps": [_step("fill_pm", True,
                                note="deferred_to_2135", daily_max=str(mx),
                                elapsed=round(time.time() - t0))],
                "metrics": {"deferred": True, "daily_max": str(mx)}}
    # 执行层：每日收盘净值快照（nav_only；换仓已在 09:27 完成）
    n_ok, errs = 0, []
    for acc, cap in (("main_300k", 300_000), ("main_500k", 500_000)):
        try:
            rec2, _ = PF.execute_day_for_account(
                acc, cap, decision_date=decision_date, exec_date=today,
                quotes=None, nav_only=True)
            n_ok += 1
        except Exception as e:
            errs.append(f"{acc}: {e!r}"[:120])
    ok = n_ok == 2
    if not ok:
        from .notify import send_alert
        send_alert("fill_pm", f"收盘记账未完成: {errs}", sender="user_action")
    return {"steps": [_step("fill_pm", ok, n_accounts=n_ok, errors=errs,
                            elapsed=round(time.time() - t0))],
            "metrics": {"n_accounts_ok": n_ok}}


def job_close_report(rec):
    """收盘日报 17:15（AUTH:CLOSE-REG）。"""
    from .close_report import send_close_report
    os.environ.setdefault("VINF_NOTIFY", "prod")
    t0 = time.time()
    try:
        ok = send_close_report()
        return {"steps": [_step("send", bool(ok), elapsed=round(time.time() - t0))],
                "metrics": {"sent": bool(ok)}}
    except Exception as e:
        return {"steps": [_step("send", False, error=repr(e)[:120])],
                "metrics": {"error": str(e)[:120]}}


JOBS = {
    "pull_1650": JobSpec(
        name="pull_1650", fn=job_pull_1650, timeout_s=900, mem_min_gb=0.3,
        needs_trade_day=False,                       # v3 ⑥：七天运行（周末刷 stockm）
        schedule=dict(sc="DAILY", start="16:50", etl="PT20M",
                      note="c2 拉取收进运行器（G3 已授权）；七天运行；"
                           "exit4=预算截断记成功")),
    "pull_2040": JobSpec(
        name="pull_2040", fn=job_pull_2040, timeout_s=900, mem_min_gb=0.3,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="20:40", etl="PT20M",
                      note="c2 晚间补跑（G3 已授权）；七天运行")),
    "factor_1705": JobSpec(
        name="factor_1705", fn=job_factor_1705, timeout_s=2000, mem_min_gb=1.0,
        needs_trade_day=False,                       # 幂等守卫退出（约83s全量加载后）
        schedule=dict(sc="DAILY", start="17:05", etl="PT40M",
                      note="旧版对照（gpt286b→factor_daily；权威分数已改为 "
                           "factor_store_update 的 score_v2）")),
    "factor_2100": JobSpec(
        name="factor_2100", fn=job_factor_2100, timeout_s=2000, mem_min_gb=1.0,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="21:00", etl="PT40M",
                      note="旧版对照（晚间补跑；权威分数=factor_store_update "
                           "score_v2）")),
    "news_collect": JobSpec(
        name="news_collect", fn=job_news_collect, timeout_s=900, mem_min_gb=0.5,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="07:00", ri=30, du="17:00",
                      note="07:00–24:00 每 30 分钟；collector 内部另有 540s 看门狗")),
    "health_check": JobSpec(
        name="health_check", fn=job_health_check, timeout_s=300, mem_min_gb=0.2,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="08:00", ri=870, du="15:00",
                      note="/RI 870min ⇒ 08:00 与 22:30 各一次（REVIEW_061 五.3）")),
    "holdings_snapshot": JobSpec(
        name="holdings_snapshot", fn=job_holdings_snapshot, timeout_s=1800, mem_min_gb=0.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="15:30",
                      note="每日 15:30 触发；非交易日由运行器守卫退出码 2 跳过")),
    "notify_morning": JobSpec(
        name="notify_morning", fn=job_notify_morning, timeout_s=120, mem_min_gb=0.1,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="08:00", etl="PT4M",
                      note="交易日 08:00 早报；非交易日不发（守卫跳过）；"
                           "G3 变更包 a（未注册，待整包授权）")),
    "db_maintenance": JobSpec(
        name="db_maintenance", fn=job_db_maintenance, timeout_s=5400, mem_min_gb=0.5,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="23:30", etl="PT90M",
                      note="23:30 WAL checkpoint+磁盘+抽样 quick_check（回补中跳过）；"
                           "G3 变更包 b（未注册，待整包授权）")),
    "data_qc": JobSpec(
        name="data_qc", fn=job_data_qc, timeout_s=600, mem_min_gb=0.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="21:20", etl="PT20M",
                      note="交易日 21:20 B3 日检→数据就绪判定（先只出报告）；"
                           "G3 变更包 d（未注册，待整包授权）")),
    "bars5m_collect": JobSpec(
        name="bars5m_collect", fn=job_bars5m_collect, timeout_s=21000,
        mem_min_gb=0.5, needs_trade_day=True,
        schedule=dict(sc="DAILY", start="09:25", etl="PT6H",
                      note="交易日 09:25-15:00 主板 5 分钟线前向采集（AUTH:BARS5M-FWD）")),
    "bars5m_wd": JobSpec(
        name="bars5m_wd", fn=job_bars5m_wd, timeout_s=600,
        mem_min_gb=0.1, needs_trade_day=True,
        schedule=dict(sc="DAILY", start="10:30",
                      note="看门狗 10:30/13:05：主进程死了才重启（单实例）")),
    "factor_store_update": JobSpec(
        name="factor_store_update", fn=job_factor_store_update, timeout_s=240,
        mem_min_gb=1.0, needs_trade_day=True,
        schedule=dict(sc="DAILY", start="20:45", etl="PT20M",
                      note="交易日 20:45 因子仓月分区重算（score_v2 日更，B1/B2 用）；"
                           "等 pull_2040 完成，未就绪跳过；注册随 B1 包")),
    "backup_daily": JobSpec(
        name="backup_daily", fn=job_backup_daily, timeout_s=1800, mem_min_gb=0.5,
        needs_trade_day=False,
        schedule=dict(sc="DAILY", start="23:45", etl="PT60M",
                      note="23:45 不可再生数据日备到 C:\\claude stock（VACUUM INTO/"
                           "manifest/轮换 7 日 4 周；C: D: 同盘仅防误删）；"
                           "G3 变更包 g（未注册，待整包授权）")),
    "notify_evening": JobSpec(
        name="notify_evening", fn=job_notify_evening, timeout_s=180, mem_min_gb=0.1,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="21:45", etl="PT10M",
                      note="交易日 21:45 晚间计划（EMAIL_POLICY_V3；AUTH:B1B2-REG 改时间）")),    "plan": JobSpec(
        name="plan", fn=job_plan, timeout_s=600, mem_min_gb=1.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="21:35", etl="PT10M",
                      note="交易日 21:35 次日计划（AUTH:B1B2-REG）；带 VINF_NOTIFY")),
    "fill_am": JobSpec(
        name="fill_am", fn=job_fill_am, timeout_s=300, mem_min_gb=0.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="09:27", etl="PT5M",
                      note="交易日 09:27 竞价模拟成交（AUTH:B1B2-REG）；"
                           "竞价门禁最多等 3 分钟；带 VINF_NOTIFY")),
    "fill_pm": JobSpec(
        name="fill_pm", fn=job_fill_pm, timeout_s=300, mem_min_gb=0.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="16:55", etl="PT10M",
                      note="交易日 16:55 收盘补成交（AUTH:B1B2-REG）")),
    "close_report": JobSpec(
        name="close_report", fn=job_close_report, timeout_s=120, mem_min_gb=0.5,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="17:15", etl="PT5M",
                      note="交易日 17:15 收盘日报（AUTH:CLOSE-REG）；"
                           "16:50 拉取完成后发；带 VINF_NOTIFY")),

    "auction_snapshot": JobSpec(
        name="auction_snapshot", fn=job_auction_snapshot, timeout_s=300, mem_min_gb=0.3,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="09:20",
                      note="交易日 9:20（替代 AutoClaw 竞价快照）；窗口 09:15–09:30 自守卫")),
    "auction_full": JobSpec(
        name="auction_full", fn=job_auction_full, timeout_s=180, mem_min_gb=0.3,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="09:26", etl="PT10M",
                      note="交易日 09:26 全市场竞价快照（ZCODE_BRIEF_AUCTION926，"
                           "AUTH:405Z6-AUCTION926）；窗口 09:25:30–09:29:30 自守卫；"
                           "计划任务另设 10 分钟强停（etl）")),
    "sector_snapshot": JobSpec(
        name="sector_snapshot", fn=job_sector_snapshot, timeout_s=1800, mem_min_gb=1.0,
        needs_trade_day=True,
        schedule=dict(sc="DAILY", start="15:20",
                      note="交易日 15:20（替代 AutoClaw 行业板块）；仅增量近 10 天，"
                           "全量回补仅人工 sector-backfill（SCHED_REVIEW 三.4 核实："
                           "计划任务不自动回补历史）")),
}
