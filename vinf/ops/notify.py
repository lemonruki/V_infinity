# -*- coding: utf-8 -*-
r"""邮件告警与定时摘要（C1，ZCODE_BRIEF_C1_ALERTS）。

发送通道：smtp.qq.com:465 SSL（已测通 0.1s）。
凭据：D:\stockdb\secrets\smtp.json（用户本人填写，Zcode 不经手不打印）。
收件人：1608346728@qq.com。
文件不存在时只写 ALERTS.md + SUMMARY 提示"邮件未配置"。

即时告警：运行器在任务 exit 3/4 后调用 send_alert()。
22:45 晚报：独立 ops 任务 notify_evening。
防刷屏：同事件 2h 内最多 1 封；静默 23:00-07:00 一般级延迟。
"""
import json, os, smtplib, ssl, threading, time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta

from vinf.timeutil import now_cn

SMTP_JSON = r"D:\stockdb\secrets\smtp.json"
NOTIFY_STATUS = r"D:\stockdb\ops\status\notify"
ALERTS_FILE = os.path.join(os.environ.get("VINF_OPS_ROOT",
                            r"D:\stockdb\ops"), "status", "ALERTS.md")
SUMMARY_FILE = r"D:\stockdb\ops\status\SUMMARY.md"
QUIET_START, QUIET_END = 23, 7          # 静默时段（一般级延迟）
RATE_LIMIT_S = 2 * 3600                 # 同键 2 小时内最多 1 封
NOTIFY_DIR = os.path.join(os.environ.get("VINF_OPS_ROOT",
                      r"D:\stockdb\ops"), "status", "notify")
DEDUP_STATE = os.path.join(NOTIFY_DIR, "dedup_state.json")
RETRY_QUEUE = os.path.join(NOTIFY_DIR, "retry_queue.json")
# EMAIL_POLICY_20261009：邮件只汇报投资信息；运维类只写 ALERTS。
# 默认 off——只有生产计划任务命令里显式设 VINF_NOTIFY=prod 才发信。
# PYTEST_CURRENT_TEST 双保险：测试环境永远发不出真实邮件。
# NOTIFY_ENV 已移入 _send_email（每次现读）
# SEND_ALLOWED 已移入 _send_email（每次现读）

# 白名单：只有这五个入口可以发信（EMAIL_POLICY 三.1）
_EMAIL_SENDERS = {"notify_morning", "notify_evening", "close_report",
                  "holdings_alert", "user_action", "weekly_report"}
# TEST_MODE 已删除（REVIEW_082：闸门现读环境变量，不再需要模块级常量）   # 测试运行：只写 ALERTS 不发邮件

_sent_cache = {}                         # {subject_hash: last_sent_ts}
_lock = threading.Lock()


def _smtp_config():
    """读 smtp.json（不存在返回 None，不打印内容）。"""
    try:
        with open(SMTP_JSON, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _send_email(subject, body, level="一般", sender=None):
    """发送一封邮件（EMAIL_POLICY v2 闸门装在函数本身，REVIEW_082 一.1）。

    每次调用时现读环境变量——三个条件任一不满足即拒绝并写 ALERTS：
    1. VINF_NOTIFY == "prod"；
    2. 没有 PYTEST_CURRENT_TEST；
    3. sender 在白名单 5 个入口里。
    """
    _env = os.environ.get("VINF_NOTIFY", "off").lower()
    _pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    # REVIEW_092 2.9：白名单只此一处（旧版这里少了 weekly_report，周六周报
    # 永远被闸门拦掉；与模块顶 _EMAIL_SENDERS 是两份漂移的清单）
    if _env != "prod" or _pytest or sender not in _EMAIL_SENDERS:
        try:
            with open(ALERTS_FILE, "a", encoding="utf-8") as f:
                f.write(f"{now_cn().isoformat()}\temail_gate_blocked\t"
                        f"env={_env}\tpytest={_pytest}\tsender={sender}\t{subject}\n")
        except Exception:
            pass
        return False, (f"gate_blocked(env={_env},pytest={_pytest},"
                       f"sender={sender})")
    """发送一封邮件。返回 (ok, error_msg)。"""
    cfg = _smtp_config()
    if cfg is None:
        return False, "smtp.json 未配置"

    msg = MIMEMultipart()
    msg["Subject"] = f"[V∞][{level}] {subject}"
    msg["From"] = cfg.get("from", cfg.get("user", ""))
    msg["To"] = cfg.get("to", "")
    msg.attach(MIMEText(body, "plain", "utf-8"))

    try:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(cfg["host"], int(cfg["port"]), context=ctx,
                              timeout=30) as srv:
            srv.login(cfg["user"], cfg["password"])
            srv.send_message(msg)
        return True, ""
    except Exception as e:
        return False, repr(e)[:120]


# 原始函数的稳定引用（conftest 在测试里只替换 _send_email 名字；
# 测试用 _send_email_real + mock SMTP 验证闸门本身）
_send_email_real = _send_email


def _is_quiet():
    h = now_cn().hour
    return QUIET_START <= h or h < QUIET_END


def _rate_limited(key):
    """持久化去重（REVIEW_080 ①：内存缓存在每任务新进程里形同虚设）。
    键 = 任务名|退出码|交易日（不含报错文本），同键 2 小时内最多 1 封。"""
    now = time.time()
    with _lock:
        st = {}
        try:
            with open(DEDUP_STATE, encoding="utf-8") as _fh:
                st = json.load(_fh)
        except Exception:
            pass
        last = st.get(key, 0)
        if now - last < RATE_LIMIT_S:
            return True
        st[key] = now
        st = {k: v for k, v in st.items() if now - v < 24 * 3600}
        try:
            os.makedirs(NOTIFY_DIR, exist_ok=True)
            with open(DEDUP_STATE, "w", encoding="utf-8") as _fh:
                json.dump(st, _fh)
        except Exception:
            pass
        return False


def _log_result(subject, ok, err=""):
    os.makedirs(NOTIFY_STATUS, exist_ok=True)
    ts = now_cn().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(NOTIFY_STATUS, f"{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"time": now_cn().isoformat(), "subject": subject,
                   "ok": ok, "error": err}, f, ensure_ascii=False, indent=1)


def send_alert(subject, body, level="一般", dedup_key=None, sender=None):
    """即时告警（EMAIL_POLICY v2）。运维类（退出码/超时/步骤失败）只写 ALERTS。
    只接受白名单入口（sender 参数）且 VINF_NOTIFY=prod 且非 pytest 才真发。"""
    _process_retry_queue()
    _env = os.environ.get("VINF_NOTIFY", "off").lower()
    if _env != "prod" or os.environ.get("PYTEST_CURRENT_TEST"):
        # 运维/测试：只写 ALERTS（不发邮件）
        with open(ALERTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now_cn().isoformat()}\tnotify_off\t{level}\t{subject}\n")
        return False, "notify_off_alerts_only"
    if sender not in _EMAIL_SENDERS:
        # 运维类：白名单外不发邮件
        with open(ALERTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now_cn().isoformat()}\tops_no_email\t{level}\t{subject}\n")
        return False, "ops_alerts_only"
    if dedup_key and _rate_limited(dedup_key):
        with open(ALERTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now_cn().isoformat()}\tsuppressed_duplicate\t{level}\t{subject}\n")
        return False, "suppressed_duplicate"
    if level == "一般" and _is_quiet():
        with open(ALERTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now_cn().isoformat()}\talert_deferred\t一般\t{subject}\n")
        return False, "deferred_to_morning"

    ok, err = _send_email(subject, body, level, sender=sender)
    _log_result(subject, ok, err)
    if not ok:
        _enqueue_retry(subject, body, level, sender)
        with open(ALERTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now_cn().isoformat()}\temail_failed\t{level}\t{subject}\t{err}\n")
    return ok, err


def _enqueue_retry(subject, body, level, sender=None):
    """发送失败 → 30 分钟后重试一次（由下次 notify 活动触发）。"""
    try:
        q = []
        try:
            with open(RETRY_QUEUE, encoding="utf-8") as _fh:
                q = json.load(_fh)
        except Exception:
            pass
        q.append({"subject": subject, "body": body[:2000], "level": level,
                  "sender": sender,
                  "due_ts": time.time() + 1800, "retries": 0,
                  "created": now_cn().isoformat()})
        os.makedirs(NOTIFY_DIR, exist_ok=True)
        with open(RETRY_QUEUE, "w", encoding="utf-8") as _fh:
            json.dump(q, _fh, ensure_ascii=False)
    except Exception:
        pass


def _process_retry_queue():
    """到点的失败重试一次；再失败标记 to_morning（次日早报读取）。"""
    try:
        with open(RETRY_QUEUE, encoding="utf-8") as _fh:
            q = json.load(_fh)
    except Exception:
        return
    if not q:
        return
    now = time.time()
    keep = []
    for item in q:
        if item.get("retries", 0) >= 1 and item.get("due_ts", 0) <= now:
            with open(ALERTS_FILE, "a", encoding="utf-8") as f:
                f.write(f"{now_cn().isoformat()}\tto_morning\t{item.get('level')}\t"
                        f"{item['subject']}\n")
            continue
        if item.get("due_ts", 0) <= now and item.get("retries", 0) < 1:
            ok, err = _send_email(item["subject"], item["body"], item["level"],
                          sender=item.get("sender"))
            _log_result(item["subject"] + " [retry]", ok, err)
            if ok:
                continue
            item["retries"] = 1
            item["due_ts"] = now + 1800
        keep.append(item)
    try:
        with open(RETRY_QUEUE, "w", encoding="utf-8") as _fh:
            json.dump(keep, _fh, ensure_ascii=False)
    except Exception:
        pass


def _holdings_today():
    """持仓今日表现（读用户 CSV + 当日日线/竞价）。返回中文行列表。"""
    import csv as _csv
    import sqlite3 as _sq
    HOLDINGS_CSV = r"D:\stockdb\review\inbox\HOLDINGS_USER_20261006.csv"
    if not os.path.isfile(HOLDINGS_CSV):
        return ["（持仓文件未找到）"]
    today = now_cn().strftime("%Y%m%d")
    con = _sq.connect(f"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    # 先查 daily 表是否已到今天（REVIEW_083 一.2）
    max_date = con.execute("SELECT MAX(trade_date) FROM daily").fetchone()[0]
    if max_date < today:
        con.close()
        return ["今日行情数据还没到，明早的早报补上。"]
    lines = []
    with open(HOLDINGS_CSV, encoding="utf-8-sig") as _fh:
        for row in _csv.DictReader(_fh):
            code = (row.get("code") or "").strip()
            name = row.get("name") or ""
            suf = (".SH" if code.startswith(("6", "9")) else ".SZ")
            r = con.execute(
                "SELECT close, open, high, low FROM daily WHERE ts_code=? AND trade_date=?",
                (code + suf, today)).fetchone()
            prev = con.execute(
                "SELECT close FROM daily WHERE ts_code=? AND trade_date<? "
                "ORDER BY trade_date DESC LIMIT 1", (code + suf, today)).fetchone()
            if r and prev:
                close, open_, high, low = float(r[0]), float(r[1]), float(r[2]), float(r[3])
                prev_close = float(prev[0])
                chg = (close / prev_close - 1) * 100
                tag = ""
                lim = con.execute(
                    "SELECT up_limit, down_limit FROM stk_limit WHERE ts_code=? AND trade_date=?",
                    (code + suf, today)).fetchone()
                if lim:
                    if abs(close - float(lim[0])) < 0.01:
                        tag = " [涨停]"
                    elif abs(close - float(lim[1])) < 0.01:
                        tag = " [跌停]"
                # 停牌核对（suspend_d）
                susp = con.execute(
                    "SELECT COUNT(*) FROM suspend_d WHERE ts_code=? AND trade_date=?",
                    (code + suf, today)).fetchone()[0]
                if susp:
                    tag += " [停牌]"
                lines.append(f"  {code} {name}: 收盘 {close:.2f} ({chg:+.2f}%){tag}")
            else:
                # 数据已到但这只没有 → 查停牌
                susp = con.execute(
                    "SELECT COUNT(*) FROM suspend_d WHERE ts_code=? AND trade_date=?",
                    (code + suf, today)).fetchone()[0]
                if susp:
                    lines.append(f"  {code} {name}: 停牌")
                else:
                    lines.append(f"  {code} {name}: 今日无行情")
    con.close()
    return lines


def _system_status_line():
    """系统状态（REVIEW_084 四）：白话中文，无英文任务名。
    检查：最近 24 小时失败任务 + 日频表新鲜度 + 当天 score_v2。"""
    from datetime import timedelta
    cutoff = now_cn() - timedelta(hours=24)
    OPS_STATUS = os.path.join(os.environ.get(
        "VINF_OPS_ROOT", r"D:\stockdb\ops"), "status")
    issues = []
    # 1. 最近 24 小时内最后一次运行仍失败的任务
    _job_names_cn = {"backup_daily": "数据备份", "db_maintenance": "数据库维护",
                     "data_qc": "数据质检", "factor_store_update": "因子更新",
                     "news_collect": "新闻采集", "sector_snapshot": "板块采集",
                     "auction_full": "竞价采集", "holdings_snapshot": "持仓快照",
                     "health_check": "健康检查"}
    if os.path.isdir(OPS_STATUS):
        for job in os.listdir(OPS_STATUS):
            lp = os.path.join(OPS_STATUS, job, "latest.json")
            if not os.path.isfile(lp):
                continue
            try:
                import json as _j
                from vinf.timeutil import to_cn
                from datetime import datetime as _dt
                with open(lp, encoding="utf-8") as _fh:
                    r = _j.load(_fh)
                started = r.get("started_at", "")
                if not started:
                    continue
                st = to_cn(_dt.fromisoformat(started))
                if st >= cutoff and r.get("exit_code") in (3, 4):
                    ack_p = os.path.join(OPS_STATUS, "ACKNOWLEDGED.md")
                    if os.path.isfile(ack_p):
                        with open(ack_p, encoding="utf-8") as _fh:
                            acked = any(job in ln for ln in _fh)
                        if acked:
                            continue
                    issues.append(_job_names_cn.get(job, job))
            except Exception:
                continue
    # 2. 日频表新鲜度（REVIEW_084 四.2；REVIEW_093 四：与**最近一个交易日**
    #    比而不是和今天比——周末/节假日 17 点后不再误报"行情数据还没到"）
    try:
        import sqlite3 as _sq
        con = _sq.connect("file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
        mx = con.execute("SELECT MAX(trade_date) FROM daily").fetchone()[0]
        today = now_cn().strftime("%Y%m%d")
        exp = con.execute(
            "SELECT MAX(cal_date) FROM trade_cal "
            "WHERE CAST(is_open AS INTEGER)=1 AND cal_date<=?", (today,)).fetchone()[0]
        con.close()
        if exp and mx < exp and now_cn().hour >= 17:
            issues.append("今天的行情数据还没到")
    except Exception:
        pass
    if not issues:
        return "系统状态：正常"
    parts = []
    for issue in issues:
        if "备份" in issue:
            parts.append("昨晚数据备份没有完成，今晚重试")
        elif "维护" in issue:
            parts.append("昨晚数据库维护没有完成，今晚重试")
        elif "健康检查" in issue:
            continue  # 健康检查自身失败不写入状态行（23:05）
        elif "竞价" in issue:
            parts.append("今日竞价数据采集有问题")
        elif "板块" in issue:
            parts.append("板块数据采集暂不可用")
        elif "持仓" in issue:
            parts.append("持仓快照未完成")
        elif "质检" in issue:
            # REVIEW_093 四：数据质检单列，不再落进"数据"分支被说成行情未到
            parts.append("数据质检未通过，正在排查")
        elif "数据" in issue:
            parts.append("今日行情数据还没到")
        else:
            parts.append(f"{issue}需要关注")
    return "系统状态：" + "；".join(parts)


# 冻结账本根（测试里 monkeypatch 此常量实现账本隔离）
ACCOUNTS_DIR = r"D:\stockdb\vinf_factors\accounts"

# REVIEW_091 一.3（G2 不通过后的如实说明；去掉一切"统计显著"表述）：
FIXED_DISCLAIMER = ("——\n"
                    "模拟账户，不自动下单。\n"
                    "A1016 在 2020–2025 年回测中优于随机选股，但 2016–2019 年的"
                    "样本外检验没有通过（与随机无差别），目前视为未经证实，"
                    "正在前推验证。")


def _plan_summary_lines(label, accounts=(("main_300k", 300_000),),
                        expect_date=None, miss_line=None):
    """读冻结账本生成计划摘要（REVIEW_092 §2.6 / REVIEW_091 二.2–3）。

    - 有计划：top-K 目标 + 按决策日收盘价估算的股数/金额（注明以开盘价为准）
    - 无计划：如实写"暂无"，不写死"周日上线"这类会过期的句子
    - REVIEW_093 三.3：expect_date 给定时，账本最后一行的决策日必须等于它
      （晚报=今天；早报=上一交易日），对不上写 miss_line（默认
      "今晚计划未生成（见告警）"）——避免把旧计划当成新计划播报。
    - 观察账户（创业板/科创板）：标明无交易权限仅观察
    换仓日/持有中的区分待生产执行层（REVIEW_092 §2.2）上线后接入。
    """
    import sqlite3
    lines = []
    for acc, capital in accounts:
        entry = None
        try:
            p = os.path.join(ACCOUNTS_DIR, acc, "plans.jsonl")
            with open(p, encoding="utf-8") as _fh:
                for ln in _fh:
                    if ln.strip():
                        entry = ln
        except Exception:
            entry = None
        if not entry:
            lines.append(f"{label}（{acc}）：暂无（等首份冻结计划）")
            continue
        rec = json.loads(entry)
        # REVIEW_093 三.3：日期匹配——只认期望决策日的计划
        if expect_date is not None and rec.get("date") != expect_date:
            lines.append(f"{label}（{acc}）：{miss_line or '今晚计划未生成（见告警）'}"
                         f"（账本最新决策日 {rec.get('date', '?')} ≠ {expect_date}）")
            continue
        date, K = rec.get("date", "?"), rec.get("metadata", {}).get("K", 10)
        codes = [str(c) for c in rec.get("targets", [])][:K]
        lines.append(f"{label}（{acc}，决策 {date}，以开盘价为准）：")
        px_name = {}
        if codes:
            try:
                con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro",
                                      uri=True)
                ph = ",".join("?" * len(codes))
                suf = [c + (".SH" if c[:2] == "60" else ".SZ") for c in codes]
                for ts, name, close in con.execute(
                        f"SELECT d.ts_code, s.name, d.close FROM daily d "
                        f"LEFT JOIN stock_basic_L s ON s.ts_code=d.ts_code "
                        f"WHERE d.trade_date=? AND d.ts_code IN ({ph})",
                        [date] + suf):
                    px_name[ts[:6]] = (name or "?", close)
                con.close()
            except Exception:
                pass
        budget = capital / max(K, 1)
        for i, c in enumerate(codes, 1):
            name, close = px_name.get(c, ("?", None))
            try:
                close = float(close) if close is not None else None
            except (TypeError, ValueError):
                close = None
            if close and close > 0:
                sh = int(budget // (close * 100)) * 100   # 100 股一手
                lines.append(f"  #{i} {c} {name}：{sh:,} 股≈¥{sh*close:,.0f}"
                             f"（按决策日收盘 {close:.2f} 估算）")
            else:
                lines.append(f"  #{i} {c} {name}：股数待竞价价定")
        n_cand = len(rec.get("targets", [])) - len(codes)
        if n_cand > 0:
            lines.append(f"  （候补 {n_cand} 只，成交阶段按序递补）")
    lines.append("观察账户（创业板/科创板）：无交易权限，仅观察"
                 "（观察账户冻结账本周一以后再上线）")
    return lines


def send_morning_report(con=None):
    """08:00 早报（EMAIL_POLICY v2）：持仓公告 + 今日计划 + 一行系统状态。"""
    body_parts = ["V∞ 早报", f"{now_cn().strftime('%F %T')}", ""]

    # 持仓公告（C2 上线后接入）
    body_parts.append("持仓公告：下周上线（C2 个股诊断完成后接入）")
    body_parts.append("")

    # 今日计划（REVIEW_092 2.9：读账本，不写死）
    # REVIEW_093 三.3：早报只认决策日=上一交易日的计划（那才是今天要执行的）
    from vinf.bt.frozen import _prev_trade_date
    _today = now_cn().strftime("%Y%m%d")
    expect = _prev_trade_date(_today)
    body_parts.extend(_plan_summary_lines(
        "今日计划", expect_date=expect,
        miss_line="昨日计划未生成（见告警）"))
    body_parts.append("")

    # 系统状态（一行）
    body_parts.append(_system_status_line())
    body_parts.append(FIXED_DISCLAIMER)

    return _send_email("早报", "\n".join(body_parts), "一般",
                       sender="notify_morning")


def send_evening_report():
    """22:45 晚报（EMAIL_POLICY v2）：持仓表现 + 下一交易日计划 + 一行系统状态。"""
    body_parts = ["V∞ 晚报", f"{now_cn().strftime('%F %T')}", ""]

    # 持仓今日表现
    body_parts.append("持仓今日表现：")
    body_parts.extend(_holdings_today())
    body_parts.append("")

    # 下一交易日计划（REVIEW_092 2.9：读账本，不写死）
    # REVIEW_093 三.3：晚报只认决策日=今天的计划；旧计划不冒充新计划
    body_parts.extend(_plan_summary_lines(
        "下一交易日计划", expect_date=now_cn().strftime("%Y%m%d"),
        miss_line="今晚计划未生成（见告警）"))
    body_parts.append("")

    # 系统状态（一行）
    body_parts.append(_system_status_line())
    body_parts.append(FIXED_DISCLAIMER)

    return _send_email("晚报", "\n".join(body_parts), "一般",
                       sender="notify_evening")


# ---- 运行器集成钩子 ----
def on_job_exit(rec):
    """运行器在任务结束时调用（exit 3/4 → 发即时告警）。"""
    code = rec.get("exit_code", 0)
    if code not in (3, 4):
        return
    job = rec.get("job", "unknown")
    reason = str(rec.get("exit_reason", ""))[:80]
    level = "重要" if "timeout" in reason.lower() else "一般"
    # EMAIL_POLICY v2：退出码一律不发邮件，只写 ALERTS（由 Zcode/审查方处理）
    with open(ALERTS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{rec.get('ended_at', now_cn().isoformat())}\t{job}\t{code}\t"
                f"{str(rec.get('exit_reason', ''))[:100]}\n")
