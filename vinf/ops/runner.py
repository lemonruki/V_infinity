# -*- coding: utf-8 -*-
"""vinf.ops 运行器（PLAN_ROLES_MIGRATION 2026-10-07 第二节，SYSTEM_SPEC v1.6）。

调用：python -m vinf.ops run <job> [--dry-run] | python -m vinf.ops register [--dry-run] [--auth <word>]

退出码：0=成功；2=按规则跳过（非交易日/锁占用/内存不足/dry-run）；3=超时；4=出错。

状态：D:\\stockdb\\ops\\status\\<job>\\<时间戳>.json + latest.json；每次运行后重生成
D:\\stockdb\\ops\\status\\SUMMARY.md（审查方直接读）。
日志：D:\\stockdb\\ops\\logs\\<job>\\<时间戳>.log。

保障：整体时间上限（到点先写状态再退）、faulthandler 每 120s 留栈、锁文件防重入、
交易日守卫（holdings_snapshot）、启动前可用内存检查。
"""
import faulthandler
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field

sys.path.insert(0, r"D:\stockdb\vinf_factors")
from vinf.timeutil import now_cn, iso_cn   # SYSTEM_SPEC v1.7 §3.1 北京时间

OPS_ROOT = os.environ.get("VINF_OPS_ROOT", r"D:\stockdb\ops")
PROJECT = r"D:\stockdb\vinf_factors"
VENV_PY = os.path.join(PROJECT, ".venv", "Scripts", "python.exe")
AUTH_REGISTER = "AUTH:405Z1-OPS-REG"
AUTH_REGISTER_EXTRA = {"AUTH:405Z4-NOTIFY-REG"}   # 追加授权词（按需添加）
# 范围受限授权词 → 只允许注册列出的 job（AUTH:405Z6-AUCTION926 只限 auction_full，
# ZCODE_BRIEF_AUCTION926 一节）
AUTH_REGISTER_SCOPED = {"AUTH:405Z6-AUCTION926": ("auction_full",),
                           # G3 变更包（REVIEW_075 三，AUTH:405Z10-G3-PACKAGE）：
                           # a/b/c3/d/g 立即注册；c2/c4/h 周六另行执行
                           "AUTH:405Z10-G3-PACKAGE": ("notify_morning", "db_maintenance",
                                                      "data_qc", "backup_daily")}

EXIT_OK, EXIT_SKIP, EXIT_TIMEOUT, EXIT_ERROR = 0, 2, 3, 4
EXIT_HOOK = os._exit                              # 测试可注入（超时路径不真杀进程）


def _lock_streak_path(job):
    return os.path.join(OPS_ROOT, "status", job, "lock_streak.json")


def _read_lock_streak(job):
    """REVIEW_073 0.2：连续 locked 计数（持久化，跨进程）。"""
    try:
        return json.load(open(_lock_streak_path(job), encoding="utf-8")).get("n", 0)
    except Exception:
        return 0


def _write_lock_streak(job, n):
    try:
        os.makedirs(os.path.dirname(_lock_streak_path(job)), exist_ok=True)
        with open(_lock_streak_path(job), "w", encoding="utf-8") as stream:
            json.dump({"n": n, "ts": _now()}, stream)
    except Exception:
        pass


@dataclass
class JobSpec:
    name: str
    fn: object                                  # fn(ctx) -> dict（steps/rows 等）
    timeout_s: float
    mem_min_gb: float = 0.0                     # 0=不检查
    needs_trade_day: bool = False
    schedule: dict = field(default_factory=dict)   # register 用：{"kind","start","ri","du","note"}


# ---------- 状态与日志 ----------

def _now():
    return iso_cn()


def _append_alert(rec):
    """退出码 3/4 → 追加一行到 ALERTS.md（用户 2026-10-07 要求）。"""
    try:
        path = os.path.join(OPS_ROOT, "status", "ALERTS.md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write("{}\t{}\t{}\t{}\n".format(
                rec.get("ended_at") or _now(), rec.get("job"),
                rec.get("exit_code"), str(rec.get("exit_reason"))[:100]))
    except Exception:
        pass


def _write_status(job, rec):
    d = os.path.join(OPS_ROOT, "status", job)
    os.makedirs(d, exist_ok=True)
    ts = rec.get("started_ts", now_cn().strftime("%Y%m%d_%H%M%S"))
    with open(os.path.join(d, ts + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    with open(os.path.join(d, "latest.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    if rec.get("exit_code") in (EXIT_TIMEOUT, EXIT_ERROR):
        _append_alert(rec)
        try:                                          # C1 邮件告警
            from .notify import on_job_exit
            on_job_exit(rec)
        except Exception:
            pass                                      # 邮件失败不影响状态写入
    from .prod_reliability import record_production_failure
    record_production_failure(OPS_ROOT, rec)
    _write_summary()


def _write_summary():
    """汇总各 job 的 latest.json → SUMMARY.md。"""
    base = os.path.join(OPS_ROOT, "status")
    os.makedirs(base, exist_ok=True)
    rows = []
    for job in sorted(os.listdir(base)):
        lp = os.path.join(base, job, "latest.json")
        if not os.path.isfile(lp):
            continue
        try:
            r = json.load(open(lp, encoding="utf-8"))
        except Exception:
            continue
        rows.append((job, r))
    lines = ["# VINF OPS SUMMARY（每次运行后自动重生成）", "",
             f"生成时间: {_now()}"]
    # 最近 24 小时告警置顶（异常不再静默：REVIEW_065 〇.2 SYSTEM 下该段曾整体缺失）
    try:
        import datetime as _dt
        from datetime import timedelta as _td
        cutoff = now_cn() - _td(hours=24)              # aware，与告警时间戳同口径
        recent = []
        ap = os.path.join(base, "ALERTS.md")
        if os.path.isfile(ap):
            for ln in open(ap, encoding="utf-8", errors="replace"):
                parts = ln.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    try:
                        ts = _dt.datetime.fromisoformat(parts[0])
                        if ts.tzinfo is None:          # 历史遗留 naive 行按北京时间补
                            ts = ts.replace(tzinfo=now_cn().tzinfo)
                        if ts >= cutoff:
                            recent.append(ln.rstrip("\n"))
                    except ValueError:
                        continue
        lines += ["", f"## 最近 24 小时告警（{len(recent)} 条）"]
        lines += recent[-20:] if recent else ["（无）"]
    except Exception as e:
        lines += ["", f"## 最近 24 小时告警（生成失败：{e!r}）"]
    lines += ["",
             "| job | 最近开始 | 结束 | 退出码 | 原因 | 关键指标 | git |",
             "|---|---|---|---|---|---|---|"]
    for job, r in rows:
        metrics = r.get("metrics") or {}
        m = " ".join(f"{k}={v}" for k, v in list(metrics.items())[:6])
        lines.append(f"| {job} | {r.get('started_at','')} | {r.get('ended_at','')} | "
                     f"{r.get('exit_code','')} | {r.get('exit_reason','')} | {m} | "
                     f"{(r.get('git_commit') or '')[:8]} |")
    lines += ["", "（异常判定：exit_code 非 0/2 或 steps 中有 ok=false）"]
    with open(os.path.join(base, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _git_commit():
    """直接读 .git/HEAD 与 ref 文件取提交号（不调用 git 命令、不改系统配置——
    SYSTEM 账户下 git 因 dubious ownership 拒绝，REVIEW_065 〇.3）。"""
    import re
    gd = os.path.join(PROJECT, ".git")
    try:
        head = open(os.path.join(gd, "HEAD"), encoding="utf-8").read().strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            path = os.path.join(gd, ref.replace("/", os.sep))
            return open(path, encoding="utf-8").read().strip()
        return head                                   # detached HEAD
    except Exception:
        return None


# ---------- 锁 ----------

def _acquire_lock(job, timeout_s):
    os.makedirs(os.path.join(OPS_ROOT, "locks"), exist_ok=True)
    path = os.path.join(OPS_ROOT, "locks", job + ".lock")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {_now()}".encode())
        os.close(fd)
        return path, None
    except FileExistsError:
        try:
            age = time.time() - os.path.getmtime(path)
        except OSError:
            age = 0
        if age > max(2 * timeout_s, 600):          # 僵尸锁（超过 2 倍时限）接管
            try:
                os.remove(path)
                return _acquire_lock(job, timeout_s)
            except OSError:
                pass
        return None, path


def _release_lock(path):
    try:
        if path:
            os.remove(path)
    except OSError:
        pass


# ---------- 守卫 ----------

def _mem_ok(min_gb):
    if min_gb <= 0:
        return True, None
    try:
        import psutil
        avail = psutil.virtual_memory().available / 1e9
        return avail >= min_gb, f"available={avail:.1f}G (需≥{min_gb}G)"
    except Exception:
        return True, "psutil不可用，跳过检查"


def _is_trade_day():
    try:
        sys.path.insert(0, PROJECT)
        from vinf.data.core import connect_ro
        from vinf.news.sessions import TradeCalendar
        con = connect_ro()
        cal = TradeCalendar(con)
        today = now_cn().strftime("%Y%m%d")
        ok = today in cal.days               # 属性名是 days（曾误写 opens，10/8 首跑前修复）
        con.close()
        return ok, today
    except Exception as e:
        return False, f"calendar_error:{e!r}"


# ---------- 主流程 ----------

def run_job(spec, dry_run=False):
    started = now_cn()
    rec = dict(job=spec.name, started_at=_now(),
               started_ts=started.strftime("%Y%m%d_%H%M%S"),
               git_commit=_git_commit(), host=os.environ.get("COMPUTERNAME"),
               steps=[], metrics={}, peak_mem_mb=0)

    def finish(code, reason, run_steps=None, metrics=None):
        rec.update(ended_at=_now(), exit_code=code, exit_reason=reason,
                   steps=run_steps or [], metrics=metrics or {})
        _write_status(spec.name, rec)
        return code

    if dry_run:
        mem_ok, mem_info = _mem_ok(spec.mem_min_gb)
        td_ok, td_info = (_is_trade_day() if spec.needs_trade_day else (True, "不要求"))
        plan = dict(job=spec.name, timeout_s=spec.timeout_s, mem_min_gb=spec.mem_min_gb,
                    needs_trade_day=spec.needs_trade_day, mem_ok=mem_ok, mem_info=mem_info,
                    trade_day_ok=td_ok, trade_day_info=td_info,
                    lock=os.path.join(OPS_ROOT, "locks", spec.name + ".lock"),
                    action="dry-run：不执行、不写状态、不上锁")
        print(json.dumps(plan, ensure_ascii=False, indent=1))
        return EXIT_SKIP

    # 日志文件（同时 tee 到 stdout 由调用方重定向，这里只落盘 print 副本）
    log_dir = os.path.join(OPS_ROOT, "logs", spec.name)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, rec["started_ts"] + ".log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace",
                buffering=1)             # 行缓冲：进程死也至少留一行
    _orig_stdout = sys.stdout

    class _Tee:
        def write(self, s):
            _orig_stdout.write(s)
            logf.write(s)

        def flush(self):
            _orig_stdout.flush()
            logf.flush()

    sys.stdout = _Tee()

    mem_ok, mem_info = _mem_ok(spec.mem_min_gb)
    if not mem_ok:
        print(f"[{spec.name}] 内存不足跳过：{mem_info}")
        sys.stdout = _orig_stdout
        logf.close()
        return finish(EXIT_SKIP, f"low_memory: {mem_info}")
    if spec.needs_trade_day:
        td_ok, td_info = _is_trade_day()
        if not td_ok:
            print(f"[{spec.name}] 非交易日跳过（{td_info}）")
            sys.stdout = _orig_stdout
            logf.close()
            return finish(EXIT_SKIP, f"not_trade_day: {td_info}")
    lock_path, held_by = _acquire_lock(spec.name, spec.timeout_s)
    if lock_path is None:
        print(f"[{spec.name}] 已有实例在运行（{held_by}），跳过")
        # REVIEW_073 0.2：连续 locked 监控（持久化文件，跨进程）
        streak = _read_lock_streak(spec.name) + 1
        _write_lock_streak(spec.name, streak)
        if streak >= 2:
            _append_alert({"job": spec.name, "exit_code": 2,
                           "exit_reason": f"连续{streak}次locked",
                           "ended_at": _now()})
            _write_lock_streak(spec.name, 0)     # 重置避免每30分钟告警一次
        # 检查上次是否留下锁但无状态
        latest = os.path.join(OPS_ROOT, "status", spec.name, "latest.json")
        lock_age = time.time() - os.path.getmtime(held_by) if os.path.exists(held_by) else 0
        if not os.path.isfile(latest) and lock_age > 300:
            _append_alert({"job": spec.name, "exit_code": 2,
                           "exit_reason": f"锁存在但无状态文件（锁龄{lock_age:.0f}s）",
                           "ended_at": _now()})
        sys.stdout = _orig_stdout
        logf.close()
        return finish(EXIT_SKIP, "locked")

    # 峰值内存采样
    _write_lock_streak(spec.name, 0)                # 成功拿到锁 → 重置连续 locked 计数
    peak = {"mb": 0.0}
    stop = threading.Event()

    def _sample():
        import psutil
        p = psutil.Process()
        while not stop.is_set():
            try:
                peak["mb"] = max(peak["mb"], p.memory_info().rss / 1e6)
            except Exception:
                pass
            stop.wait(2.0)

    sampler = threading.Thread(target=_sample, daemon=True)
    sampler.start()

    # 看门狗：到点先写状态再硬退出
    def _watchdog():
        rec["ended_at"] = _now()
        rec.update(exit_code=EXIT_TIMEOUT, exit_reason=f"timeout({spec.timeout_s:.0f}s)")
        try:
            _release_lock(lock_path)
            _write_status(spec.name, rec)
        finally:
            EXIT_HOOK(EXIT_TIMEOUT)

    wd = threading.Timer(spec.timeout_s, _watchdog)
    wd.daemon = True
    wd.start()
    faulthandler.dump_traceback_later(120, repeat=True, file=logf)
    # REVIEW_073 0.4：enable() 捕获致命信号（SIGSEGV 等），进程崩溃时至少留栈
    faulthandler.enable(file=logf, all_threads=True)

    code, reason, steps, metrics = EXIT_ERROR, "error", [], {}
    try:
        print(f"[{spec.name}] 开始 {_now()}（timeout={spec.timeout_s:.0f}s mem≥{spec.mem_min_gb}G）")
        out = spec.fn(rec) or {}
        steps = out.get("steps", [])
        metrics = out.get("metrics", {})
        failed = [s for s in steps if s.get("ok") is False]
        code = EXIT_OK if not failed else EXIT_ERROR
        reason = "ok" if not failed else f"{len(failed)} step(s) failed"
        if not failed and any(s.get("qa_status") == "not_executed" for s in steps):
            code, reason = EXIT_SKIP, "质检未执行"
        print(f"[{spec.name}] 完成 {_now()} code={code} reason={reason}")
    except SystemExit as e:                        # job 内部主动退出码
        code = int(e.code or EXIT_ERROR)
        reason = f"job SystemExit({e.code})"
    except Exception:
        traceback.print_exc()
        code, reason = EXIT_ERROR, "exception: " + traceback.format_exc(limit=3)[-300:]
    finally:
        faulthandler.cancel_dump_traceback_later()
        wd.cancel()
        stop.set()
        if rec.get("exit_code") != EXIT_TIMEOUT:   # 看门狗已定的超时不被覆盖
            rec.update(ended_at=_now(), exit_code=code, exit_reason=reason,
                       steps=steps, metrics=metrics)
        rec["peak_mem_mb"] = round(peak["mb"], 1)
        _write_status(spec.name, rec)
        _release_lock(lock_path)
        print(f"[{spec.name}] 状态已写入，退出码={rec.get('exit_code')}")
        sys.stdout = _orig_stdout
        logf.close()
    return rec.get("exit_code", code)


# ---------- 注册 ----------

TEMPLATE_TASK = "VINF_pull_1650"                  # 运行身份/级别照抄此任务（REVIEW_061 五.1）


def _template_principal():
    """读回模板任务的 Principal（UserId/LogonType/RunLevel）。
    返回 (ru, rl, need_password)。读不到时保守返回 (None, None, None) 由调用方中止。"""
    import re
    import subprocess as sp
    try:
        xml = sp.run(["schtasks", "/Query", "/TN", TEMPLATE_TASK, "/XML"],
                     capture_output=True).stdout.decode("utf-8", errors="replace")
    except Exception:
        return None, None, None
    uid = re.search(r"<UserId>([^<]*)</UserId>", xml)
    logon = re.search(r"<LogonType>([^<]*)</LogonType>", xml)
    runlevel = re.search(r"<RunLevel>([^<]*)</RunLevel>", xml)
    ru = "SYSTEM" if (uid and uid.group(1) in ("S-1-5-18", "SYSTEM")) else (uid.group(1) if uid else None)
    rl = "HIGHEST" if (runlevel and "Highest" in runlevel.group(1)) else "LIMITED"
    need_pw = bool(logon and logon.group(1) in ("Password", "S4U", "Interactive"))
    # S4U/Interactive 无需保存密码；Password 型必须由用户本机输入 → 中止
    need_pw = bool(logon and logon.group(1) == "Password")
    return ru, rl, need_pw


def register_commands(dry_run=True, auth=None, only=None):
    """构建/（凭授权）执行 schtasks 注册命令。任务名 VINF_OPS_<job>。
    运行身份与级别照抄 VINF_pull_1650；模板若需保存密码则中止交用户处理。
    only：只处理列出的 job。schedule 带 etl（如 PT10M）时注册后用 PowerShell
    设置任务级"运行超过即停止"（schtasks /Create 本身不带此参数）。"""
    from .jobs import JOBS
    if only:
        bad = [n for n in only if n not in JOBS]
        if bad:
            print(f"[register] 未知 job: {bad}；可用: {', '.join(JOBS)}")
            return EXIT_ERROR
    ru, rl, need_pw = _template_principal()
    if need_pw or not ru:
        print(f"[register] 模板 {TEMPLATE_TASK} 需要保存密码或读不到运行身份"
              f"（ru={ru}）——停止，交用户在任务计划程序中处理。")
        return EXIT_ERROR
    print(f"[register] 模板 {TEMPLATE_TASK} 设置：运行身份={ru} 运行级别={rl}（照抄，无密码需求）")
    cmds = []
    for name, spec in JOBS.items():
        if only and name not in only:
            continue
        sch = spec.schedule
        if not sch:
            continue
        tr = f"cmd /c cd /d {PROJECT} && {VENV_PY} -m vinf.ops run {name}"
        c = (f'schtasks /Create /F /TN VINF_OPS_{name} /TR "{tr}" '
             f'/SC {sch.get("sc", "DAILY")} /ST {sch.get("start", "08:00")}')
        if sch.get("ri"):
            c += f' /RI {sch["ri"]} /DU {sch.get("du", "1:00")}'
        c += f" /RU {ru} /RL {rl}"
        post = None
        if sch.get("etl"):        # 任务级强停（第二层保险，brief 一节）
            post = (f"powershell -NoProfile -Command \"$t = Get-ScheduledTask "
                    f"-TaskName 'VINF_OPS_{name}'; "
                    f"$t.Settings.ExecutionTimeLimit = '{sch['etl']}'; "
                    f"Set-ScheduledTask -InputObject $t | Out-Null\"")
        cmds.append((name, c, spec.timeout_s, sch.get("note", ""), post, sch.get("etl")))
    print("=== vinf.ops 注册计划（时限由运行器内部 watchdog 强制；tzutil 已确认为 China Standard Time） ===")
    for name, c, tmo, note, post, etl in cmds:
        print(f"\n# {name}（timeout={tmo:.0f}s {note}）\n{c}")
        if post:
            print(f"# {name} 任务级强停 ExecutionTimeLimit={etl}\n{post}")
    if dry_run:
        print("\n[dry-run] 未注册。真正注册需：python -m vinf.ops register --auth " + AUTH_REGISTER)
        return EXIT_SKIP
    allowed = None
    if auth in AUTH_REGISTER_SCOPED:
        allowed = set(AUTH_REGISTER_SCOPED[auth])
    elif auth not in ({AUTH_REGISTER} | AUTH_REGISTER_EXTRA):
        print("[register] 授权词不匹配，拒绝注册。")
        return EXIT_ERROR
    todo = [(n, c, t, nb, p) for n, c, t, nb, p, _ in cmds
            if allowed is None or n in allowed]
    if allowed is not None and not todo:
        print(f"[register] 授权词 {auth} 只允许: {sorted(allowed)}，与待注册任务无交集。")
        return EXIT_ERROR
    for name, c, tmo, note, post in todo:
        r = subprocess.run(c, shell=True, capture_output=True)
        out = (r.stdout or b"").decode("gbk", errors="replace").strip()
        err = (r.stderr or b"").decode("gbk", errors="replace").strip()
        print(f"[register] {name}: rc={r.returncode} {out}{err}")
        if r.returncode != 0:
            return EXIT_ERROR
        if post:
            r2 = subprocess.run(post, shell=True, capture_output=True)
            out2 = (r2.stdout or b"").decode("gbk", errors="replace").strip()
            err2 = (r2.stderr or b"").decode("gbk", errors="replace").strip()
            print(f"[register] {name} etl: rc={r2.returncode} {out2}{err2}")
            if r2.returncode != 0:
                return EXIT_ERROR
    return EXIT_OK
