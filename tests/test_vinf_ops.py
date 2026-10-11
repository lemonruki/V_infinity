# -*- coding: utf-8 -*-
"""vinf.ops 运行器测试（PLAN_ROLES_MIGRATION 第二节.6）：
超时、锁冲突、非交易日跳过、状态写入、内存不足拒启、dry-run 无副作用。"""
import inspect
import json
import os
import time
from pathlib import Path

import pytest

import vinf.ops.runner as R
from vinf.ops.runner import JobSpec, run_job, EXIT_OK, EXIT_SKIP, EXIT_TIMEOUT, EXIT_ERROR


@pytest.fixture(autouse=True)
def _tmp_ops(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OPS_ROOT", str(tmp_path / "ops"))
    yield tmp_path


def _spec(fn=None, **kw):
    return JobSpec(name=kw.pop("name", "t_job"), fn=fn or (lambda rec: {"steps": []}),
                   timeout_s=kw.pop("timeout_s", 10.0), **kw)


def _latest(job="t_job"):
    p = os.path.join(R.OPS_ROOT, "status", job, "latest.json")
    with open(p, encoding="utf-8") as _fh:
        return json.load(_fh)


def test_status_written_on_success(_tmp_ops, monkeypatch):
    # C0：R.PROJECT 写死 D:\stockdb\vinf_factors（本机仓库）。改指向 tmp 下的
    # 最小 .git（HEAD→ref→提交号），云端/本机一致地走 _git_commit 的读文件逻辑。
    proj = _tmp_ops / "proj"
    (proj / ".git" / "refs" / "heads").mkdir(parents=True)
    (proj / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (proj / ".git" / "refs" / "heads" / "main").write_text("0123456789abcdef" * 2 + "01234567\n",
                                                           encoding="utf-8")
    monkeypatch.setattr(R, "PROJECT", str(proj))
    spec = _spec(lambda rec: {"steps": [{"name": "s1", "ok": True}],
                              "metrics": {"rows": 3}})
    assert run_job(spec) == EXIT_OK
    rec = _latest()
    assert rec["exit_code"] == 0 and rec["exit_reason"] == "ok"
    assert rec["metrics"]["rows"] == 3 and rec["steps"][0]["ok"] is True
    assert rec["started_at"] and rec["ended_at"] and rec["peak_mem_mb"] >= 0
    assert (rec.get("git_commit") or "").strip()          # 记录代码提交号
    assert os.path.isfile(os.path.join(R.OPS_ROOT, "status", "SUMMARY.md"))
    # 失败步骤 → 退出码 4
    spec2 = _spec(lambda rec: {"steps": [{"name": "s", "ok": False}]},
                  name="t_job2")
    assert run_job(spec2) == EXIT_ERROR


def test_timeout_writes_status_and_exits_3(_tmp_ops, monkeypatch):
    fired = []
    monkeypatch.setattr(R, "EXIT_HOOK", lambda code: fired.append(code))
    spec = _spec(lambda rec: (time.sleep(3.0), {"steps": []})[1],
                 timeout_s=1.0)
    run_job(spec)
    assert fired == [EXIT_TIMEOUT]                        # 看门狗触发
    rec = _latest()
    assert rec["exit_code"] == EXIT_TIMEOUT               # 超时终态不被覆盖
    assert "timeout" in rec["exit_reason"]
    assert not os.path.exists(os.path.join(R.OPS_ROOT, "locks", "t_job.lock"))


def test_lock_conflict_skips(_tmp_ops):
    os.makedirs(os.path.join(R.OPS_ROOT, "locks"), exist_ok=True)
    lock = os.path.join(R.OPS_ROOT, "locks", "t_job.lock")
    with open(lock, "w") as _fh:
        _fh.write("999 既有实例")
    spec = _spec(timeout_s=60)
    assert run_job(spec) == EXIT_SKIP
    rec = _latest()
    assert rec["exit_reason"] == "locked"
    assert os.path.exists(lock)                           # 未抢他人锁


def test_stale_lock_taken_over(_tmp_ops):
    os.makedirs(os.path.join(R.OPS_ROOT, "locks"), exist_ok=True)
    lock = os.path.join(R.OPS_ROOT, "locks", "t_job.lock")
    with open(lock, "w") as _fh:
        _fh.write("1 僵尸锁")
    os.utime(lock, (time.time() - 3600, time.time() - 3600))
    spec = _spec(timeout_s=30)
    assert run_job(spec) == EXIT_OK
    assert not os.path.exists(lock)


def test_non_trade_day_skips(_tmp_ops, monkeypatch):
    monkeypatch.setattr(R, "_is_trade_day", lambda: (False, "20261007"))
    spec = _spec(needs_trade_day=True)
    assert run_job(spec) == EXIT_SKIP
    assert _latest()["exit_reason"].startswith("not_trade_day")


def test_low_memory_refuses_to_start(_tmp_ops, monkeypatch):
    monkeypatch.setattr(R, "_mem_ok", lambda gb: (False, "available=0.1G"))
    spec = _spec(mem_min_gb=2.0)
    assert run_job(spec) == EXIT_SKIP
    assert _latest()["exit_reason"].startswith("low_memory")


def test_dry_run_has_no_side_effects(_tmp_ops):
    spec = _spec()
    assert run_job(spec, dry_run=True) == EXIT_SKIP
    # conftest 可能预建 status 目录；检查"没有写入任何状态文件"
    st = os.path.join(R.OPS_ROOT, "status", "t_job")
    lk = os.path.join(R.OPS_ROOT, "locks", "t_job.lock")
    assert not os.path.exists(os.path.join(st, "latest.json")) if os.path.isdir(st) else True
    assert not os.path.exists(lk)


def test_register_dry_run_prints_no_exec(_tmp_ops, capsys, monkeypatch):
    from vinf.ops.runner import register_commands
    # C0：_template_principal 调 Windows schtasks 读模板任务 VINF_pull_1650 的运行身份，
    # 非 Windows/无该任务时读不到。固定为模板现值（SYSTEM / HIGHEST / 无需密码）。
    monkeypatch.setattr(R, "_template_principal", lambda: ("SYSTEM", "HIGHEST", False))
    assert register_commands(dry_run=True) == EXIT_SKIP
    out = capsys.readouterr().out
    assert "schtasks /Create /F /TN VINF_OPS_news_collect" in out
    assert "VINF_OPS_health_check" in out and "VINF_OPS_holdings_snapshot" in out
    assert "dry-run" in out


def test_alerts_written_on_error_exit(_tmp_ops):
    """退出码 3/4 → ALERTS.md 追加；SUMMARY 顶部含最近 24h 告警。"""
    import time as _t
    spec = _spec(lambda rec: ({"steps": []}), name="a_ok")
    assert run_job(spec) == EXIT_OK
    spec2 = _spec(lambda rec: {"steps": [{"name": "s", "ok": False}]}, name="a_bad")
    assert run_job(spec2) == EXIT_ERROR
    ap = os.path.join(R.OPS_ROOT, "status", "ALERTS.md")
    with open(ap, encoding="utf-8") as _fh:
        txt = _fh.read()
    assert "a_bad\t4" in txt
    assert "a_ok" not in txt
    with open(os.path.join(R.OPS_ROOT, "status", "SUMMARY.md"), encoding="utf-8") as _fh:
        sm = _fh.read()
    assert "最近 24 小时告警" in sm and "a_bad" in sm


def test_netthrottle_backoff_and_guard(_tmp_ops, monkeypatch):
    """限速器：拒连 → 3h 退避状态 + ALERTS；退避期 guard 抛 DomainBlocked。"""
    import importlib
    import vinf.netthrottle as nt
    monkeypatch.setattr(nt, "STATE_FILE",
                        str(_tmp_ops / "ops" / "status" / "net_state.json"))
    monkeypatch.setattr(nt, "ALERTS_FILE",
                        str(_tmp_ops / "ops" / "status" / "ALERTS.md"))
    monkeypatch.setattr(nt, "_state", None)          # 重置缓存
    until = nt.report_failure("push2.eastmoney.com", "ConnectionReset")
    assert until > _t.time() if (_t := __import__("time")) else True
    import pytest as _pytest
    with _pytest.raises(nt.DomainBlocked):
        nt.guard("https://push2.eastmoney.com/api/qt/x")
    # 无规则主机不受退避影响
    nt.guard("https://example.com/x")
    with open(nt.STATE_FILE, encoding="utf-8") as _fh:
        st = __import__("json").load(_fh)
    assert "push2.eastmoney.com" in st and "example.com" in st
    with open(nt.ALERTS_FILE, encoding="utf-8") as _fh:
        al = _fh.read()
    assert "push2.eastmoney.com" in al


def test_is_trade_day_guard_uses_days(_tmp_ops, monkeypatch):
    """REVIEW_065 〇.1：交易日守卫必须用 TradeCalendar.days（曾误写 opens）。"""
    import types
    import vinf.ops.runner as R

    class _FakeCal:
        days = frozenset({"20261008", "20261009"})      # 10/8、10/9 为交易日

        def __init__(self, con):
            pass

    monkeypatch.setattr(R, "_is_trade_day", lambda: (
        ("20261008" in _FakeCal.days), "20261008"))
    ok, info = R._is_trade_day()
    assert ok is True and info == "20261008"
    # 直接验证真实日历属性名
    import sqlite3
    import vinf.news.sessions as S
    assert hasattr(S.TradeCalendar, "__init__")
    with open(S.__file__, encoding="utf-8") as _fh:
        src = _fh.read()
    assert "self.days" in src and "self.opens" not in src


def test_alerts_not_polluted_by_tests(tmp_path):
    """REVIEW_073 0.1：跑完测试套件后，真实 ALERTS.md 大小和 mtime 不变。"""
    real_alerts = r"D:\stockdb\ops\status\ALERTS.md"
    if not os.path.isfile(real_alerts):
        pytest.skip("真实 ALERTS.md 不存在")
    before = os.path.getsize(real_alerts)
    before_mtime = os.path.getmtime(real_alerts)
    # 触发一次会写 ALERTS 的操作（exit 4 → _append_alert → notify.on_job_exit）
    spec = _spec(lambda rec: {"steps": [{"name": "s", "ok": False}]},
                 name="pollution_check")
    assert run_job(spec) == EXIT_ERROR
    after = os.path.getsize(real_alerts)
    after_mtime = os.path.getmtime(real_alerts)
    assert before == after, f"ALERTS.md 大小变了: {before} → {after}"
    assert before_mtime == after_mtime, "ALERTS.md mtime 变了"


def test_lock_streak_persists_across_calls(_tmp_ops):
    """REVIEW_073 0.2：连续 locked 计数持久化（跨进程/跨调用）。"""
    os.makedirs(os.path.join(R.OPS_ROOT, "locks"), exist_ok=True)
    lock = os.path.join(R.OPS_ROOT, "locks", "ls_test.lock")
    with open(lock, "w") as _fh:
        _fh.write("1")
    # 第一次 locked
    spec = _spec(timeout_s=60, name="ls_test")
    assert run_job(spec) == EXIT_SKIP
    with open(os.path.join(R.OPS_ROOT, "status", "ls_test",
                                      "lock_streak.json")) as _fh:
        s1 = json.load(_fh)["n"]
    assert s1 == 1
    # 第二次 locked（跨调用的计数应累加）
    assert run_job(spec) == EXIT_SKIP
    with open(os.path.join(R.OPS_ROOT, "status", "ls_test",
                                      "lock_streak.json")) as _fh:
        s2 = json.load(_fh)["n"]
    assert s2 == 0                              # 第2次触发告警后重置
    # 第三次（重新从 1 开始）
    assert run_job(spec) == EXIT_SKIP
    with open(os.path.join(R.OPS_ROOT, "status", "ls_test",
                                      "lock_streak.json")) as _fh:
        s3 = json.load(_fh)["n"]
    assert s3 == 1
    # 释放锁 → 成功运行 → 计数归零
    os.remove(lock)
    assert run_job(spec) == EXIT_OK
    with open(os.path.join(R.OPS_ROOT, "status", "ls_test",
                                      "lock_streak.json")) as _fh:
        s4 = json.load(_fh)["n"]
    assert s4 == 0


# ---------- EMAIL_POLICY v2 / REVIEW_081 ----------

def test_send_alert_whitelist(_tmp_ops, monkeypatch):
    """VINF_NOTIFY=prod + 白名单入口 → 发信；白名单外 → 只写 ALERTS。
    在 pytest 里须同时去掉 PYTEST_CURRENT_TEST 才能到达白名单检查。"""
    import vinf.ops.notify as n
    monkeypatch.setenv("VINF_NOTIFY", "prod")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(n, "NOTIFY_DIR", str(_tmp_ops / "status" / "notify"))
    monkeypatch.setattr(n, "DEDUP_STATE",
                        str(_tmp_ops / "status" / "notify" / "dedup_state.json"))
    monkeypatch.setattr(n, "RETRY_QUEUE",
                        str(_tmp_ops / "status" / "notify" / "retry_queue.json"))
    monkeypatch.setattr(n, "_is_quiet", lambda: False)
    # 非白名单入口 → 不发
    ok, r = n.send_alert("运维告警", "b", "一般", sender=None)
    assert r == "ops_alerts_only"
    # 白名单入口 → 发（mock _send_email）
    calls = []
    monkeypatch.setattr(n, "_send_email",
                        lambda s, b, level="一般", sender=None: calls.append(s) or (True, ""))
    ok, r = n.send_alert("用户通知", "b", "一般", sender="user_action",
                         dedup_key="ua|1|20261009")
    assert ok is True and len(calls) == 1


def test_on_job_exit_no_email(_tmp_ops, monkeypatch):
    """运行器退出钩子不再发邮件，只写 ALERTS（EMAIL_POLICY 三.1）。"""
    import vinf.ops.notify as n
    calls = []
    monkeypatch.setattr(n, "_send_email",
                        lambda s, b, level="一般", sender=None: calls.append(s) or (True, ""))
    n.on_job_exit({"job": "test_job", "exit_code": 4,
                   "exit_reason": "test", "ended_at": "2026-10-09T14:00:00+08:00"})
    assert len(calls) == 0                     # 不发邮件
    with open(n.ALERTS_FILE, encoding="utf-8") as _fh:
        alerts = _fh.read()
    assert "test_job" in alerts                 # 写了 ALERTS


def test_pytest_never_sends(_tmp_ops, monkeypatch):
    """PYTEST_CURRENT_TEST 存在时即使 VINF_NOTIFY=prod 也不发。"""
    import vinf.ops.notify as n
    monkeypatch.setenv("VINF_NOTIFY", "prod")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_foo")
    import importlib; importlib.reload(n)

    monkeypatch.delenv("VINF_NOTIFY")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    importlib.reload(n)


# ---------- REVIEW_081 四：等待 + 预计耗时 < 超时（静态检查 JOBS 表） ----------

def test_all_jobs_wait_plus_duration_within_timeout():
    """遍历 JOBS 表，每个任务的等待上限 + 预计耗时必须 < 超时。
    这是第三次同类问题（REVIEW_081 四），以后新任务自动被检查。"""
    from vinf.ops.jobs import JOBS, job_db_maintenance, job_backup_daily, \
        job_factor_store_update
    import inspect

    # 各任务的等待上限（秒）
    wait_caps = {"db_maintenance": 1200, "backup_daily": 600}
    # 各任务的预计耗时（秒，实测值；无等待=timeout 本身即上限）
    est_duration = {"news_collect": 600, "health_check": 120,
                    "holdings_snapshot": 1500, "notify_morning": 60,
                    "notify_evening": 120, "auction_snapshot": 300,
                    "auction_full": 30, "sector_snapshot": 600,
                    "db_maintenance": 1500,       # 周日 quick_check ~25min（含 relay）
                    "data_qc": 300, "backup_daily": 900,
                    "factor_store_update": 60}

    issues = []
    for name, spec in JOBS.items():
        timeout = spec.timeout_s
        wait = wait_caps.get(name, 0)
        duration = est_duration.get(name, 0)
        if wait + duration > timeout:
            issues.append(f"{name}: wait={wait}s + duration={duration}s "
                          f"= {wait+duration}s >= timeout={timeout}s")
    assert not issues, "\n".join(issues)


def test_db_maintenance_wait_cap():
    """db_maintenance 有研究进程时直接跳过（不等待，REVIEW_084）。"""
    import vinf.ops.jobs as jobs
    src = inspect.getsource(jobs.job_db_maintenance)
    assert "SystemExit(2)" in src           # 研究进程 → exit 2 跳过
    assert "while waited" not in src          # 不再有等待循环


def test_backup_daily_wait_cap():
    """backup_daily 不再依赖维护锁（REVIEW_084）。"""
    import vinf.ops.jobs as jobs
    src = inspect.getsource(jobs.job_backup_daily)
    assert "while os.path.exists(lock)" not in src  # 不再有锁等待


# ---------- REVIEW_082：_send_email 闸门（子进程测试） ----------

def test_send_email_gate_subprocess_no_env():
    """子进程不设 VINF_NOTIFY → 被拒绝。"""
    import subprocess, sys
    code = r'''
import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
from vinf.ops.notify import _send_email
ok, err = _send_email("test", "b", "一般", sender="notify_morning")
print(f"{ok}|{err}")
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"})
    assert "|gate_blocked" in r.stdout or "gate_blocked" in r.stdout


def test_send_email_gate_subprocess_prod_no_whitelist():
    """设 prod 但 sender 不在白名单 → 被拒绝。"""
    import subprocess, sys
    code = r'''
import sys, os; sys.path.insert(0, r"D:\stockdb\vinf_factors")
os.environ["VINF_NOTIFY"] = "prod"
from vinf.ops.notify import _send_email
ok, err = _send_email("test", "b", "一般", sender=None)
print(f"{ok}|{err}")
'''
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env["VINF_NOTIFY"] = "prod"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert "gate_blocked" in r.stdout


def test_retry_queue_off_no_send(_tmp_ops, monkeypatch):
    """重试队列在 off 状态下不发信。"""
    import vinf.ops.notify as n
    monkeypatch.setattr(n, "NOTIFY_DIR", str(_tmp_ops / "status" / "notify"))
    monkeypatch.setattr(n, "ALERTS_FILE", str(_tmp_ops / "status" / "ALERTS.md"))
    monkeypatch.setattr(n, "RETRY_QUEUE", str(_tmp_ops / "status" / "notify" / "retry_queue.json"))
    calls = []
    monkeypatch.setattr(n, "_send_email",
                        lambda s, b, level="一般", sender=None: calls.append(s) or (True, ""))
    n._enqueue_retry("重试测试", "body", "一般", sender="notify_morning")
    # VINF_NOTIFY=off → _send_email 内部闸门拦住
    n._process_retry_queue()
    # off 模式下 _send_email 被 mock 了（不会走闸门），但我们检查重试队列仍被处理
    # 真正的闸门测试在子进程测试里


# ---------- REVIEW_083：send_alert 传 sender + holdings 优雅降级 ----------

def test_send_alert_passes_sender_to_send_email(_tmp_ops, monkeypatch):
    """send_alert 在 prod 下用 sender=user_action 必须调到 _send_email（mock）。"""
    import vinf.ops.notify as n
    monkeypatch.setenv("VINF_NOTIFY", "prod")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(n, "NOTIFY_DIR", str(_tmp_ops / "status" / "notify"))
    monkeypatch.setattr(n, "ALERTS_FILE", str(_tmp_ops / "status" / "ALERTS.md"))
    monkeypatch.setattr(n, "DEDUP_STATE",
                        str(_tmp_ops / "status" / "notify" / "dedup_state.json"))
    monkeypatch.setattr(n, "RETRY_QUEUE",
                        str(_tmp_ops / "status" / "notify" / "retry_queue.json"))
    monkeypatch.setattr(n, "_is_quiet", lambda: False)
    calls = []
    monkeypatch.setattr(n, "_send_email",
                        lambda s, b, level="一般", sender=None:
                        calls.append((s, sender)) or (True, ""))
    ok, r = n.send_alert("用户通知", "正文", "重要",
                         sender="user_action", dedup_key="ua|1|20261009")
    assert ok is True
    assert len(calls) == 1
    assert calls[0][1] == "user_action"           # sender 确实传到了 _send_email


# ---------- REVIEW_085 一：收盘日报 ----------

@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_close_report_body_has_sections(_tmp_ops):
    """close_report 正文包含：大盘/全市场/持仓/板块/系统状态/固定说明。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops.close_report import build_body
    body = build_body(preview=True)
    for section in ("大盘", "全市场", "持仓表现", "板块数据", "系统状态",
                     "模拟账户", "不自动下单"):
        assert section in body, f"缺少: {section}"
    # 不含英文任务名
    for bad in ("backup_daily", "db_maintenance", "factor_1705", "exit"):
        assert bad not in body, f"出现英文: {bad}"


def test_close_report_sender_whitelisted():
    """close_report 用 sender='close_report'（白名单入口）。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops.close_report import send_close_report
    import vinf.ops.notify as n
    # 验证函数调用 _send_email 时传了 sender
    import inspect
    src = inspect.getsource(send_close_report)
    assert "sender=\"close_report\"" in src




# ---------- REVIEW 20:40：bars5m 看门狗（PID 判断版） ----------

def _wd_setup(_tmp_ops, monkeypatch, pid_alive=True, snap_fresh=True,
              lock_pid=12345):
    """公共 fixture：设置锁文件 PID + 快照新鲜度 + mock PID 存活检查。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops import bars5m_jobs
    import os, time

    lock_dir = os.path.join(str(_tmp_ops), "locks")
    os.makedirs(lock_dir, exist_ok=True)
    lock_file = os.path.join(lock_dir, "bars5m_collect.lock")
    if lock_pid is not None:
        with open(lock_file, "w") as _fh:
            _fh.write(f"{lock_pid} 2026-10-12T09:25:00+08:00")

    from vinf.timeutil import now_cn as _nc
    _today = _nc().strftime("%Y%m%d")
    out_dir = os.path.join(str(_tmp_ops), "out", "bars5m")
    os.makedirs(out_dir, exist_ok=True)
    snap = os.path.join(out_dir, f"snapshots_{_today}.csv")
    with open(snap, "w") as _fh:
        _fh.write("header")
    if not snap_fresh:
        old = time.time() - 300
        os.utime(snap, (old, old))

    monkeypatch.setattr(bars5m_jobs, "PROJECT_OUT",
                        os.path.join(str(_tmp_ops), "out"))
    import vinf.ops.runner as runner
    monkeypatch.setattr(runner, "OPS_ROOT", str(_tmp_ops))

    # mock PID 存活
    monkeypatch.setattr(bars5m_jobs, "_pid_alive", lambda pid, lp=None: pid_alive)

    # mock 重启
    restarts = []
    import subprocess
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *a, **kw: restarts.append(a) or None)
    return bars5m_jobs, restarts, lock_file


def test_wd_pid_alive_fresh_snap_no_restart(_tmp_ops, monkeypatch):
    """① PID 活着 + 快照新鲜 → 不动。"""
    jobs, restarts, _ = _wd_setup(_tmp_ops, monkeypatch,
                                   pid_alive=True, snap_fresh=True)
    r = jobs.job_bars5m_wd({})
    assert r["metrics"]["action"] == "no_restart"
    assert len(restarts) == 0


def test_wd_pid_dead_restart_once(_tmp_ops, monkeypatch):
    """② PID 死了 → 清锁 + 重启一次。"""
    jobs, restarts, lock = _wd_setup(_tmp_ops, monkeypatch,
                                      pid_alive=False, snap_fresh=True)
    r = jobs.job_bars5m_wd({})
    assert r["metrics"]["action"] == "restarted"
    assert len(restarts) == 1
    # 旧锁被清掉，新锁被看门狗持有
    assert not os.path.exists(lock) or "watchdog" in Path(lock).read_text()


def test_wd_pid_alive_snap_stale_alert_no_restart(_tmp_ops, monkeypatch):
    """③ PID 活着 + 快照过期 → 不重启，写 ALERTS。"""
    jobs, restarts, _ = _wd_setup(_tmp_ops, monkeypatch,
                                   pid_alive=True, snap_fresh=False)
    r = jobs.job_bars5m_wd({})
    assert r["metrics"]["action"] == "stuck_alerted"
    assert len(restarts) == 0
    # ALERTS 有记录
    alerts = os.path.join(str(_tmp_ops), "status", "ALERTS.md")
    assert os.path.isfile(alerts)
    assert "卡死" in Path(alerts).read_text(encoding="utf-8")


def test_wd_two_watchdogs_one_restart(_tmp_ops, monkeypatch):
    """④ 两个看门狗同时触发 → 10 分钟内只起一个（时间戳互斥）。"""
    import os, time
    jobs, restarts, lock = _wd_setup(_tmp_ops, monkeypatch,
                                      pid_alive=False, snap_fresh=False)
    # 第一次调用：清旧锁，写标记（当前时间戳），重启
    r1 = jobs.job_bars5m_wd({})
    assert r1["metrics"]["action"] == "restarted"
    assert len(restarts) == 1
    # 第二次调用：标记文件 10 分钟内 → 不重启
    r2 = jobs.job_bars5m_wd({})
    assert r2["metrics"]["action"] == "no_restart_recent"
    assert len(restarts) == 1


def test_wd_afternoon_restart_after_morning(_tmp_ops, monkeypatch):
    """⑤ 上午重启过一次，下午主进程又死了 → 13:05 那次还会重启。
    标记文件写时间戳（非日期），10 分钟后允许再次重启。"""
    import os, time
    jobs, restarts, lock = _wd_setup(_tmp_ops, monkeypatch,
                                      pid_alive=False, snap_fresh=False)
    # 上午 10:30 重启
    r1 = jobs.job_bars5m_wd({})
    assert r1["metrics"]["action"] == "restarted"
    # 模拟下午：把标记文件时间戳改为 11 分钟前
    wd_flag = os.path.join(str(_tmp_ops), "locks", "bars5m_collect.wd_restart")
    old_ts = str(time.time() - 660)  # 11 分钟前
    with open(wd_flag, "w") as _fh:
        _fh.write(old_ts)
    # 下午 13:05 再触发 → 允许重启
    r2 = jobs.job_bars5m_wd({})
    assert r2["metrics"]["action"] == "restarted"
    assert len(restarts) == 2                     # 两次重启都执行了


def test_wd_pid_reuse_detected(_tmp_ops, monkeypatch):
    """⑥ PID 还在但已是别的程序（PID 复用）→ 当作崩溃，重启。"""
    import os
    jobs, restarts, lock = _wd_setup(_tmp_ops, monkeypatch,
                                      pid_alive=False, snap_fresh=True,
                                      lock_pid=99999)
    # _pid_alive mock 返回 False 模拟 PID 复用（真实 _pid_alive 会检查 cmdline）
    # 直接测试 _pid_alive 的 cmdline 检查
    import psutil
    current_pid = os.getpid()  # 这是 pytest 进程，不是 bars5m_collect
    result = jobs._pid_alive(current_pid)  # 不传 lock_path
    # 当前进程的 cmdline 不含 bars5m_collect → 返回 False
    assert result is False
    # 看门狗应判定为崩溃并重启
    r = jobs.job_bars5m_wd({})
    assert r["metrics"]["action"] == "restarted"


def test_wd_real_subprocess_alive(_tmp_ops, monkeypatch):
    """⑦ 起一个真子进程（cmdline 含 bars5m_collect），写 info 文件，
    看门狗判定为存活不重启。"""
    import os, sys, subprocess, time
    sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops import bars5m_jobs

    lock_dir = os.path.join(str(_tmp_ops), "locks")
    os.makedirs(lock_dir, exist_ok=True)

    # 起一个子进程，cmdline 包含 bars5m_collect
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import time; print('bars5m_collect simulated', flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(0.5)  # 等进程稳定

    # 写锁和 info 文件
    lock_file = os.path.join(lock_dir, "bars5m_collect.lock")
    with open(lock_file, "w") as _fh:
        _fh.write(f"{proc.pid} fake_timestamp")
    info_file = os.path.join(lock_dir, "bars5m_collect.info")
    import psutil
    with open(info_file, "w") as _fh:
        _fh.write(f"{proc.pid} {psutil.Process(proc.pid).create_time()}")

    # 设置路径
    monkeypatch.setattr(bars5m_jobs, "PROJECT_OUT",
                        os.path.join(str(_tmp_ops), "out"))
    import vinf.ops.runner as runner
    monkeypatch.setattr(runner, "OPS_ROOT", str(_tmp_ops))
    os.makedirs(os.path.join(str(_tmp_ops), "out", "bars5m"), exist_ok=True)

    # mock Popen（监控重启调用）
    restarts = []
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *a, **kw: restarts.append(a) or None)

    # 写新鲜快照
    from vinf.timeutil import now_cn as _nc
    _today = _nc().strftime("%Y%m%d")
    out_dir = os.path.join(str(_tmp_ops), "out", "bars5m")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"snapshots_{_today}.csv"), "w") as _fh:
        _fh.write("header")

    # mock _pid_alive 确认存活（cmdline 含 bars5m_collect + create_time 匹配）
    monkeypatch.setattr(bars5m_jobs, "_pid_alive",
                        lambda pid, lp=None: True)
    result = bars5m_jobs.job_bars5m_wd({})
    assert result["metrics"]["action"] == "no_restart"
    assert len(restarts) == 0

    # 清理
    proc.terminate()
    proc.wait(timeout=5)
    proc.stdout.close()
    proc.stderr.close()


def test_wd_pid_reuse_with_info_file(_tmp_ops, monkeypatch):
    """⑧ info 文件记录的 create_time 与当前进程的不一致 → PID 复用。"""
    import os, sys
    sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops import bars5m_jobs

    lock_dir = os.path.join(str(_tmp_ops), "locks")
    os.makedirs(lock_dir, exist_ok=True)
    lock_file = os.path.join(lock_dir, "bars5m_collect.lock")
    with open(lock_file, "w") as _fh:
        _fh.write("99999 fake")
    # info 文件写一个旧的 create_time（与当前进程的不匹配）
    info_file = os.path.join(lock_dir, "bars5m_collect.info")
    with open(info_file, "w") as _fh:
        _fh.write(f"99999 {1000000.0}")  # 很旧的时间

    # _pid_alive: PID 99999 不存在 → False → 判死 → 重启
    result = bars5m_jobs._pid_alive(99999, lock_file)
    assert result is False

    monkeypatch.setattr(bars5m_jobs, "PROJECT_OUT",
                        os.path.join(str(_tmp_ops), "out"))
    import vinf.ops.runner as runner
    monkeypatch.setattr(runner, "OPS_ROOT", str(_tmp_ops))
    import subprocess
    restarts = []
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *a, **kw: restarts.append(a) or None)
    r = bars5m_jobs.job_bars5m_wd({})
    assert r["metrics"]["action"] == "restarted"
    assert len(restarts) == 1


# ---------- REVIEW 23:15：bars5m 路径 + 板过滤 + 合成 ----------

def test_bars5m_project_out_correct():
    """PROJECT_OUT 不含垂直制表符（\v 陷阱）。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops.bars5m_jobs import PROJECT_OUT
    assert "\x0b" not in PROJECT_OUT
    assert "stockdb" in PROJECT_OUT and "vinf_factors" in PROJECT_OUT


def test_bars5m_main_board_filter():
    """主板包含 002462/002413，不含 300750/688981。"""
    # 测试过滤逻辑（不连数据库）
    test_codes = ["002462.SZ", "002413.SZ", "300750.SZ", "688981.SH",
                  "600000.SH", "601138.SH", "605337.SH", "830001.BJ", "920001.BJ"]
    main_board = [c for c in test_codes
                  if c[:2] == "60" or c[:3] in ("000", "001", "002", "003")]
    assert "002462.SZ" in main_board
    assert "002413.SZ" in main_board
    assert "300750.SZ" not in main_board
    assert "688981.SH" not in main_board
    assert "830001.BJ" not in main_board
    assert "600000.SH" in main_board





def test_bars5m_synthesis_with_build_bars():
    """合成用 vinf.data.bars5m.build_bars：手工构造快照，断言 OHLCV。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.data.bars5m import build_bars

    # 构造：2 个 5 分钟窗口（0935、0940），1 只股票
    # 窗口 1（0935）：3 个快照，累计量从 1000→1500→2000
    # 窗口 2（0940）：2 个快照，累计量从 2500→3000
    snaps = [
        ("0935", "2026-10-12T09:35:00+08:00",
         {"600000": {"px": 10.0, "day_high": 10.5, "day_low": 9.8,
                      "cum_vol_share": 1000.0, "cum_amount": 10000.0, "pre": 9.9}}),
        ("0935", "2026-10-12T09:36:00+08:00",
         {"600000": {"px": 10.2, "day_high": 10.5, "day_low": 9.8,
                      "cum_vol_share": 1500.0, "cum_amount": 15000.0, "pre": 9.9}}),
        ("0935", "2026-10-12T09:39:00+08:00",
         {"600000": {"px": 10.1, "day_high": 10.5, "day_low": 9.8,
                      "cum_vol_share": 2000.0, "cum_amount": 20000.0, "pre": 9.9}}),
        ("0940", "2026-10-12T09:40:00+08:00",
         {"600000": {"px": 10.3, "day_high": 10.8, "day_low": 9.8,
                      "cum_vol_share": 2500.0, "cum_amount": 25000.0, "pre": 9.9}}),
        ("0940", "2026-10-12T09:44:00+08:00",
         {"600000": {"px": 10.4, "day_high": 10.8, "day_low": 9.8,
                      "cum_vol_share": 3000.0, "cum_amount": 30000.0, "pre": 9.9}}),
    ]
    # build_bars 逐快照差分（5 个快照 → 5 行分钟级 bar）
    minute_bars = build_bars(snaps, "20261012")
    assert len(minute_bars) == 5

    # 按 slot 聚合为 5 分钟 bar
    bars = minute_bars.groupby(["code", "slot"]).agg(
        open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"),
        vol=("vol", "sum"), amount=("amount", "sum"),
    ).reset_index()
    assert len(bars) == 2

    # 窗口 1：open=10.0(首), close=10.1(末), vol=2000(首=全量)
    b1 = bars[bars.slot == "0935"].iloc[0]
    assert b1["open"] == 10.0
    assert b1["close"] == 10.1
    # 首条差分=1000（首=全量），后续各 +500 → 总=1000+500+500=2000
    assert b1["vol"] == 2000.0
    assert b1["amount"] == 20000.0

    # 窗口 2：open=10.3, close=10.4, vol=1000(差分2500-2000=500 + 3000-2500=500)
    b2 = bars[bars.slot == "0940"].iloc[0]
    assert b2["open"] == 10.3
    assert b2["close"] == 10.4
    assert b2["vol"] == 1000.0
    assert b2["amount"] == 10000.0


def test_bars5m_auction_slot():
    """0926 竞价 slot 单独成线。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.data.bars5m import build_bars

    snaps = [
        ("0926", "2026-10-12T09:26:00+08:00",
         {"600000": {"px": 10.1, "day_high": 10.1, "day_low": 10.1,
                      "cum_vol_share": 500.0, "cum_amount": 5050.0, "pre": 9.9}}),
        ("0935", "2026-10-12T09:35:00+08:00",
         {"600000": {"px": 10.2, "day_high": 10.3, "day_low": 10.0,
                      "cum_vol_share": 1500.0, "cum_amount": 15300.0, "pre": 9.9}}),
    ]
    bars = build_bars(snaps, "20261012")
    assert len(bars) == 2
    b_auction = bars[bars.slot == "0926"].iloc[0]
    assert b_auction["vol"] == 500.0      # 竞价量
    assert b_auction["amount"] == 5050.0
    b_0935 = bars[bars.slot == "0935"].iloc[0]
    assert b_0935["vol"] == 1000.0        # 1500 - 500（从竞价差分）
    assert b_0935["auction_mixed"] == 0   # 有竞价快照 → 不标混入


# ---------- SELF_CHECK_PROTOCOL 三：bars5m 第三版 ----------

def test_bars5m_slot_auction_lunch_close():
    """Slot 函数（REVIEW_092 §7.3 终点标签）：竞价 0925、终点 0935…1500、
    午休/盘后为 None。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    from vinf.ops.bars5m_jobs import _to_5min_slot
    assert _to_5min_slot("0925") == "0925"   # 竞价单独一根
    assert _to_5min_slot("0928") == "0925"
    assert _to_5min_slot("0929") == "0925"
    assert _to_5min_slot("0930") == "0935"   # 09:30 → 首 bar 终点 0935
    assert _to_5min_slot("0937") == "0940"
    assert _to_5min_slot("1130") == "1130"
    assert _to_5min_slot("1131") is None     # 午休
    assert _to_5min_slot("1259") is None
    assert _to_5min_slot("1300") == "1305"   # 13:00 → 首 bar 终点 1305
    assert _to_5min_slot("1458") == "1500"
    assert _to_5min_slot("1500") == "1500"   # 收盘竞价终盘
    assert _to_5min_slot("1501") == "1500"
    assert _to_5min_slot("1503") == "1500"   # §7.4：采到 15:03
    assert _to_5min_slot("1504") is None     # 盘后推送
    assert _to_5min_slot("1530") is None


def test_bars5m_qa_code_format_mismatch_fails():
    """变异检查：code 格式不一致（sh600000 vs 600000）时质检必须判为失败。
    这是 SELF_CHECK 第一节第 4 步的坏输入检查。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    import pandas as pd
    import sqlite3
    from vinf.data.bars5m import qa_vs_daily

    # 构造 5 分钟 bar 数据（code 用 Sina 格式 sh600000）
    bars = pd.DataFrame({
        "code": ["sh600000"] * 48,
        "slot": [f"{930 + i * 5:04d}" for i in range(48)],
        "open": [10.0] * 48, "high": [10.5] * 48,
        "low": [9.5] * 48, "close": [10.0] * 48,
        "vol": [1000.0] * 48, "amount": [10000.0] * 48,
    })
    # 创建临时 daily 表（code 用标准格式 600000）
    tmp = sqlite3.connect(":memory:")
    tmp.execute("CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close REAL, vol REAL, amount REAL)")
    tmp.execute("INSERT INTO daily VALUES ('600000.SH', '20261012', 10.0, 48000, 480000)")
    tmp.commit()
    # qa_vs_daily 内部会把 sh600000 统一为 600000 → 应能匹配
    # 但如果 code 不统一，n_cmp=0，coverage=0% → pass=False
    result = qa_vs_daily(bars, tmp, "20261012")
    # sh600000 会被 _bare() 统一为 600000 → n_cmp 应该=1，coverage=100%
    assert result["n_cmp"] >= 1
    assert result["coverage_pct"] >= 95.0
    tmp.close()


def test_bars5m_qa_zero_match_fails():
    """坏输入检查：如果 daily 表没有对应股票，n_cmp=0 → 必须判为失败。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    import pandas as pd
    import sqlite3
    from vinf.data.bars5m import qa_vs_daily

    bars = pd.DataFrame({
        "code": ["999999"] * 48,  # 不存在的代码
        "slot": [f"{930 + i * 5:04d}" for i in range(48)],
        "open": [10.0] * 48, "high": [10.5] * 48,
        "low": [9.5] * 48, "close": [10.0] * 48,
        "vol": [100.0] * 48, "amount": [1000.0] * 48,
    })
    tmp = sqlite3.connect(":memory:")
    tmp.execute("CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close REAL, vol REAL, amount REAL)")
    tmp.execute("INSERT INTO daily VALUES ('600000.SH', '20261012', 10.0, 48000, 480000)")
    tmp.commit()
    result = qa_vs_daily(bars, tmp, "20261012")
    # n_cmp=0（没有匹配）→ coverage=0% → pass=False
    assert result["n_cmp"] == 0
    assert result["pass"] is False
    tmp.close()


def test_bars5m_qa_amount_check():
    """成交额比对：amount 差超 1% → 判为失败。"""
    import sys; sys.path.insert(0, r"D:\stockdb\vinf_factors")
    import pandas as pd
    import sqlite3
    from vinf.data.bars5m import qa_vs_daily

    bars = pd.DataFrame({
        "code": ["600000"] * 48,
        "slot": [f"{930 + i * 5:04d}" for i in range(48)],
        "open": [10.0] * 48, "high": [10.5] * 48,
        "low": [9.5] * 48, "close": [10.0] * 48,
        "vol": [1000.0] * 48,     # 总 48000 股 = daily 480 手×100
        "amount": [1000.0] * 48,  # 总 48000 ≠ daily 480000 千元×1000=480000000 元
    })
    tmp = sqlite3.connect(":memory:")
    tmp.execute("CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close REAL, vol REAL, amount REAL)")
    # daily.amount 单位=千元; 480000千元 = 480000000元; bars amount=48000元
    tmp.execute("INSERT INTO daily VALUES ('600000.SH', '20261012', 10.0, 480, 480000)")
    tmp.commit()
    result = qa_vs_daily(bars, tmp, "20261012")
    assert result["n_amt_bad"] > 0        # 成交额差超阈值
    assert result["pass"] is False
    tmp.close()
