# -*- coding: utf-8 -*-
"""c2 管线包装任务测试（对抗审查 20261010 要求补齐：P0 类错误必须被测试拦截）。

重点：_pipeline_job 必须真实**调用**（mock 子进程），不能只 import——
首版正是只 import 未调用，漏掉 import time 的 NameError。"""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.ops import jobs as J


def _fake_popen(returncode):
    """返回一个假的 subprocess.Popen：记录调用参数，wait 立即返回指定退出码。
    R3 改版后 _pipeline_job 用 Popen + wait(timeout)，不再用 subprocess.run。"""
    calls = []

    def Popen(cmd, cwd=None, stdout=None, stderr=None):
        calls.append(dict(cmd=cmd, cwd=cwd))
        return types.SimpleNamespace(
            pid=424242,
            wait=lambda timeout=None: None,
            returncode=returncode)

    return Popen, calls


def _run_job(monkeypatch, tmp_path, name, returncode):
    logp = tmp_path / f"{name}.log"
    monkeypatch.setitem(J._PIPELINE_LOGS, name, str(logp))
    popen, calls = _fake_popen(returncode)
    monkeypatch.setattr(J.subprocess, "Popen", popen)
    out = J._pipeline_job({}, name)
    return out, calls, logp


class TestPipelineJob:
    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="未知管线任务名"):
            J._pipeline_job({}, "no_such_job")

    def test_exit0_ok(self, monkeypatch, tmp_path):
        out, calls, logp = _run_job(monkeypatch, tmp_path, "pull_1650", 0)
        assert out["steps"][0]["ok"] is True
        assert out["metrics"]["exit_code"] == 0
        assert out["metrics"]["gate"] == "ok"
        # 命令结构：.venv 解释器 + -X utf8 + 引擎脚本 + 参数
        cmd = calls[0]["cmd"]
        assert cmd[1:3] == ["-X", "utf8"]
        assert cmd[3].endswith("gpt398_master_pull_v6r11d.py")
        assert "--source" in cmd and "official" in cmd
        assert calls[0]["cwd"] == r"D:\stockdb"
        # 日志带运行头
        head = logp.read_text(encoding="utf-8").splitlines()[1]
        assert head.startswith("===== pull_1650 run")

    def test_pull_exit4_fresh_daily_ok(self, monkeypatch, tmp_path):
        """pull exit4 + 日频四表新鲜（交易日）→ 成功（审查方 07:00）。"""
        monkeypatch.setattr(J, "_pull_exit4_gate",
                            lambda: (True, "budget_truncated_daily_fresh@20261009"))
        out, _, _ = _run_job(monkeypatch, tmp_path, "pull_1650", 4)
        assert out["steps"][0]["ok"] is True
        assert "daily_fresh" in out["steps"][0]["note"]

    def test_pull_exit4_stale_daily_trade_day_fails(self, monkeypatch, tmp_path):
        """pull exit4 + 日频陈旧 + 交易日 → 失败（审查方 07:00）。"""
        monkeypatch.setattr(J, "_pull_exit4_gate",
                            lambda: (False, "budget_truncated_daily_STALE"))
        out, _, _ = _run_job(monkeypatch, tmp_path, "pull_1650", 4)
        assert out["steps"][0]["ok"] is False
        assert "STALE" in out["steps"][0]["note"]

    def test_pull_exit4_nontradeday_ok(self, monkeypatch, tmp_path):
        """pull exit4 + 非交易日 → 只看月刷进度，不作为失败（审查方 07:00）。"""
        monkeypatch.setattr(J, "_pull_exit4_gate",
                            lambda: (True, "budget_truncated_nontradeday"))
        out, _, _ = _run_job(monkeypatch, tmp_path, "pull_1650", 4)
        assert out["steps"][0]["ok"] is True
        assert "nontradeday" in out["steps"][0]["note"]

    def test_factor_exit4_always_fails(self, monkeypatch, tmp_path):
        """factor 的 exit 4 一律失败（可能是真错误——审查方 07:00）。"""
        out, _, _ = _run_job(monkeypatch, tmp_path, "factor_1705", 4)
        assert out["steps"][0]["ok"] is False

    @pytest.mark.needs_db   # C0：实库冒烟（读真实 relay 的 trade_cal 与日频四表），无库跳过
    def test_pull_exit4_gate_live(self):
        """实库冒烟：_pull_exit4_gate 可调用且返回 (bool, str)。"""
        ok, note = J._pull_exit4_gate()
        assert isinstance(ok, bool) and isinstance(note, str) and note
        print(f"live gate: ok={ok} note={note}")

    def test_exit1_fails(self, monkeypatch, tmp_path):
        out, _, _ = _run_job(monkeypatch, tmp_path, "factor_1705", 1)
        assert out["steps"][0]["ok"] is False
        assert out["metrics"]["exit_code"] == 1

    def test_timeout_taskkill_tree(self, monkeypatch, tmp_path):
        """R3：子进程到点超时 → taskkill /T /F 杀整树，步骤失败不孤儿。"""
        import subprocess as _sp
        logp = tmp_path / "pull_kill.log"
        monkeypatch.setitem(J._PIPELINE_LOGS, "pull_1650", str(logp))
        monkeypatch.setitem(J._PIPELINE_TIMEOUTS, "pull_1650", 1)

        state = {"killed": False}

        def _wait(timeout=None):
            if not state["killed"]:
                raise _sp.TimeoutExpired(cmd="fake", timeout=timeout)
            return None                        # 杀完后再 wait 立即返回

        kills = []

        def _tk(cmd, capture_output=None, timeout=None):
            kills.append(cmd)
            state["killed"] = True
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(J.subprocess, "Popen", lambda *a, **k: types.SimpleNamespace(
            pid=991234, wait=_wait, returncode=None))
        monkeypatch.setattr(J.subprocess, "run", _tk)
        out = J._pipeline_job({}, "pull_1650")
        assert out["steps"][0]["ok"] is False
        assert out["metrics"]["killed_tree"] is True
        assert out["metrics"]["timeout_s"] == 1
        # 杀整树命令：taskkill /T /F /PID <pid>
        assert kills and kills[0][:2] == ["taskkill", "/T"]
        assert "/F" in kills[0] and "991234" in kills[0]
        assert "taskkill" in logp.read_text(encoding="utf-8")

    def test_normal_run_never_taskkill(self, monkeypatch, tmp_path):
        """正常完成路径不触发 taskkill。"""
        logp = tmp_path / "pull_ok.log"
        monkeypatch.setitem(J._PIPELINE_LOGS, "pull_1650", str(logp))
        kills = []
        monkeypatch.setattr(J.subprocess, "run",
                            lambda *a, **k: kills.append(a) or types.SimpleNamespace(returncode=0))
        monkeypatch.setattr(J.subprocess, "Popen", lambda *a, **k: types.SimpleNamespace(
            pid=1, wait=lambda timeout=None: None, returncode=0))
        out = J._pipeline_job({}, "pull_1650")
        assert out["steps"][0]["ok"] is True
        assert kills == []

    def test_time_import_present(self):
        """P0 回归钉：模块顶层必须 import time（首版 NameError 的直接成因）。"""
        import ast
        with open(os.path.join(os.path.dirname(J.__file__), "jobs.py"),
                   encoding="utf-8") as _fh:
            src = _fh.read()
        tree = ast.parse(src)
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
        assert "time" in top_imports, "jobs.py 顶层缺少 import time（P0 回归）"


class TestRegistry:
    def test_four_pipeline_jobs_registered(self):
        for n in ("pull_1650", "pull_2040", "factor_1705", "factor_2100"):
            assert n in J.JOBS, n
            spec = J.JOBS[n]
            assert spec.needs_trade_day is False, f"{n} 必须七天运行（v3 ⑥）"

    def test_timeouts(self):
        assert J.JOBS["pull_1650"].timeout_s == 900     # 12min 预算 + 300s 余量
        assert J.JOBS["pull_2040"].timeout_s == 900
        assert J.JOBS["factor_1705"].timeout_s == 2000
        assert J.JOBS["factor_2100"].timeout_s == 2000

    def test_pull_mem_gate_low(self):
        """pull 内存门 0.3GB（周末重载时不静默饿死 stockm 刷新——P2-2）。"""
        assert J.JOBS["pull_1650"].mem_min_gb <= 0.3
