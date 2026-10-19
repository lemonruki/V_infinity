# -*- coding: utf-8 -*-
"""R-20261018-01 第 4 条（补充十三）：测试会话里 protocol 的注册表、日志、试验登记都指向临时目录；写真实目录当场报错。"""
import json
import os
import subprocess
import sys

import _registry_guard as G
from vinf.research import protocol as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_session_paths_redirected():
    tmp = G.STATE["tmp"]
    assert tmp and os.path.isdir(tmp)
    for n in ("RESEARCH_DIR",) + G.FILES:
        v = getattr(P, n)
        assert os.path.abspath(v).startswith(os.path.abspath(tmp)) and not G.is_protected(v), (n, v)
        assert not G.is_protected(tmp)
    assert G.is_protected(G.STATE["real"]["UNSEAL_REGISTRY"])
    assert G.is_protected(os.path.join(ROOT, "out", "research", "unseal_registry.json"))
    assert G.check() == []


def test_write_detection_rules(tmp_path):
    roots = [G._norm(tmp_path / "real")]
    assert G.is_protected(tmp_path / "real" / "unseal_registry.json", roots)
    assert G.is_protected(tmp_path / "real", roots)
    assert not G.is_protected(tmp_path / "realx" / "a.json", roots)              # 前缀相同的别的目录不算
    assert not G.is_protected(3, roots)                                        # 文件描述符
    assert [G.is_write_open(m, 0) for m in ("r", "rb", "w", "a", "r+", "xb")] == [False, False, True, True, True, True]
    assert G.is_write_open(None, os.O_WRONLY) and not G.is_write_open(None, os.O_RDONLY)
    assert G.targets("open", ("p", "r", 0)) == [] and G.targets("open", ("p", "w", 0)) == ["p"]
    assert G.targets("os.rename", ("a", "b", None, None)) == ["a", "b"]           # os.replace 也报 os.rename
    assert G.targets("shutil.copyfile", ("a", "b")) == ["b"] and G.targets("os.remove", ("a", None)) == ["a"]


def test_guard_writes_land_in_session_copy(monkeypatch):
    """没有自己打桩的计次读取：写回落在会话副本上，真实文件不动。"""
    reg = {"entries": [{"id": "RG-TEST-1", "study": "rg_test", "purpose": "holdout_2425", "status": "open", "max_uses": 2, "used": 0,
                        "approved_by": "test", "range": ["20240101", "20251231"]}]}
    before = None
    if os.path.exists(P.UNSEAL_REGISTRY):
        with open(P.UNSEAL_REGISTRY, encoding="utf-8") as fh:
            before = fh.read()
    with open(P.UNSEAL_REGISTRY, "w", encoding="utf-8") as fh:
        json.dump(reg, fh)
    monkeypatch.setattr(P, "_detect_caller", lambda: os.path.abspath(__file__))
    try:
        assert P._check_unseal_registry("rg_test", "holdout_2425", "20240102", "20251231")
        with open(P.UNSEAL_REGISTRY, encoding="utf-8") as fh:
            assert [e["used"] for e in json.load(fh)["entries"] if e["study"] == "rg_test"] == [1]
    finally:
        if before is None:
            os.remove(P.UNSEAL_REGISTRY)
        else:
            with open(P.UNSEAL_REGISTRY, "w", encoding="utf-8") as fh:
                fh.write(before)
    assert G.check() == []


def _run_tmp_test(body, tmp_path):
    """端到端：临时测试文件放在 tests/ 里（用本仓库的 conftest），受保护目录追加 tmp_path/real（不碰真实目录），跑完删掉。"""
    real = tmp_path / "real"
    real.mkdir()
    t = os.path.join(ROOT, "tests", f"test_zz_registry_tmp_{os.getpid()}.py")
    with open(t, "w", encoding="utf-8") as fh:
        fh.write("import os, subprocess, sys\nREAL = %r\n\n%s" % (str(real), body))
    env = dict(os.environ, **{G.ENV_EXTRA: str(real)})
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", t],
                           capture_output=True, text=True, cwd=ROOT, env=env)
    finally:
        os.remove(t)
    return r, real


def test_pytest_stops_on_swallowed_write(tmp_path):
    """被测代码吞掉异常（旧版 _save_registry_entry 的 except: pass）也照样停：写操作当场被拦，测试结束后报出。"""
    r, real = _run_tmp_test(
        "def test_x():\n"
        "    try:\n"
        "        open(os.path.join(REAL, 'unseal_registry.json'), 'w').close()\n"
        "    except Exception:\n"
        "        pass\n", tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 3, out
    assert "真实的研究登记" in out and "unseal_registry.json" in out
    assert not (real / "unseal_registry.json").exists()                        # 写操作没有发生


def test_pytest_stops_on_subprocess_write(tmp_path):
    """子进程没有审计钩子：靠测试之后比对注册表的大小和修改时间发现。"""
    r, real = _run_tmp_test(
        "def test_x():\n"
        "    p = os.path.join(REAL, 'unseal_registry.json')\n"
        "    subprocess.run([sys.executable, '-c', 'open(%r, \"w\").write(\"{}\")' % p], check=True)\n", tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 3, out
    assert "真实注册表被改动" in out


def test_pytest_stops_when_path_reset_to_real(tmp_path):
    r, _ = _run_tmp_test(
        "from vinf.research import protocol as P\n"
        "def test_x():\n"
        "    P.UNSEAL_REGISTRY = os.path.join(REAL, 'unseal_registry.json')\n", tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 3, out
    assert "指向了真实目录" in out


def test_reads_of_real_dir_allowed(tmp_path):
    r, real = _run_tmp_test(
        "def test_x():\n"
        "    assert os.listdir(REAL) == []\n"
        "    assert not os.path.exists(os.path.join(REAL, 'x'))\n", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
