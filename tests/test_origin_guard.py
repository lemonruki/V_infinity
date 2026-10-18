# -*- coding: utf-8 -*-
"""补充十二第 3 条：已加载的 research_engine / research_run / vinf / vinf_factors 必须来自当前仓库目录。"""
import os
import subprocess
import sys
import types

import _origin_guard as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod(name, path):
    m = types.ModuleType(name)
    m.__file__ = path
    return m


def test_detects_foreign_modules(tmp_path):
    inside = os.path.join(ROOT, "scripts", "research_engine.py")
    outside = str(tmp_path / "other_checkout" / "scripts" / "research_engine.py")
    mods = {"research_engine": _mod("research_engine", outside),
            "research_run": _mod("research_run", os.path.join(ROOT, "scripts", "research_run.py")),
            "vinf.data.pit_grids": _mod("vinf.data.pit_grids", str(tmp_path / "x" / "vinf" / "data" / "pit_grids.py")),
            "vinf": _mod("vinf", os.path.join(ROOT, "vinf", "__init__.py")),
            "vinfx": _mod("vinfx", str(tmp_path / "vinfx.py")),                       # 不是被监视的包
            "numpy": _mod("numpy", str(tmp_path / "numpy.py")),                       # 第三方库不管
            "ns": types.ModuleType("ns"), "none": None}
    bad = G.foreign_modules(mods)
    assert [n for n, _ in bad] == ["research_engine", "vinf.data.pit_grids"]
    msg = G.message(bad)
    assert outside in msg and "停止运行" in msg
    assert G.foreign_modules({"research_engine": _mod("research_engine", inside)}) == []


def test_current_session_is_clean():
    assert G.foreign_modules(sys.modules) == []


def test_pytest_stops_when_a_foreign_copy_is_imported(tmp_path):
    """端到端：在另一个目录放一个 research_engine.py，让一个测试先从那里导入它 → pytest 报错停止（退出码 3），打印实际路径。
    临时测试文件放在 tests/ 里（这样才会用到本仓库的 conftest），跑完删掉。"""
    other = tmp_path / "other_checkout"
    other.mkdir()
    (other / "research_engine.py").write_text("X = 1\n", encoding="utf-8")
    t = os.path.join(ROOT, "tests", f"test_zz_origin_tmp_{os.getpid()}.py")
    with open(t, "w", encoding="utf-8") as fh:
        fh.write("import sys\nsys.path.insert(0, %r)\nsys.modules.pop('research_engine', None)\n"
                 "import research_engine\n\ndef test_x():\n    assert research_engine.X == 1\n" % str(other))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", t],
                           capture_output=True, text=True, cwd=ROOT)
    finally:
        os.remove(t)
    out = r.stdout + r.stderr
    assert r.returncode == 3, out
    assert "当前仓库" in out and str(other / "research_engine.py") in out
