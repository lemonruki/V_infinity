# -*- coding: utf-8 -*-
"""确定性安全扫描器测试：种子违规文件必须被逐类抓到，干净文件零误报，
占位符模式豁免（我们的 ph 习惯写法不得误报），基线豁免生效，密钥脱敏。"""
import json
import subprocess
import sys
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN = os.path.join(ROOT, "scripts", "security_scan.py")


def _scan_env(tmp_path):
    """报告写到 tmp_path/reports/security（C0：跑完测试工作区不留 reports/）。"""
    env = dict(os.environ)
    env["VINF_SECURITY_REPORT_ROOT"] = str(tmp_path / "reports" / "security")
    return env


def run_scan(tmp_path, code, name="m.py", extra_args=()):
    d = tmp_path / "pkg"
    d.mkdir(exist_ok=True)
    (d / name).write_text(code, encoding="utf-8")
    out = subprocess.run(
        [sys.executable, SCAN, "--path", str(d), *extra_args],
        capture_output=True, text=True, cwd=ROOT, timeout=120, env=_scan_env(tmp_path))
    return out


def parse_findings(tmp_path):
    rep_root = str(tmp_path / "reports" / "security")
    if not os.path.isdir(rep_root):
        return []
    latest = sorted(os.listdir(rep_root))[-1]
    p = os.path.join(rep_root, latest, "findings.jsonl")
    with open(p, encoding="utf-8") as _fh:
        return [json.loads(l) for l in _fh if l.strip()]


def test_hardcoded_secret_caught_and_redacted(tmp_path):
    out = run_scan(tmp_path, 'TOKEN = "0123456789abcdef0123456789abcdef01234567"\n')
    assert out.returncode == 1
    fs = parse_findings(tmp_path)
    hits = [f for f in fs if f["kind"].startswith("secret")]
    assert hits, fs
    s = hits[0]["snippet"]
    assert "012345" not in s and s.startswith("0123")  # 只露前 4 字符


def test_password_assignment_caught(tmp_path):
    out = run_scan(tmp_path, 'password = "s3cr3tPassw0rdXYZ"\n')
    assert out.returncode == 1
    fs = parse_findings(tmp_path)
    assert any(f["kind"] == "secret:generic_assign" for f in fs), fs


def test_placeholder_password_not_flagged(tmp_path):
    out = run_scan(tmp_path, 'password = "YOUR_PASSWORD_HERE_12345678"\n')
    assert out.returncode == 0, out.stdout


def test_env_lookup_not_flagged(tmp_path):
    out = run_scan(tmp_path, 'token = os.environ["TUSHARE_TOKEN"]\n')
    assert out.returncode == 0, out.stdout


def test_sql_fstring_concat_caught(tmp_path):
    out = run_scan(tmp_path,
                   'q = f"SELECT * FROM daily WHERE code={code} AND d={d}"\n')
    assert out.returncode == 1
    fs = parse_findings(tmp_path)
    assert any(f["kind"] == "sql_concat:fstring" for f in fs), fs


def test_sql_placeholder_pattern_not_flagged(tmp_path):
    """我们的安全习惯：ph = ",".join("?"*n) 进 f-string，params 传值。"""
    out = run_scan(tmp_path,
                   'ph = ",".join("?" * len(suf))\n'
                   'q = f"SELECT ts_code FROM daily WHERE ts_code IN ({ph}) '
                   'AND trade_date>=?"\n')
    assert out.returncode == 0, out.stdout


def test_dangerous_eval_caught(tmp_path):
    out = run_scan(tmp_path, "result = eval(expr)\n")
    assert out.returncode == 1
    fs = parse_findings(tmp_path)
    assert any(f["kind"] == "dangerous:eval" for f in fs), fs


def test_pickle_load_caught(tmp_path):
    out = run_scan(tmp_path, "obj = pickle.load(f)\n")
    assert out.returncode == 1
    fs = parse_findings(tmp_path)
    assert any(f["kind"] == "dangerous:pickle_load" for f in fs), fs


def test_clean_file_zero_findings(tmp_path):
    out = run_scan(tmp_path,
                   "import os\nimport pandas as pd\n"
                   "df = pd.read_sql_query('SELECT 1', con)\n"
                   "x = sorted([1, 2, 3])\n")
    assert out.returncode == 0, out.stdout


def test_baseline_suppression(tmp_path, monkeypatch):
    """基线豁免：命中 file+line 且带 reason → 不进 live，退出码 0。"""
    d = tmp_path / "pkg"
    d.mkdir(exist_ok=True)
    (d / "m.py").write_text("result = eval(x)\n", encoding="utf-8")
    base = [{"file": "pkg/m.py", "line": 1, "reason": "测试装置故意违规"}]
    # 临时基线：写进仓库根（扫描器固定读 ROOT/security_baseline.json）
    bp = os.path.join(ROOT, "security_baseline.json")
    had = os.path.exists(bp)
    old = None
    if had:
        with open(bp, encoding="utf-8") as _fh:
            old = _fh.read()
    try:
        with open(bp, "w", encoding="utf-8") as _fh:
            _fh.write(json.dumps(base))
        out = subprocess.run([sys.executable, SCAN, "--path", str(d)],
                             capture_output=True, text=True, cwd=ROOT, timeout=120,
                             env=_scan_env(tmp_path))
        assert out.returncode == 0, out.stdout
        assert "suppressed=1" in out.stdout
    finally:
        if had:
            with open(bp, "w", encoding="utf-8") as _fh:
                _fh.write(old)
        else:
            os.remove(bp)
