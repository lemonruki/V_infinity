# -*- coding: utf-8 -*-
"""本地代码安全扫描（确定性层）——INVARIANTS J4 原生实现 v1。

零依赖纯 Python，秒级扫描三类高价值问题：
  1. 硬编码密钥（secret）：token/密码/私钥/AWS/OpenAI/GitHub 等模式。
     报告里只显示前 4 字符 + 长度（脱敏，报告本身不能成为泄密源）。
  2. SQL 字符串拼接（sql_concat）：f-string/format/% 拼进 SQL 语句。
     已知安全模式豁免：内插表达式只含 "?"（参数占位串，如 ph = ",".join("?"*n)）。
  3. 危险调用（dangerous_call）：eval/exec/pickle.load/shell=True/os.system/
     yaml.load 无 Loader/requests 关闭证书校验。

用法：
  python scripts/security_scan.py                 # 扫 vinf/ scripts/ tests/
  python scripts/security_scan.py --all           # 加扫 eval/ research/
  python scripts/security_scan.py --path foo.py   # 单文件
输出：reports/security/<时间戳>/ 下 REPORT.md + findings.jsonl；
基线豁免：security_baseline.json（file + line 起点匹配，须写 reason）。
退出码：0=干净 1=有发现 2=运行错误。
不做任何网络访问；只读源码，只写 reports/security/（INVARIANTS I2/I3）。
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 报告根目录：默认 ROOT/reports/security；VINF_SECURITY_REPORT_ROOT 可改写（测试写 tmp_path，不留工作区产物）
REPORT_ROOT = (os.environ.get("VINF_SECURITY_REPORT_ROOT")
               or os.path.join(ROOT, "reports", "security"))
BASELINE_P = os.path.join(ROOT, "security_baseline.json")
# 扫描器自身的测试装置文件（里面故意放了违规样本）
SKIP_FILES = {"tests/test_security_scan.py"}

DEFAULT_DIRS = ["vinf", "scripts", "tests"]
ALL_DIRS = DEFAULT_DIRS + ["eval"]
SKIP_DIRS = {"__pycache__", ".git", ".venv", "node_modules", ".pytest_cache",
             "reports", "logs", "out", "data"}
PY_EXT = {".py", ".pyw"}

# ---- 密钥模式（高精度优先，宁缺毋滥；命中即 HIGH） ----
SECRET_RES = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("hex_token40", re.compile(r"\b[0-9a-f]{40}\b")),   # tushare 风格 token
]
# 通用赋值式密钥：var 名含敏感词 + 字面量长度>=16
GENERIC_SECRET = re.compile(
    r"(?i)\b(api_?key|secret|password|passwd|pwd|token|auth)\w*\s*[:=]\s*"
    r"[\"']([A-Za-z0-9+/=_.-]{16,})[\"']")
GENERIC_PLACEHOLDERS = {"your", "xxx", "test", "placeholder", "example",
                        "redacted", "changeme", "none", "null", "dummy"}

SQL_KEYWORD = re.compile(
    r"(?i)\b(select|insert\s+into|update\s+\w+\s+set|delete\s+from|create\s+table|"
    r"drop\s+table|alter\s+table)\b")
FSTRING_INTERP = re.compile(r"\{([^{}]+)\}")

DANGEROUS_CALLS = [
    ("eval", re.compile(r"(?<![\w.])eval\s*\(")),
    ("exec", re.compile(r"(?<![\w.])exec\s*\(")),
    ("pickle_load", re.compile(r"\bpickle\.loads?\s*\(")),
    ("shell_true", re.compile(r"\b(?:subprocess\.(?:run|call|Popen|check_output)\s*\([^)]*|"
                              r"Popen\s*\([^)]*)shell\s*=\s*True")),
    ("os_system", re.compile(r"(?<![\w.])os\.system\s*\(")),
    ("yaml_unsafe", re.compile(r"\byaml\.load\s*\(\s*[^)]*\)\s*$")),   # 无 Loader 粗检
    ("verify_false", re.compile(r"\bverify\s*=\s*False")),
]

PLACEHOLDER_OK = re.compile(r"ph\b|\?\?|\"\\?\"|'\?'|\?")   # 参数占位豁免线索


def load_baseline():
    if not os.path.isfile(BASELINE_P):
        return []
    try:
        return json.load(open(BASELINE_P, encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def is_baseline(hit, baseline):
    for b in baseline:
        if not hit["file"].endswith(b["file"]):
            continue
        if b.get("line") is not None and hit["line"] == b.get("line"):
            return b.get("reason", "")
        pfx = b.get("snippet_prefix")
        if pfx and hit.get("snippet", "").startswith(pfx):
            return b.get("reason", "")
    return None


def iter_files(paths):
    for p in paths:
        fp = os.path.join(ROOT, p) if not os.path.isabs(p) else p
        if os.path.isfile(fp):
            if relpath(fp) not in SKIP_FILES:
                yield fp
        elif os.path.isdir(fp):
            for dirpath, dirnames, filenames in os.walk(fp):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                for fn in sorted(filenames):
                    if os.path.splitext(fn)[1] in PY_EXT:
                        fpx = os.path.join(dirpath, fn)
                        if relpath(fpx) not in SKIP_FILES:
                            yield fpx


def relpath(fp):
    try:
        return os.path.relpath(fp, ROOT).replace("\\", "/")
    except ValueError:                      # 跨盘符（如 C: 临时目录）
        return os.path.abspath(fp).replace("\\", "/")


def scan_file(fp, findings):
    try:
        lines = open(fp, encoding="utf-8", errors="replace").readlines()
    except OSError as e:
        findings.append(dict(file=relpath(fp), line=0, kind="io_error",
                             severity="MEDIUM", snippet=str(e)[:80], redacted=True))
        return
    for i, ln in enumerate(lines, 1):
        code = ln.rstrip("\n")
        stripped = code.strip()
        if stripped.startswith("#"):
            continue
        # 1) 密钥
        for name, rx in SECRET_RES:
            m = rx.search(code)
            if m:
                tok = m.group(0)
                findings.append(dict(
                    file=relpath(fp), line=i, kind=f"secret:{name}", severity="HIGH",
                    snippet=_redact(tok), redacted=True))
                break
        else:
            m = GENERIC_SECRET.search(code)
            if m and not any(w in m.group(2).lower() for w in GENERIC_PLACEHOLDERS):
                findings.append(dict(
                    file=relpath(fp), line=i, kind="secret:generic_assign",
                    severity="HIGH", snippet=_redact(m.group(2)), redacted=True))
        # 2) SQL 拼接（f-string 内插非占位表达式）
        if SQL_KEYWORD.search(code) and ("f\"" in code or "f'" in code):
            bad = [e for e in FSTRING_INTERP.findall(code)
                   if not PLACEHOLDER_OK.search(e)]
            if bad:
                findings.append(dict(
                    file=relpath(fp), line=i, kind="sql_concat:fstring",
                    severity="MEDIUM", snippet=stripped[:100], redacted=False,
                    detail=f"interpolated: {bad[:3]}"))
        if re.search(r"(?i)\.format\s*\(", code) and SQL_KEYWORD.search(code):
            findings.append(dict(
                file=relpath(fp), line=i, kind="sql_concat:format",
                severity="MEDIUM", snippet=stripped[:100], redacted=False))
        # percent 检查：排除 SQL 字面量 LIKE '%..' 通配符和 strftime 格式串
        if ("%" in stripped) and ('"' in stripped or "'" in stripped) \
                and "strftime" not in code \
                and not re.search(r"LIKE\s+'%", code) \
                and re.search(r"(?i)(select|insert|update|delete).{0,120}%\s*\w+", stripped):
            findings.append(dict(
                file=relpath(fp), line=i, kind="sql_concat:percent",
                severity="MEDIUM", snippet=stripped[:100], redacted=False))
        # 3) 危险调用
        for name, rx in DANGEROUS_CALLS:
            if name == "yaml_unsafe":
                if re.search(r"\byaml\.load\s*\(", code) and "Loader" not in code:
                    findings.append(dict(file=relpath(fp), line=i,
                                         kind=f"dangerous:{name}", severity="MEDIUM",
                                         snippet=stripped[:100], redacted=False))
            elif rx.search(code):
                findings.append(dict(file=relpath(fp), line=i,
                                     kind=f"dangerous:{name}", severity="MEDIUM",
                                     snippet=stripped[:100], redacted=False))


def _redact(tok):
    return f"{tok[:4]}…(len={len(tok)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--path", action="append", default=[])
    ap.add_argument("--fail-on", choices=["any", "high"], default="any",
                    help="any=有 live 发现即 exit1（默认）；high=仅 HIGH 才 exit1"
                         "（pre-commit 钩子用，审查方 07:00）")
    args = ap.parse_args()

    paths = args.path or (ALL_DIRS if args.all else DEFAULT_DIRS)
    baseline = load_baseline()
    findings, scanned = [], 0
    for fp in iter_files(paths):
        scanned += 1
        scan_file(fp, findings)

    suppressed, live = [], []
    for f in findings:
        reason = is_baseline(f, baseline)
        (suppressed if reason is not None else live).append(f)

    ts = time.strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(REPORT_ROOT, ts)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "findings.jsonl"), "w", encoding="utf-8") as fh:
        for f_ in live:
            fh.write(json.dumps(dict(f_, ts=ts), ensure_ascii=False) + "\n")

    md = ["# 本地安全扫描报告（确定性层 v1）", "",
          f"- 时间：{time.strftime('%F %T')}（北京时间）",
          f"- 扫描：{scanned} 个文件（{', '.join(paths)}）",
          f"- 发现：{len(live)}（HIGH {sum(1 for x in live if x['severity']=='HIGH')} / "
          f"MEDIUM {sum(1 for x in live if x['severity']=='MEDIUM')}）；"
          f"基线豁免 {len(suppressed)}", ""]
    for sev in ("HIGH", "MEDIUM"):
        rows = [x for x in live if x["severity"] == sev]
        if rows:
            md.append(f"## {sev}（{len(rows)}）")
            md.append("| 文件:行 | 类型 | 片段（密钥已脱敏） |")
            md.append("|---|---|---|")
            for x in rows:
                md.append(f"| {x['file']}:{x['line']} | {x['kind']} | "
                          f"`{x['snippet']}` |")
            md.append("")
    md.append("## 覆盖范围记账")
    md.append(f"- 已扫描：{', '.join(paths)}")
    skip_note = ("eval/（研究脚本，--all 可加扫）" if not args.all
                 else "全部默认+研究目录")
    md.append(f"- 未扫描：{skip_note}；二进制/数据/报告/日志目录始终排除")
    open(os.path.join(outdir, "REPORT.md"), "w", encoding="utf-8").write(
        "\n".join(md))

    digest = hashlib.sha1(
        json.dumps(live, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]
    print(f"[security_scan] files={scanned} live={len(live)} "
          f"suppressed={len(suppressed)} digest={digest}")
    print(f"[security_scan] report: {os.path.join(outdir, 'REPORT.md')}")
    for x in live[:20]:
        print(f"  [{x['severity']}] {x['file']}:{x['line']} {x['kind']} "
              f"{x['snippet']}")
    n_high = sum(1 for x in live if x["severity"] == "HIGH")
    if live and (args.fail_on == "any" or n_high > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
