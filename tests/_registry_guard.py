# -*- coding: utf-8 -*-
"""测试防护（审查方 R-20261018-01 第 4 条；补充十三）：测试不得读写真实的 unseal_registry.json 等研究登记文件。

Zcode 报告“前序测试修改了共享注册表文件 out/research/unseal_registry.json”。原因：vinf.research.protocol 的
UNSEAL_REGISTRY、UNSEAL_LOG_P、EXPERIMENTS_P 是指向本机真实目录的模块常量，没有自己打桩的测试（多数是 needs_db，
只在本机跑）经 guard_range(unseal=True) / check_holdout_access 走到 _check_unseal_registry，计次时写回真实注册表，
并向真实 unseal_log.jsonl 追加记录。

这里做三件事（conftest 在测试会话开始时调用 install，每个测试之后调用 check）：
1. 重定向：把 protocol 的 RESEARCH_DIR 和三个文件路径指向会话临时目录。真实注册表、试验登记存在时先**只读**复制一份
   过去，需要真实条目的测试（例如生产读取路径）行为不变，写入只落在副本上；
2. 拦截：Python 审计钩子拦下对受保护目录的任何写操作（写方式打开、改名、替换、删除、截断、建目录），当场抛
   RealResearchWrite，并记下来——即使被调用方的 except 吞掉（旧版 _save_registry_entry 吞异常），check 也会报出；
3. 兜底：每个测试之后比对受保护目录里 unseal_registry.json 的 (大小, 修改时间)，子进程写的也能发现。

受保护目录 = protocol 的原始 RESEARCH_DIR、三个文件原始路径所在目录、本仓库的 out/research；环境变量
VINF_TEST_PROTECT_EXTRA（os.pathsep 分隔）只能**追加**目录（给本防护自己的端到端测试用），不能去掉默认目录。"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("UNSEAL_REGISTRY", "UNSEAL_LOG_P", "EXPERIMENTS_P")
COPY = ("UNSEAL_REGISTRY", "EXPERIMENTS_P")              # 只读复制到副本（日志不复制）
OPTIONAL = ("REGISTRY_CHAIN_P",)                         # #32 的注册表改动记录（None = 跟着注册表走）；设了值也重定向
ENV_EXTRA = "VINF_TEST_PROTECT_EXTRA"
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_EVENTS = {"open", "os.rename", "os.remove", "os.truncate", "os.mkdir", "os.rmdir", "os.link", "os.symlink",
           "shutil.copyfile", "shutil.rmtree"}


class RealResearchWrite(PermissionError):
    pass


STATE = {"armed": False, "roots": [], "tmp": None, "real": {}, "hits": [], "stats": {}, "hooked": False}


def _norm(p):
    if isinstance(p, int):
        return None
    try:
        p = os.fsdecode(os.fspath(p))
    except TypeError:
        return None
    return os.path.normcase(os.path.abspath(p))


def is_protected(path, roots=None):
    p = _norm(path)
    if p is None:
        return False
    for r in (STATE["roots"] if roots is None else roots):
        if p == r or p.startswith(r.rstrip(os.sep) + os.sep):
            return True
    return False


def is_write_open(mode, flags):
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def targets(event, args):
    """审计事件 → 会被改动的路径列表（只读打开返回空）。"""
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        return [path] if is_write_open(mode, flags) else []
    if event in ("os.rename", "os.link", "os.symlink", "shutil.copyfile"):
        return [a for a in args[:2]] if event == "os.rename" else [args[1]]
    if event in ("os.remove", "os.truncate", "os.mkdir", "os.rmdir", "shutil.rmtree"):
        return [args[0]]
    return []


def _hook(event, args):
    if not STATE["armed"] or event not in _EVENTS:
        return
    for p in targets(event, args):
        if is_protected(p):
            STATE["hits"].append((event, os.fsdecode(os.fspath(p))))
            raise RealResearchWrite(f"测试试图写真实的研究登记目录：{event} {p}（R-20261018-01 第 4 条）")


def _stat(path):
    try:
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _watched_files():
    return [os.path.join(r, "unseal_registry.json") for r in STATE["roots"]] + \
        [_norm(STATE["real"]["UNSEAL_REGISTRY"])]


def roots_for(P, extra=None):
    extra = os.environ.get(ENV_EXTRA, "") if extra is None else extra
    dirs = [P.RESEARCH_DIR, os.path.join(ROOT, "out", "research")]
    dirs += [os.path.dirname(getattr(P, n)) for n in FILES]
    dirs += [os.path.dirname(getattr(P, n)) for n in OPTIONAL if getattr(P, n, None)]
    dirs += [d for d in extra.split(os.pathsep) if d]
    return sorted({_norm(d) for d in dirs})


def install(P=None):
    """会话开始时调用一次：重定向 protocol 的路径到临时目录、装审计钩子。返回临时目录。"""
    if P is None:
        from vinf.research import protocol as P
    if STATE["tmp"] is not None:
        return STATE["tmp"]
    STATE["real"] = {n: getattr(P, n) for n in ("RESEARCH_DIR",) + FILES}
    STATE["roots"] = roots_for(P)
    tmp = tempfile.mkdtemp(prefix="vinf_test_research_")
    for n in FILES:
        dst = os.path.join(tmp, os.path.basename(STATE["real"][n]))
        if n in COPY and os.path.isfile(STATE["real"][n]):
            shutil.copyfile(STATE["real"][n], dst)                # 读真实文件、写临时副本
        setattr(P, n, dst)
    for n in OPTIONAL:
        if getattr(P, n, None):
            setattr(P, n, os.path.join(tmp, os.path.basename(getattr(P, n))))
    P.RESEARCH_DIR = tmp
    STATE["tmp"] = tmp
    STATE["stats"] = {f: _stat(f) for f in _watched_files()}
    if not STATE["hooked"]:
        sys.addaudithook(_hook)
        STATE["hooked"] = True
    STATE["armed"] = True
    return tmp


def check(P=None):
    """返回问题列表（空 = 正常）：拦下的写操作、真实注册表被改动、protocol 的路径指回真实目录。"""
    if STATE["tmp"] is None:
        return []
    if P is None:
        from vinf.research import protocol as P
    bad = [f"拦下写操作：{e} {p}" for e, p in STATE["hits"]]
    STATE["hits"] = []
    for f, before in STATE["stats"].items():
        now = _stat(f)
        if now != before:
            bad.append(f"真实注册表被改动（可能来自子进程或并发的本机任务）：{f} {before} → {now}")
            STATE["stats"][f] = now
    for n in ("RESEARCH_DIR",) + FILES + OPTIONAL:
        v = getattr(P, n, None)
        if v is None and n in OPTIONAL:
            continue
        if v is None or is_protected(v):                  # 测试自己打桩到别的临时目录可以；指回真实目录不行
            bad.append(f"protocol.{n} 指向了真实目录：{v}")
    return bad


def message(bad):
    lines = ["测试写到了（或指向了）真实的研究登记文件，停止运行（R-20261018-01 第 4 条）："]
    lines += [f"  {x}" for x in bad[:20]]
    lines.append(f"受保护目录：{STATE['roots']}；会话临时目录：{STATE['tmp']}")
    return "\n".join(lines)


def uninstall():
    """会话结束：解除拦截、删临时目录（审计钩子本身无法移除，解除后不再生效）。"""
    STATE["armed"] = False
    if STATE["tmp"]:
        shutil.rmtree(STATE["tmp"], ignore_errors=True)
