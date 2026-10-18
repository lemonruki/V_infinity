# -*- coding: utf-8 -*-
"""测试防护（审查方 10-18 19:20，补充十二第 3 条）：已加载的仓库模块必须来自当前仓库目录。

本机全量运行时曾出现“测了别处的代码”：需要数据库的测试先从另一份检出导入了旧版 research_engine，
sys.modules 里缓存的就是它（#33）。这里检查 research_engine、research_run、vinf（含子模块）和 vinf_factors
（含子模块）的 __file__，只要有一个不在 ROOT 下就报出来。"""
import os

ROOT = os.path.normcase(os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WATCHED = ("research_engine", "research_run")
WATCHED_PACKAGES = ("vinf", "vinf_factors")


def _watched(name):
    return name in WATCHED or any(name == p or name.startswith(p + ".") for p in WATCHED_PACKAGES)


def foreign_modules(modules, root=ROOT):
    """modules：{模块名: 模块}（通常是 sys.modules）。返回 [(模块名, 实际路径)]——路径不在 root 下的被监视模块。
    没有 __file__ 的（命名空间包、内置）跳过。"""
    root = os.path.normcase(os.path.realpath(root))
    bad = []
    for name, mod in list(modules.items()):
        if mod is None or not _watched(name):
            continue
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = os.path.normcase(os.path.realpath(f))
        try:
            inside = os.path.commonpath([p, root]) == root
        except ValueError:                        # 不同盘符（Windows）：一定不在仓库内
            inside = False
        if not inside:
            bad.append((name, f))
    return sorted(bad)


def message(bad, root=ROOT):
    lines = [f"测试加载了当前仓库（{root}）以外的代码，停止运行（补充十二第 3 条）："]
    lines += [f"  {n} -> {f}" for n, f in bad[:20]]
    if len(bad) > 20:
        lines.append(f"  ……共 {len(bad)} 个")
    lines.append("检查 sys.path 或 PYTHONPATH 里是否有另一份检出（例如生产目录），以及是否有测试从别处导入模块。")
    return "\n".join(lines)
