# -*- coding: utf-8 -*-
"""D-SO2-9：封存段检验数据路径与设计期快照的 2020–2023 一致性核对。**需要 Zcode 在本机运行**（要同时读本机库和快照 v2）。

    python scripts/holdout_verify_universe.py --snapshot <快照 v2 目录> [--out review/outbox/HOLDOUT_UNIVERSE_CHECK.md]

- 只读 20200102..20231229：本机库经修复后的路径（holdout_data.load_local，终点 20231229，family = combo_universe_check_2023；
  终点不晚于 20231229，不经过封存段守卫，不消耗注册表条目），快照 v2 经 MANIFEST 校验后加载。不读 2024 年以后的任何数据。
- 运行前核对 SPEC 的 sha256 与计算代码、数据路径代码的哈希（与封存段检验相同）。
- 比对：交易日、股票列表、股票池（evaluate.default_universe）必须完全相同；SPEC 里的 99 个特征（方向已乘入）逐个在两边各算一次，
  缺失位置必须相同、其余元素差异 < 1e-9。基础网格的差异另报（诊断，不参与判定）。
- 任何一项不满足：报告写明，退出码 1，停下（封存段检验会因为报告没通过而拒绝运行）。
- 另报峰值内存（D-SO2-9 第 3 条）。不登记试验。
"""
import argparse
import gc
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FAMILY = "combo_universe_check_2023"
END = "20231229"
TOL = 1e-9
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "HOLDOUT_UNIVERSE_CHECK.md")


def compare_arrays(a, b):
    """(缺失位置不同的个数, 有限元素的最大绝对差)。"""
    import numpy as np
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    nan_mismatch = int((fa != fb).sum())
    both = fa & fb
    md = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
    return nan_mismatch, md


def compare(local, snap, spec, progress=None):
    import numpy as np
    from vinf.alpha import evaluate as E
    from vinf.alpha import holdout_data as HD
    out = {"checks": {}, "grids": {}, "features": {}, "failures": []}
    dl, ds = E.norm_dates(local["dates"]), E.norm_dates(snap["dates"])
    out["checks"]["dates_equal"] = dl == ds
    out["dates"] = [dl[0], dl[-1], len(dl)] if dl else None
    if dl and dl[-1] > END:
        raise PermissionError(f"本机数据越过 {END}：停下")
    cl, cs = [str(c) for c in local["codes"]], [str(c) for c in snap["codes"]]
    out["checks"]["codes_equal"] = cl == cs
    out["codes"] = {"local": len(cl), "snapshot": len(cs), "only_local": sorted(set(cl) - set(cs))[:20],
                    "only_snapshot": sorted(set(cs) - set(cl))[:20],
                    "n_only_local": len(set(cl) - set(cs)), "n_only_snapshot": len(set(cs) - set(cl))}
    if not (out["checks"]["dates_equal"] and out["checks"]["codes_equal"]):
        out["failures"].append("交易日或股票列表不同：特征不能逐元素比对")
        return out
    for k in sorted(set(local) & set(snap)):
        a, b = local[k], snap[k]
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and a.ndim == 2:
            out["grids"][k] = dict(zip(("nan_mismatch", "max_abs_diff"), compare_arrays(a, b)))
    out["grids_only_local"] = sorted(k for k in set(local) - set(snap) if not str(k).startswith("_"))
    out["grids_only_snapshot"] = sorted(set(snap) - set(local))
    Ul, Us = E.default_universe(local), E.default_universe(snap)
    out["checks"]["universe_equal"] = bool(np.array_equal(Ul, Us))
    if not out["checks"]["universe_equal"]:
        out["failures"].append(f"股票池不同：{int((Ul != Us).sum())} 个股票-日")
    for i, f in enumerate(spec["features"]):
        a = HD.compute_feature(local, f)
        b = HD.compute_feature(snap, f)
        nm, md = compare_arrays(a, b)
        ok = nm == 0 and md < TOL
        out["features"][f["name"]] = {"nan_mismatch": nm, "max_abs_diff": md, "ok": ok}
        if not ok:
            out["failures"].append(f"{f['name']}：缺失位置不同 {nm} 个，最大差 {md:.3g}")
        del a, b
        gc.collect()
        if progress:
            progress(i, f["name"], ok)
    out["checks"]["features_equal"] = all(x["ok"] for x in out["features"].values()) and \
        len(out["features"]) == len(spec["features"])
    return out


def to_markdown(rep):
    L = ["# 封存段检验数据路径的 2020–2023 一致性核对（D-SO2-9）", "",
         f"- 结论：**{'通过' if rep['ok'] else '未通过，停下'}**。SPEC sha256 `{rep['spec_sha256']}`；运行时间 {rep['time']}。",
         f"- 本机：读入 {rep.get('n_local_raw')} 只股票，按快照导出端的规则保留 {rep['codes']['local']} 只；快照 v2：{rep['codes']['snapshot']} 只。"
         f"交易日 {rep['dates']}。",
         f"- 峰值内存：{rep['peak_gb']:.2f} GB（两份数据同时在内存里，特征逐个计算、比对、释放）。",
         "- 只读 20200102..20231229，不经过封存段守卫，不读 2024 年以后的任何数据；不登记试验。", "",
         "| 核对项 | 结果 |", "|---|---|"]
    for k, v in rep["checks"].items():
        L.append(f"| {k} | {'是' if v else '**否**'} |")
    if rep["failures"]:
        L += ["", "## 不一致之处", ""] + [f"- {x}" for x in rep["failures"]]
    if rep["codes"]["n_only_local"] or rep["codes"]["n_only_snapshot"]:
        L += ["", f"- 只在本机：{rep['codes']['n_only_local']} 只（前 20：{rep['codes']['only_local']}）",
              f"- 只在快照：{rep['codes']['n_only_snapshot']} 只（前 20：{rep['codes']['only_snapshot']}）"]
    if rep["features"]:
        L += ["", "## 99 个特征（缺失位置不同的个数、有限元素的最大绝对差）", "", "| 特征 | 缺失不同 | 最大差 | 一致 |",
              "|---|---|---|---|"]
        for n, x in rep["features"].items():
            L.append(f"| {n} | {x['nan_mismatch']} | {x['max_abs_diff']:.3g} | {'是' if x['ok'] else '**否**'} |")
    if rep["grids"]:
        L += ["", "## 基础网格（诊断，不参与判定）", "", "| 网格 | 缺失不同 | 最大差 |", "|---|---|---|"]
        for n, x in rep["grids"].items():
            L.append(f"| {n} | {x['nan_mismatch']} | {x['max_abs_diff']:.3g} |")
        L += ["", f"- 只在本机的键：{rep.get('grids_only_local')}；只在快照的键：{rep.get('grids_only_snapshot')}"]
    return "\n".join(L) + "\n"


def main(argv=None, local_loader=None, snap_loader=None, spec_path=None, spec_sha=None):
    ap = argparse.ArgumentParser(description="封存段检验数据路径的 2020–2023 一致性核对（本机运行）")
    ap.add_argument("--snapshot", required=True, help="设计期快照 v2 的目录")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    from vinf.alpha import holdout as HO
    from vinf.alpha import holdout_data as HD
    HO.load_all()
    spec = HO.load_spec(spec_path or HO.SPEC_PATH, spec_sha)
    HO.verify_code(spec)
    sha = HO.SPEC_SHA256 if spec_sha is None else spec_sha
    t0 = time.time()
    if local_loader is None:
        def local_loader(family):
            return HD.load_local(family, END, start=HO.DATA_FROM)
    if snap_loader is None:
        def snap_loader(family):
            import lib_run
            return lib_run.load_v2("snapshot:" + a.snapshot, family)
    local = local_loader(FAMILY)
    meta = HD.strip_meta(local)
    snap = snap_loader(FAMILY)
    print(f"[verify] 本机 N={local['N']}（读入 {meta.get('_n_before_universe')}）快照 N={snap['N']}；"
          f"{time.time() - t0:.0f}s", flush=True)
    rep = compare(local, snap, spec, progress=lambda i, n, ok: print(f"[verify] {i + 1:>3} {n} {'ok' if ok else 'DIFF'}",
                                                                   flush=True))
    rep.update({"ok": not rep["failures"] and all(rep["checks"].values()), "spec_sha256": sha,
                "n_local_raw": meta.get("_n_before_universe"), "peak_gb": HD.peak_gb(),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "end": END, "family": FAMILY})
    md = to_markdown(rep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(rep), fh, ensure_ascii=False, indent=1)
    print(md, flush=True)
    if not rep["ok"]:
        print("[verify] 一致性核对未通过：停下，把报告交审查方", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
