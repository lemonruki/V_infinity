# -*- coding: utf-8 -*-
"""D-SO2-10（b）：2020–2023 一致性核对中不一致的基础网格和特征的明细诊断。**需要 Zcode 在本机运行**（要同时读本机库和快照 v2）。

    python scripts/holdout_diff_detail.py --snapshot <快照 v2 目录> [--features a,b] [--out review/outbox/HOLDOUT_DIFF_DETAIL.md]

- 只读 20200102..20231229：本机库经 D-SO2-9 修复后的路径（holdout_data.load_local，终点 20231229），快照 v2 经 MANIFEST 校验后加载；
  family 与一致性核对相同（combo_universe_check_2023），不经过封存段守卫，不读 2024 年以后的任何数据，不登记试验。
- 对每个不一致的基础网格（两边都有的 T×N 网格）和特征（SPEC 里的 99 个，方向已乘入；--features 只看其中几个）输出：
  不同元素的个数与占比（缺失位置不同 + 两边都有值且差 > 1e-9）、按年月的分布、涉及的股票数和差异最多的 10 只股票、
  最大的 20 个差异（日期、代码、本机值、快照值）。
- 只给诊断；“差异归因于导出后的数据更新”这一条由审查方据此裁定（HOLDOUT_PREREG.md 的 D-SO2-10 节），脚本不判定。
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FAMILY = "combo_universe_check_2023"
END = "20231229"
TOL = 1e-9
TOP = 20
TOP_CODES = 10
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "HOLDOUT_DIFF_DETAIL.md")


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def diff_detail(a, b, dates, codes, tol=TOL, top=TOP):
    """两个 T×N 数组（本机 a、快照 b）的差异明细；没有差异返回 None。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    nan_mis = fa != fb
    both = fa & fb
    absd = np.zeros(a.shape)
    absd[both] = np.abs(a[both] - b[both])
    val = both & (absd > tol)
    bad = nan_mis | val
    n = int(bad.sum())
    if not n:
        return None
    months = np.array([str(d)[:6] for d in dates], dtype=object)
    ti, ji = np.nonzero(bad)
    by_month = {m: int(c) for m, c in zip(*np.unique(months[ti], return_counts=True))}
    per_code = np.bincount(ji, minlength=a.shape[1])
    tc = np.argsort(-per_code, kind="stable")[:TOP_CODES]
    vt, vj = np.nonzero(val)
    order = np.argsort(-absd[vt, vj], kind="stable")[:top]
    rows = [{"date": str(dates[vt[k]]), "code": str(codes[vj[k]]), "local": _num(a[vt[k], vj[k]]),
             "snapshot": _num(b[vt[k], vj[k]]), "abs_diff": float(absd[vt[k], vj[k]])} for k in order]
    nt, nj = np.nonzero(nan_mis)
    nan_rows = [{"date": str(dates[nt[k]]), "code": str(codes[nj[k]]), "local": _num(a[nt[k], nj[k]]),
                 "snapshot": _num(b[nt[k], nj[k]])} for k in range(min(top, len(nt)))]
    return {"n_elements": int(a.size), "n_diff": n, "share": n / a.size,
            "n_finite_both": int(both.sum()), "share_of_finite": int(val.sum()) / max(int(both.sum()), 1),
            "n_nan_mismatch": int(nan_mis.sum()), "n_value_diff": int(val.sum()),
            "max_abs_diff": float(absd[val].max()) if val.any() else 0.0,
            "by_month": by_month, "n_codes": int((per_code > 0).sum()),
            "top_codes": [{"code": str(codes[j]), "n_diff": int(per_code[j])} for j in tc if per_code[j] > 0],
            "top": rows, "nan_examples": nan_rows}


def detail(local, snap, spec, features=None, progress=None):
    from vinf.alpha import evaluate as E
    from vinf.alpha import holdout_data as HD
    dl, ds = E.norm_dates(local["dates"]), E.norm_dates(snap["dates"])
    if (dl and dl[-1] > END) or (ds and ds[-1] > END):
        raise PermissionError(f"数据越过 {END}：停下")
    cl, cs = [str(c) for c in local["codes"]], [str(c) for c in snap["codes"]]
    if dl != ds or cl != cs:
        raise RuntimeError("交易日或股票列表不同：不能逐元素比对（先看 holdout_verify_universe 的报告）")
    out = {"dates": [dl[0], dl[-1], len(dl)], "N": len(cl), "grids": {}, "features": {}, "grids_same": [],
           "features_same": []}
    for k in sorted(set(local) & set(snap)):
        a, b = local[k], snap[k]
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.ndim == 2 and a.shape == b.shape:
            r = diff_detail(a, b, dl, cl)
            if r is None:
                out["grids_same"].append(k)
            else:
                out["grids"][k] = r
    want = None if not features else set(features)
    feats = [f for f in spec["features"] if want is None or f["name"] in want]
    if want is not None and len(feats) != len(want):
        raise ValueError(f"SPEC 里没有这些特征：{sorted(want - {f['name'] for f in feats})}")
    for i, f in enumerate(feats):
        a = HD.compute_feature(local, f)
        b = HD.compute_feature(snap, f)
        r = diff_detail(a, b, dl, cl)
        if r is None:
            out["features_same"].append(f["name"])
        else:
            out["features"][f["name"]] = {**r, "source": f["source"], "kind": f["kind"]}
        del a, b
        gc.collect()
        if progress:
            progress(i, f["name"], r is None)
    return out


def _g(v):
    return "—" if v is None else f"{v:.6g}"


def _section(L, title, items):
    for name, r in items.items():
        L += ["", f"### {title}：{name}", "",
              f"- 不同元素 {r['n_diff']} / {r['n_elements']}（{r['share'] * 100:.4f}%）：缺失位置不同 {r['n_nan_mismatch']}，"
              f"两边都有值但不同 {r['n_value_diff']}（占两边都有值的 {r['share_of_finite'] * 100:.4f}%）；最大差 {_g(r['max_abs_diff'])}。",
              f"- 涉及 {r['n_codes']} 只股票；差异最多的：" + "，".join(f"{x['code']}（{x['n_diff']}）" for x in r["top_codes"]) + "。",
              "- 按年月：" + "，".join(f"{m} {c}" for m, c in sorted(r["by_month"].items())) + "。", "",
              "| # | 日期 | 代码 | 本机值 | 快照值 | 差的绝对值 |", "|---|---|---|---|---|---|"]
        for i, x in enumerate(r["top"], 1):
            L.append(f"| {i} | {x['date']} | {x['code']} | {_g(x['local'])} | {_g(x['snapshot'])} | {_g(x['abs_diff'])} |")
        if r["nan_examples"]:
            L += ["", "缺失位置不同的例子：" + "；".join(f"{x['date']} {x['code']} 本机 {_g(x['local'])} 快照 {_g(x['snapshot'])}"
                                                for x in r["nan_examples"])]


def to_markdown(rep):
    L = ["# 2020–2023 一致性核对的差异明细（D-SO2-10 诊断）", "",
         f"- SPEC sha256 `{rep['spec_sha256']}`；运行时间 {rep['time']}；交易日 {rep['dates']}；股票 {rep['N']} 只。",
         "- 只读 20200102..20231229，不经过封存段守卫，不读 2024 年以后的任何数据；不登记试验。",
         "- 只给诊断；“差异归因于导出后的数据更新”由审查方裁定（HOLDOUT_PREREG.md 的 D-SO2-10 节）。", "",
         "## 汇总", "", "| 类别 | 名称 | 不同元素 | 占比 | 缺失位置不同 | 最大差 | 涉及股票 | 最早年月 | 最晚年月 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kind, items in (("基础网格", rep["grids"]), ("特征", rep["features"])):
        for n, r in items.items():
            ms = sorted(r["by_month"])
            L.append(f"| {kind} | {n} | {r['n_diff']} | {r['share'] * 100:.4f}% | {r['n_nan_mismatch']} | {_g(r['max_abs_diff'])} | "
                     f"{r['n_codes']} | {ms[0]} | {ms[-1]} |")
    L += ["", f"- 完全相同的基础网格 {len(rep['grids_same'])} 个，特征 {len(rep['features_same'])} 个（共比对 "
          f"{len(rep['features_same']) + len(rep['features'])} 个特征）。"]
    _section(L, "基础网格", rep["grids"])
    _section(L, "特征", rep["features"])
    return "\n".join(L) + "\n"


def main(argv=None, local_loader=None, snap_loader=None, spec_path=None, spec_sha=None):
    ap = argparse.ArgumentParser(description="2020–2023 一致性核对的差异明细（本机运行）")
    ap.add_argument("--snapshot", required=True, help="设计期快照 v2 的目录")
    ap.add_argument("--features", default="", help="只看这些特征（逗号分隔）；默认 SPEC 里的全部 99 个")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    from vinf.alpha import holdout as HO
    from vinf.alpha import holdout_data as HD
    HO.load_all()
    spec = HO.load_spec(spec_path or HO.SPEC_PATH, spec_sha)
    HO.verify_code(spec)
    sha = HO.SPEC_SHA256 if spec_sha is None else spec_sha
    if local_loader is None:
        def local_loader(family):
            return HD.load_local(family, END, start=HO.DATA_FROM)
    if snap_loader is None:
        def snap_loader(family):
            import lib_run
            return lib_run.load_v2("snapshot:" + a.snapshot, family)
    local = local_loader(FAMILY)
    HD.strip_meta(local)
    snap = snap_loader(FAMILY)
    feats = [x.strip() for x in a.features.split(",") if x.strip()]
    rep = detail(local, snap, spec, feats or None,
                 progress=lambda i, n, same: print(f"[diff] {i + 1:>3} {n} {'same' if same else 'DIFF'}", flush=True))
    rep.update({"spec_sha256": sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "end": END, "family": FAMILY,
                "peak_gb": HD.peak_gb()})
    md = to_markdown(rep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(rep), fh, ensure_ascii=False, indent=1)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
