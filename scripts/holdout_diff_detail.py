# -*- coding: utf-8 -*-
"""D-SO2-10（b）：2020–2023 一致性核对中不一致的基础网格和特征的明细诊断。**需要 Zcode 在本机运行**（要同时读本机库和快照 v2）。

    python scripts/holdout_diff_detail.py --snapshot <快照 v2 目录> [--features a,b] [--out review/outbox/HOLDOUT_DIFF_DETAIL.md]

- 只读 20200102..20231229：本机库经 D-SO2-9 修复后的路径（holdout_data.load_local，终点 20231229），快照 v2 经 MANIFEST 校验后加载；
  family 与一致性核对相同（combo_universe_check_2023），不经过封存段守卫，不读 2024 年以后的任何数据，不登记试验。
- 对每个不一致的基础网格（两边都有的 T×N 网格）和特征（SPEC 里的 99 个，方向已乘入；--features 只看其中几个）输出：
  不同元素的个数与占比（缺失位置不同 + 两边都有值且差 > 1e-9）、按年月的分布、涉及的股票数和差异最多的 10 只股票、
  最大的 20 个差异（日期、代码、本机值、快照值）。
- 股东类表的行数对照（审查方 10-18 12:35，补充四第 2 条 b）：对来自 top10_holders 的网格 / 特征（top10_ratio、top10_ratio_chg、
  top10_conc*）和来自 stk_holdernumber 的（holder_num_chg、e2_holder_drop），把不一致单元当时生效的（股票，报告期）找出来，
  对照两边这一（股票，报告期）在窗口内（ann_date ∈ [20200102, 20231229]）的行数、首次公告日那一批的行数、公告日个数；
  另给股票范围内全部（股票，报告期）的对照汇总。本机原始表经 S10 守卫（guard_range，设计期）只读这三列（ts_code、ann_date、
  end_date），快照读 MANIFEST 校验过的 raw/ 分片。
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
START = "20200102"
# 网格 / 特征 → 来源的股东类原始表（行数对照用）
HOLDER_SOURCES = {"top10_ratio": "top10_holders", "top10_ratio_chg": "top10_holders",
                  "top10_conc": "top10_holders", "top10_conc_chg": "top10_holders",
                  "holder_num_chg": "stk_holdernumber", "e2_holder_drop": "stk_holdernumber"}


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


def _bad_mask(a, b, tol=TOL):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    d = np.zeros(a.shape, bool)
    d[both] = np.abs(a[both] - b[both]) > tol
    return (fa != fb) | d


def holder_counts(df):
    """原始行（ts_code、ann_date、end_date）→ 每个（股票，报告期）在窗口内的行数、首次公告日、首次公告那一批的行数、公告日个数。"""
    import pandas as pd
    if df is None or not len(df):
        return pd.DataFrame(columns=["code", "end_date", "rows", "first_ann", "rows_first", "n_ann"])
    x = pd.DataFrame({"code": df["ts_code"].astype(str).str[:6], "ann": df["ann_date"].astype(str).str.strip(),
                      "end_date": df["end_date"].astype(str).str.strip()})
    x = x[(x["ann"] >= START) & (x["ann"] <= END)]
    g = x.groupby(["code", "end_date"])
    out = g.agg(rows=("ann", "size"), first_ann=("ann", "min"), n_ann=("ann", "nunique")).reset_index()
    x = x.merge(out[["code", "end_date", "first_ann"]], on=["code", "end_date"])
    rf = x[x["ann"] == x["first_ann"]].groupby(["code", "end_date"]).size().rename("rows_first").reset_index()
    return out.merge(rf, on=["code", "end_date"], how="left")


def periods_in_effect(counts, dates, codes, cells):
    """不一致单元 (t, j) 当时生效的报告期：该股票首次公告日早于 dates[t] 的报告期里最大的那个（与 PIT 网格的取法一致：
    公告日的下一个交易日起可用，晚到的旧报告期不覆盖新报告期）。返回 {(代码, 报告期): 单元个数}。"""
    ev = {}
    for r in counts.itertuples():
        ev.setdefault(r.code, []).append((r.first_ann, r.end_date))
    for c in ev:
        ev[c].sort()
    out = {}
    for t, j in cells:
        c, d = str(codes[j]), str(dates[t])
        best = None
        for ann, end in ev.get(c, ()):
            if ann >= d:
                break
            if best is None or end > best:
                best = end
        if best is not None:
            out[(c, best)] = out.get((c, best), 0) + 1
    return out


def compare_counts(lc, sc, pairs=None, top=TOP):
    """两边（股票，报告期）行数的对照。pairs 给定时只看这些（不一致单元当时生效的报告期），否则看全部。"""
    m = lc.merge(sc, on=["code", "end_date"], how="outer", suffixes=("_local", "_snapshot"))
    for c in ("rows", "rows_first", "n_ann"):
        for s in ("_local", "_snapshot"):
            m[c + s] = m[c + s].fillna(0).astype(int)
    if pairs is not None:
        keys = set(pairs)
        m = m[[k in keys for k in zip(m["code"], m["end_date"])]]
    dl, ds = m["rows_local"], m["rows_snapshot"]
    out = {"pairs": int(len(m)), "equal": int((dl == ds).sum()), "local_more": int((dl > ds).sum()),
           "snapshot_more": int((dl < ds).sum()), "only_local": int(((dl > 0) & (ds == 0)).sum()),
           "only_snapshot": int(((dl == 0) & (ds > 0)).sum()),
           "first_batch_differs": int((m["rows_first_local"] != m["rows_first_snapshot"]).sum()),
           "rows_local": int(dl.sum()), "rows_snapshot": int(ds.sum())}
    diff = m[(dl != ds) | (m["rows_first_local"] != m["rows_first_snapshot"])].copy()
    diff["gap"] = (diff["rows_local"] - diff["rows_snapshot"]).abs()
    if pairs is not None:
        diff["cells"] = [pairs.get(k, 0) for k in zip(diff["code"], diff["end_date"])]
    diff = diff.sort_values(["gap", "code", "end_date"], ascending=[False, True, True]).head(top)
    out["top"] = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items() if k != "gap"}
                  for r in diff.to_dict("records")]
    return out


def holder_compare(rep, local, snap, cells_by_name, raw_loader):
    """股东类表的行数对照：每张表一份（全部 + 不一致单元当时生效的报告期）。"""
    codes = [str(c) for c in local["codes"]]
    dates = [str(d) for d in local["dates"]]
    out = {}
    for table in sorted(set(HOLDER_SOURCES.values())):
        names = [n for n, t in HOLDER_SOURCES.items() if t == table and n in cells_by_name]
        if not names:
            continue
        keep = set(codes)
        lc = holder_counts(raw_loader("local", table))
        sc = holder_counts(raw_loader("snapshot", table))
        lc, sc = lc[lc["code"].isin(keep)], sc[sc["code"].isin(keep)]
        res = {"from": names, "all": compare_counts(lc, sc)}
        for n in names:
            pairs = periods_in_effect(lc, dates, codes, cells_by_name[n])
            res[n] = compare_counts(lc, sc, pairs)
            res[n]["cells"] = int(len(cells_by_name[n]))
            res[n]["cells_matched"] = int(sum(pairs.values()))
        out[table] = res
    rep["holder_counts"] = out
    return out


def detail(local, snap, spec, features=None, progress=None, raw_loader=None):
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
    cells = {}                                                    # 股东类网格 / 特征的不一致单元 (t, j)
    for k in sorted(set(local) & set(snap)):
        a, b = local[k], snap[k]
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.ndim == 2 and a.shape == b.shape:
            r = diff_detail(a, b, dl, cl)
            if r is None:
                out["grids_same"].append(k)
            else:
                out["grids"][k] = r
                if k in HOLDER_SOURCES:
                    cells[k] = list(zip(*np.nonzero(_bad_mask(a, b))))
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
            if f["name"] in HOLDER_SOURCES:
                cells[f["name"]] = list(zip(*np.nonzero(_bad_mask(a, b))))
        del a, b
        gc.collect()
        if progress:
            progress(i, f["name"], r is None)
    if cells and raw_loader is not None:
        holder_compare(out, local, snap, cells, raw_loader)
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
    _holder_section(L, rep.get("holder_counts") or {})
    _section(L, "基础网格", rep["grids"])
    _section(L, "特征", rep["features"])
    return "\n".join(L) + "\n"


def _counts_row(name, c):
    return (f"| {name} | {c['pairs']} | {c['equal']} | {c['local_more']} | {c['snapshot_more']} | {c['only_local']} | "
            f"{c['only_snapshot']} | {c['first_batch_differs']} | {c['rows_local']} | {c['rows_snapshot']} |")


def _holder_section(L, hc):
    if not hc:
        return
    L += ["", "## 股东类表：同一（股票，报告期）两边的行数（ann_date ∈ [20200102, 20231229]，股票范围内）", "",
          "“生效报告期”= 不一致单元当时生效的报告期（首次公告日早于该交易日的报告期里最大的那个）。", "",
          "| 表 / 范围 | （股票，报告期）数 | 行数相同 | 本机多 | 快照多 | 只在本机 | 只在快照 | 首次公告那一批行数不同 | 本机行数 | 快照行数 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in hc.items():
        L.append(_counts_row(f"{t}：全部", r["all"]))
        for n in r["from"]:
            L.append(_counts_row(f"{t}：{n} 的生效报告期（不一致单元 {r[n]['cells']}，对上报告期 {r[n]['cells_matched']}）", r[n]))
    for t, r in hc.items():
        for n in r["from"]:
            if not r[n]["top"]:
                continue
            L += ["", f"### {t}：{n} 的生效报告期里行数不同的（前 {TOP} 个，按行数差排序）", "",
                  "| 代码 | 报告期 | 本机行数 | 快照行数 | 本机首批 | 快照首批 | 本机公告日数 | 快照公告日数 | 涉及单元 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for x in r[n]["top"]:
                L.append(f"| {x['code']} | {x['end_date']} | {x['rows_local']} | {x['rows_snapshot']} | {x['rows_first_local']} | "
                         f"{x['rows_first_snapshot']} | {x['n_ann_local']} | {x['n_ann_snapshot']} | {x.get('cells', '—')} |")


def local_raw(table, family):
    """本机原始表的三列（ts_code、ann_date、end_date），ann_date ∈ [20200102, 20231229]；经 S10 守卫（设计期）。"""
    import pandas as pd
    from vinf.data.core import connect_ro
    from vinf.research.protocol import guard_range
    if not family:
        raise ValueError("需要显式传 family（S10）")
    guard_range(START, END)
    con = connect_ro()
    try:
        return pd.read_sql_query(f"SELECT ts_code, ann_date, end_date FROM [{table}] WHERE ann_date>=? AND ann_date<=?",
                                 con, params=(START, END))
    finally:
        con.close()


def snapshot_raw(path, table):
    """快照 raw/ 分片里这张表的三列（MANIFEST 校验过；所有分片都读）。"""
    from vinf.data import snapshot as S
    m = S.verify(path)
    df = S._table(path, m, "raw/" + table)
    return None if df is None else df[["ts_code", "ann_date", "end_date"]]


def main(argv=None, local_loader=None, snap_loader=None, spec_path=None, spec_sha=None, raw_loader=None):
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
    if raw_loader is None:
        def raw_loader(side, table):
            return local_raw(table, FAMILY) if side == "local" else snapshot_raw(a.snapshot, table)
    rep = detail(local, snap, spec, feats or None,
                 progress=lambda i, n, same: print(f"[diff] {i + 1:>3} {n} {'same' if same else 'DIFF'}", flush=True),
                 raw_loader=raw_loader)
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
