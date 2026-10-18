# -*- coding: utf-8 -*-
"""解禁比例（unlock_ahead_ratio）极端值的诊断（审查方 10-18 15:50，补充七第 3 条）。**需要 Zcode 在本机运行**。

    python scripts/diag_unlock_ratio.py --family diag_unlock_2023 [--out review/outbox/UNLOCK_RATIO_DIAG.md]

只读设计期 20200102..20231229（经 PITGrids 的 S10 守卫），不登记试验。回答三个问题：
1. **单位**：share_float.float_share 是万股还是股？用同一张表自带的 float_ratio（解禁股占总股本 %）对照：
   implied = float_share × FLOAT_SHARE_TO_WAN ÷ 公告前一交易日的 daily_basic.total_share（万股）× 100。
   implied ÷ float_ratio 的中位数 ≈ 1 → 当前常数对；≈ 1e4 → float_share 是股，FLOAT_SHARE_TO_WAN 应为 1e-4。
2. **分母**：比例 = 解禁股数 ÷ 公告前一交易日的流通股本；列出用了“窗口第一天”兜底分母（base_fallback）的行数，
   以及分母很小（< 100 万股）的行数。
3. **源数据**：同一（股票，解禁日，解禁股数，公告日）重复出现的行数（重复会被加总）。
另给比例的分位数、超过 100% 和超过上限（UNLOCK_RATIO_CAP）的行数，以及最大的 20 行。
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
START, END = "20200102", "20231229"
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "UNLOCK_RATIO_DIAG.md")
SMALL_BASE = 100.0                                           # 万股


def diagnose(con, dates, codes, family):
    from vinf.data import pit_grids as PG
    if not family:
        raise ValueError("需要显式传 family（S10）")
    if dates[0] < START or dates[-1] > END:
        raise PermissionError(f"只读设计期 {START}..{END}")
    g = PG.PITGrids(con, dates, codes, family=family)
    ev = g.float_events()
    ts = g._daily_grids("daily_basic", ("total_share",), {"SH": 0, "SZ": 0}, False)["total_share"]
    ts = pd.DataFrame(ts).ffill().to_numpy()
    prev = np.searchsorted(np.asarray(dates), ev["ann"].to_numpy(object), side="left") - 1
    j = ev["j"].to_numpy(int)
    tot = np.full(len(ev), np.nan)
    ok = prev >= 0
    tot[ok] = ts[prev[ok], j[ok]]
    sh = pd.to_numeric(ev["float_share"], errors="coerce").to_numpy(float) * PG.FLOAT_SHARE_TO_WAN
    with np.errstate(invalid="ignore", divide="ignore"):
        implied = np.where(tot > 0, sh / tot * 100, np.nan)
    out = {"rows": int(len(ev)), "stats": dict(g.unlock_stats), "float_share_to_wan": PG.FLOAT_SHARE_TO_WAN,
           "cap": PG.UNLOCK_RATIO_CAP}
    if "float_ratio" in g._columns("share_float"):
        tab = g._read("share_float", ("ts_code", "ann_date", "float_date", "float_share", "float_ratio"),
                      "float_date>=? AND float_date<=? AND ann_date<=?", (dates[0], dates[-1], dates[-1]))
        key = ["ts_code", "ann_date", "float_date", "float_share"]
        m = ev[key].astype(str).assign(_i=np.arange(len(ev))).merge(
            tab[key + ["float_ratio"]].astype(str).drop_duplicates(key), on=key, how="left")
        fr = pd.to_numeric(m.sort_values("_i")["float_ratio"], errors="coerce").to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = implied / fr
        q = q[np.isfinite(q) & (q > 0)]
        out["unit_check"] = {"pairs": int(len(q)), "median_implied_over_table": float(np.median(q)) if len(q) else np.nan,
                             "p10": float(np.quantile(q, 0.1)) if len(q) else np.nan,
                             "p90": float(np.quantile(q, 0.9)) if len(q) else np.nan}
    else:
        out["unit_check"] = None
    r = ev["float_ratio"].to_numpy(float)
    fin = np.isfinite(r)
    out["quantiles"] = {str(p): float(np.quantile(r[fin], p)) for p in (0.5, 0.9, 0.99, 0.999)} if fin.any() else {}
    base = sh / np.where(np.isfinite(r) & (r > 0), r / 100, np.nan)
    out["base_fallback_rows"] = int(np.asarray(ev["base_fallback"], bool).sum())
    out["small_base_rows"] = int((base < SMALL_BASE).sum())
    out["dedup"] = {k: g.unlock_stats.get(k) for k in ("rows_before_dedup", "rows_after_dedup", "dedup_dropped", "dedup_key")}
    # 去重（6 列完全相同）之后，仍然只在（股票，解禁日，股数，公告日）上相同的行：持有人或股份类型不同，不算重复
    out["duplicate_rows"] = int(ev.duplicated(["ts_code", "float_date", "float_share", "ann_date"]).sum())
    top = ev.assign(base=base, implied_pct_total=implied).sort_values("float_ratio", ascending=False).head(20)
    out["top"] = [{"code": str(x.ts_code), "ann": str(x.ann), "float_date": str(x.float_date), "float_share": str(x.float_share),
                   "base_wan": float(x.base), "ratio_pct": float(x.float_ratio), "pct_of_total": float(x.implied_pct_total),
                   "base_src": str(x.base_src)} for x in top.itertuples()]
    return out


def to_markdown(rep):
    u = rep["unit_check"]
    L = ["# 解禁比例（unlock_ahead_ratio）极端值诊断（补充七第 3 条）", "",
         f"- 设计期 {START}..{END}；解禁行 {rep['rows']}；当前单位常数 FLOAT_SHARE_TO_WAN = {rep['float_share_to_wan']}；"
         f"上限 {rep['cap']}%。不登记试验。", "",
         "## 1 单位", ""]
    if u:
        L.append(f"- 本表 float_ratio（占总股本 %）可对照的行 {u['pairs']}：implied ÷ float_ratio 的中位数 "
                 f"**{u['median_implied_over_table']:.4g}**（10% 分位 {u['p10']:.4g}，90% 分位 {u['p90']:.4g}）。"
                 "≈ 1 → 单位常数对；≈ 1e4 → float_share 是股，应把 FLOAT_SHARE_TO_WAN 改成 1e-4。")
    else:
        L.append("- 本机 share_float 没有 float_ratio 列，不能用本表自证单位；请用 PRAGMA table_info 和 Tushare 文档核对。")
    q = rep["quantiles"]
    L += ["", "## 2 分布与分母", "",
          "- 比例（占流通盘 %）分位数：" + "，".join(f"{k}: {v:.4g}" for k, v in q.items()) + "。",
          f"- 超过 100% 的行 {rep['stats'].get('rows_over_100')}，超过上限的行 {rep['stats'].get('rows_over_cap')}；"
          f"用窗口第一天兜底分母的行 {rep['base_fallback_rows']}；分母 < {SMALL_BASE:.0f} 万股的行 {rep['small_base_rows']}；"
          f"去重（{', '.join(rep['dedup']['dedup_key'] or [])} 完全相同只留一条，补充二十一）：去重前 {rep['dedup']['rows_before_dedup']} 行，"
          f"去重后 {rep['dedup']['rows_after_dedup']} 行，去掉 {rep['dedup']['dedup_dropped']} 行；"
          f"去重后仍在（股票，解禁日，股数，公告日）上相同的行 {rep['duplicate_rows']}（持有人或股份类型不同，保留）。", "",
          "## 3 最大的 20 行", "", "| 代码 | 公告日 | 解禁日 | float_share | 分母（万股） | 占流通盘 % | 占总股本 % | 分母来源 |",
          "|---|---|---|---|---|---|---|---|"]
    for x in rep["top"]:
        L.append(f"| {x['code']} | {x['ann']} | {x['float_date']} | {x['float_share']} | {x['base_wan']:.4g} | "
                 f"{x['ratio_pct']:.4g} | {x['pct_of_total']:.4g} | {x['base_src']} |")
    return "\n".join(L) + "\n"


def main(argv=None, con=None, dates=None, codes=None):
    ap = argparse.ArgumentParser(description="解禁比例极端值诊断（本机，设计期）")
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    own = con is None
    if own:
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        b = load_base(con, start=START, end=END, family=a.family)
        dates, codes = [str(d) for d in b["dates"]], [str(c) for c in b["codes"]]
    try:
        rep = diagnose(con, dates, codes, a.family)
    finally:
        if own:
            con.close()
    rep["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    md = to_markdown(rep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md, flush=True)
    return rep


if __name__ == "__main__":
    main()
    sys.exit(0)
