# -*- coding: utf-8 -*-
r"""excess_recalc_r134.py — REVIEW_134-三: 超额口径作废重算(仅W2/W3重算, 封存用已存聚合近似)。

定义(审查方裁定): 每窗口分别算"因子 − 同H股票池"(逐相位精确), 再取三窗最小;
主表 = 单格 K∈{5,10,20,30} × 各因子峰位H*(不做K1200区间地板); 绝对值保留第二列; 封存栏标注"近似"。
池基线: W2/W3 在 H∈{5,10,15,20,25,30,40,45,60} 全量重算(逐相位数组落盘);
        封存池只用已存聚合(H∈{5,10,20,30,60}), H15/40用最近邻H并标注。
输出: out/research/zscan_excess_r134.json (+池逐相位 zscan_pool_phase_w23.json)
"""
import gc
import json
import os
import sys

import numpy as np

REPO = r"D:\stockdb\vinf_wt_research"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
OUT = r"D:\stockdb\vinf_factors\out\research"

from zscan_conc_run import load_base, COST_RT
K_TEST = [5, 10, 20, 30]
H_SET = [5, 10, 15, 20, 25, 30, 40, 45, 60]
POOL_H_STORED = [5, 10, 20, 30, 60]


def phase_anns(daily, H, T):
    """逐相位年化净值数组(与phase_stats同式: mean(rows_p)*243/H - drag)。"""
    per_year = 243.0 / H
    drag = COST_RT * per_year
    out = []
    for p in range(H):
        rows = daily[np.arange(p, T, H)]
        rows = rows[np.isfinite(rows)]
        out.append(float(np.mean(rows)) * per_year - drag if len(rows) >= 2 else np.nan)
    return np.array(out)


def log(s):
    print(s, flush=True)


def main():
    t0 = __import__("time").time()
    # ---- 1) 池逐相位基线(W2/W3) ----
    pool_phase = {}
    from vinf.alpha import evaluate as E
    for stage, end, start in (("w2", "20211231", None), ("w3", "20231229", "20220104")):
        base = load_base(end, start=start)
        T, N = base["T"], base["N"]
        U = E.default_universe(base)
        pool_phase[stage] = {}
        for H in H_SET:
            fwd = E.forward_returns(base, H, seal_to=str(base["dates"][-1]))
            daily = np.full(T, np.nan)
            for t in range(T - 1):
                m = U[t] & np.isfinite(fwd[t])
                if m.sum() >= 100:
                    daily[t] = float(np.nanmean(fwd[t][m]))
            pa = phase_anns(daily, H, T)
            pool_phase[stage][f"H{H}"] = {"phases": [round(x, 6) for x in pa],
                                          "mean": round(float(np.nanmean(pa)), 6),
                                          "min": round(float(np.nanmin(pa)), 6)}
            del daily, fwd
            gc.collect()
        del base, U
        gc.collect()
        log(f"pool {stage} done ({t0 and __import__('time').time()-t0:.0f}s)")
    json.dump(pool_phase, open(os.path.join(OUT, "zscan_pool_phase_w23.json"), "w"),
              ensure_ascii=False)
    # ---- 2) 因子单格逐相位(W2/W3) ----
    from vinf.alpha.library import LIB_REGISTRY, load_all
    from vinf.alpha.zscan_strata import STRATA_REGISTRY
    from vinf.alpha.zscan_technical import TECH_REGISTRY
    load_all()
    reg = {**LIB_REGISTRY, **STRATA_REGISTRY, **TECH_REGISTRY}
    frozen = {}
    for fn in ("zscan_frozen_signs.json", "zscan_strata_frozen_signs.json"):
        fp = os.path.join(OUT, fn)
        if os.path.exists(fp):
            frozen.update(json.load(open(fp, encoding="utf-8")))
    d15 = json.load(open(os.path.join(OUT, "zscan_final_dense_3w.json"), encoding="utf-8"))
    factors = {n: v for n, v in d15["factors"].items() if v.get("sel_dense")}
    log(f"目标: {len(factors)}因子 × K{K_TEST} × 峰位H")

    fac = {}   # (name, stage) -> {K: {H: phases}}
    for stage, end, start in (("w2", "20211231", None), ("w3", "20231229", "20220104")):
        base = load_base(end, start=start)
        T, N = base["T"], base["N"]
        U = E.default_universe(base)
        fwd_cache = {}
        for n, v in factors.items():
            H = v["peak_h"]
            if H not in fwd_cache:
                fwd_cache[H] = E.forward_returns(base, H, seal_to=str(base["dates"][-1]))
            fwd = fwd_cache[H]
            try:
                x = reg[n].compute(base).astype(np.float32)
            except Exception as e:
                log(f"  [错] {n}: {repr(e)[:50]}")
                continue
            d = int(frozen.get(n, 1))
            score = np.where(np.isfinite(x), x * d, np.nan).astype(np.float32)
            del x
            # 每日top-K成员日收益 → 逐相位
            daily_by_k = {k: np.full(T, np.nan) for k in K_TEST}
            for t in range(T - 1):
                row = score[t]
                m = np.isfinite(row) & U[t] & np.isfinite(fwd[t])
                idx = np.where(m)[0]
                if len(idx) < 80:
                    continue
                order = idx[np.argsort(row[idx])[::-1]]
                for k in K_TEST:
                    sel = order[:k]
                    daily_by_k[k][t] = float(np.nanmean(fwd[t][sel]))
            fac.setdefault(n, {})[stage] = {
                f"K{k}_H{H}": [round(x, 6) for x in phase_anns(daily_by_k[k], H, T)]
                for k in K_TEST}
            del score, daily_by_k
            gc.collect()
        del base, U, fwd_cache
        gc.collect()
        log(f"factors {stage} done ({__import__('time').time()-t0:.0f}s)")

    # ---- 3) 组装: 三窗最小(封存=已存聚合近似) ----
    pool_agg = json.load(open(os.path.join(OUT, "zscan_pool_baseline.json"), encoding="utf-8"))
    dense_sealed = {}
    for l in open(os.path.join(OUT, "zscan_kdense_sealed.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        dense_sealed[r["name"]] = r["dense"]

    def nearest_pool_h(H):
        return min(POOL_H_STORED, key=lambda x: abs(x - H))

    rows = []
    for n, v in factors.items():
        H = v["peak_h"]
        row = {"name": n, "peak_h": H, "cells": {}}
        for k in K_TEST:
            exs, absw = [], []
            exact_note = []
            for stage in ("w2", "w3"):
                pa = fac.get(n, {}).get(stage, {}).get(f"K{k}_H{H}")
                pp = pool_phase[stage].get(f"H{H}")
                if pa and pp:
                    exs.append(float(np.nanmin(np.array(pa) - np.array(pp["phases"]))))
                    absw.append(float(np.nanmin(pa)))
                    exact_note.append(stage)
            # 封存近似: 单格min(绝对) - 最近邻H池均值
            cell = dense_sealed.get(n, {}).get(f"K{k}_H{H}", {}).get("min")
            ph = nearest_pool_h(H)
            sp = pool_agg["sealed"].get(f"H{ph}", {}).get("mean")
            sealed_ex = round(cell - sp, 4) if cell is not None and sp is not None else None
            sealed_abs = cell
            three_ex = min(exs + [sealed_ex]) if sealed_ex is not None else (min(exs) if exs else None)
            three_abs = min(absw + [sealed_abs]) if sealed_abs is not None else (min(absw) if absw else None)
            row["cells"][f"K{k}"] = {
                "excess_exact_w23": [round(x, 4) for x in exs],
                "sealed_excess_approx": sealed_ex,
                "sealed_pool_h_used": ph if H not in POOL_H_STORED else H,
                "excess_3w_min": round(three_ex, 4) if three_ex is not None else None,
                "abs_3w_min": round(three_abs, 4) if three_abs is not None else None}
            row["cells"][f"K{k}"]["exact_windows"] = exact_note
        rows.append(row)
    json.dump({"def": __doc__, "rows": rows},
              open(os.path.join(OUT, "zscan_excess_r134.json"), "w"), ensure_ascii=False, indent=1)
    log(f"done → zscan_excess_r134.json ({len(rows)}因子)")


if __name__ == "__main__":
    main()
