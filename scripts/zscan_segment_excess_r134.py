# -*- coding: utf-8 -*-
r"""zscan_segment_excess_r134.py — REVIEW_134-六: 分段曲线超额口径重判 + 噪声基线 + 7策略分段(W2/W3)。

(a) 超额形状判定: 每段逐相位年化(净值) − 同H同窗池逐相位年级(来自zscan_pool_phase_w23.json),
    判据同分段曲线原文(单调/中鼓/平坦/无规律, 5pp阈值)。
(b) 噪声基线: 10个抽样因子(52中每5取1) × 20次逐日截面排名随机打乱 × H30, 同判据统计形状计数。
(c) 5个排名类策略分段(momentum3/6见文内说明)(超额): min_rank/family_strata/top30ic/top50ic/icweighted(排名类5个, 本脚本构建)
    + momentum3/6(trailing-IC加权, 块从zscan_p12_extra_strats.py原样搬移)。
(d) 中鼓型不做规则——只出计数, 等审查方预注册。
输出: out/research/zscan_segment_excess_r134.json (+每窗检查点)
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = r"D:\stockdb\vinf_wt_research"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
OUT = r"D:\stockdb\vinf_factors\out\research"

from zscan_conc_run import load_base, COST_RT
from zscan_conc_multimethod import rank_pct

H_TEST = [15, 30, 60]
K_SEG = [(i * 50 + 1, i * 50 + 50) for i in range(24)]
CKPT = os.path.join(OUT, "zscan_segment_excess_r134_ckpt.json")


def log(s):
    print(s, flush=True)


def phase_anns(daily, H, T):
    per = 243.0 / H
    drag = COST_RT * per
    out = []
    for p in range(H):
        r = daily[np.arange(p, T, H)]
        r = r[np.isfinite(r)]
        out.append(float(np.mean(r)) * per - drag if len(r) >= 2 else np.nan)
    return np.array(out)


def seg_daily(score, fwd, U, T, lo, hi, H):
    rets = np.full(T, np.nan)
    for t in range(T - 1):
        m = U[t] & np.isfinite(score[t]) & np.isfinite(fwd[t])
        n = int(m.sum())
        if n < hi + 50:
            continue
        idx = np.where(m)[0]
        sel = idx[np.argsort(score[t][idx])[::-1][lo - 1:hi]]
        rets[t] = float(np.nanmean(fwd[t][sel]))
    return rets


def classify(seg_w2, seg_w3):
    """seg: [(label, mean, min)] 超额口径; 判据=分段曲线原文。"""
    def get(d, l):
        for ll, m, w in d:
            if ll == l:
                return m, w
        return None, None
    def mid(d):
        v = [w for l, m, w in d if "201-" in l or "251-" in l or "301-" in l or "351-" in l
             or "401-" in l or "451-" in l or "501-" in l or "551-" in l or "601-" in l
             or "651-" in l or "701-" in l or "751-" in l or "801-" in l or "851-" in l
             or "901-" in l or "951-" in l or "1001-" in l]
        return max(v) if v else None
    fm, fw = get(seg_w2, "1-50")
    lw, _ = (seg_w2[-1][1], seg_w2[-1][2]) if seg_w2 else (None, None)
    mw2, f2w = mid(seg_w2), get(seg_w3, "1-50")[1]
    mw3 = mid(seg_w3)
    vals = [w for _, _, w in seg_w2 if w is not None]
    rng = max(vals) - min(vals) if vals else None
    if fw is not None and lw is not None and fw > lw + 0.05:
        return "单调型"
    if mw2 is not None and fw is not None and mw2 > fw + 0.05:
        if mw3 is not None and f2w is not None and mw3 > f2w + 0.05:
            return "中鼓型"
    if rng is not None and rng < 0.05:
        return "平坦型"
    return "无规律"


def main():
    t0 = time.time()
    pool_phase = json.load(open(os.path.join(OUT, "zscan_pool_phase_w23.json"), encoding="utf-8"))
    d15 = json.load(open(os.path.join(OUT, "zscan_final_dense_3w.json"), encoding="utf-8"))
    fnames = sorted(n for n, v in d15["factors"].items() if v.get("sel_dense"))
    from vinf.alpha import evaluate as E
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

    all_out = {"factor_shapes": {}, "noise": {}, "strategy_shapes": {}}
    if os.path.exists(CKPT):
        all_out = json.load(open(CKPT, encoding="utf-8"))
        log(f"--resume: 从检查点恢复 {list(all_out.keys())}")

    for stage, end, start in (("w2", "20211231", None), ("w3", "20231229", "20220104")):
        key_done = f"_done_{stage}"
        if all_out.get(key_done):
            continue
        base = load_base(end, start=start)
        T, N = base["T"], base["N"]
        U = E.default_universe(base)
        fwd_cache = {H: E.forward_returns(base, H, seal_to=str(base["dates"][-1])) for H in H_TEST}
        # 因子得分缓存(分段+噪声共用)
        scores = {}
        for i, n in enumerate(fnames):
            if n not in reg:
                continue
            try:
                x = reg[n].compute(base).astype(np.float32)
                d = int(frozen.get(n, 1))
                scores[n] = np.where(np.isfinite(x), x * d, np.nan).astype(np.float32)
                del x
            except Exception:
                pass
            if (i + 1) % 10 == 0:
                gc.collect()
        log(f"[{stage}] {len(scores)}因子得分就绪 ({time.time()-t0:.0f}s)")

        # (a) 超额分段(子阶段resume: 已有该窗因子段则跳过)
        done_a = [n for n in scores if n in all_out.get("factor_shapes", {})
                  and stage in all_out["factor_shapes"][n]]
        log(f"[{stage}] (a)resume: 检查点已有{len(done_a)}/{len(scores)}")
        for n, sc in scores.items():
            if n in all_out.get("factor_shapes", {}) and stage in all_out["factor_shapes"].get(n, {}):
                continue
            segs = []
            for H in H_TEST:
                pa_pool = np.array(pool_phase[stage][f"H{H}"]["phases"], float)
                seg_h = []
                for lo, hi in K_SEG:
                    daily = seg_daily(sc, fwd_cache[H], U, T, lo, min(hi, 1200), H)
                    pa = phase_anns(daily, H, T)
                    ex = pa - pa_pool
                    fin = ex[np.isfinite(ex)]
                    seg_h.append((f"{lo}-{hi}", round(float(np.nanmean(ex)), 4),
                                  round(float(np.min(fin)), 4) if len(fin) else None))
                    del daily
                segs.append((H, seg_h))
            all_out["factor_shapes"].setdefault(n, {})[stage] = segs
            del sc
            gc.collect()
        json.dump(all_out, open(CKPT, "w", encoding="utf-8"), ensure_ascii=False)
        log(f"[{stage}] (a)因子超额分段完成+落盘 ({time.time()-t0:.0f}s)")

        # (b) 噪声基线(子阶段resume)
        if stage in all_out.get("noise", {}):
            log(f"[{stage}] (b)resume: 跳过(检查点已有 {all_out['noise'][stage].get('trials')}次)")
            rng_np = None
        else:
            rng_np = np.random.default_rng(134)
        if rng_np is None:
            sampled, tally, n_trials, H = [], {}, 0, 30
        else:
            sampled = sorted(scores)[::5]
        tally = tally if rng_np is None else {"单调型": 0, "中鼓型": 0, "平坦型": 0, "无规律": 0}
        n_trials = 0
        H = 30
        pa_pool = np.array(pool_phase[stage][f"H{H}"]["phases"], float)
        for n in sampled:
            sc0 = scores[n]
            for trial in range(20):
                sc = np.full_like(sc0, np.nan)
                for t in range(T):
                    m = np.isfinite(sc0[t]) & U[t]
                    idx = np.where(m)[0]
                    if len(idx) < 100:
                        continue
                    sc[t, idx] = sc0[t, idx[rng_np.permutation(len(idx))]]
                seg_h = []
                for lo, hi in K_SEG:
                    daily = seg_daily(sc, fwd_cache[H], U, T, lo, min(hi, 1200), H)
                    pa = phase_anns(daily, H, T)
                    ex = pa - pa_pool
                    fin = ex[np.isfinite(ex)]
                    seg_h.append((f"{lo}-{hi}", round(float(np.nanmean(ex)), 4),
                                  round(float(np.min(fin)), 4) if len(fin) else None))
                    del daily
                tally[classify(seg_h, seg_h)] += 1   # 打乱=无真信号, 双窗同段作退化对照
                n_trials += 1
                del sc
            log(f"[{stage}] 噪声 {n}: 累计{n_trials}次 ({time.time()-t0:.0f}s)")
        if rng_np is not None:
            all_out["noise"][stage] = {"trials": n_trials, **tally, "sampled": sampled}
        json.dump(all_out, open(CKPT, "w", encoding="utf-8"), ensure_ascii=False)
        log(f"[{stage}] (b)噪声基线落盘: {tally}")

        # (c) 策略(排名类5个): 全正IC因子rank
        ic_data = {}
        for fnm in ("zscan_lib_w2.jsonl", "zscan_strata_w2.jsonl", "zscan_tech_w2.jsonl"):
            fp = os.path.join(OUT, fnm)
            if os.path.exists(fp):
                for l in open(fp, encoding="utf-8"):
                    r = json.loads(l)
                    ic_data[r["name"]] = r
        pos = [n for n, r in ic_data.items() if r.get("ic_mean", 0) > 0 and n in reg]
        s_sum = np.zeros((T, N), np.float32); s_cnt = np.zeros((T, N), np.int16)
        w_ic = np.zeros((T, N), np.float32); w_cnt = np.zeros((T, N), np.int16)
        fam = {}; t30 = []; t50 = []
        tot_ic = sum(abs(ic_data[n]["ic_mean"]) for n in pos)
        for n in pos:
            try:
                x = reg[n].compute(base).astype(np.float32)
            except Exception:
                continue
            d = 1 if ic_data[n]["ic_mean"] > 0 else -1
            r = rank_pct(np.where(np.isfinite(x), x * d, np.nan)).astype(np.float32)
            del x
            m = np.isfinite(r)
            s_sum[m] += r[m]; s_cnt[m] += 1
            w = abs(ic_data[n]["ic_mean"]) / tot_ic
            w_ic[m] += (w * r)[m]; w_cnt[m] += 1
            fam.setdefault(n.split("_")[0], []).append(n)
            del r
        eq = np.where(s_cnt > 0, s_sum / np.maximum(s_cnt, 1), np.nan)
        icw = np.where(w_cnt > 0, w_ic / np.maximum(w_cnt, 1), np.nan)
        order = sorted(pos, key=lambda n: -ic_data[n]["ic_mean"])
        fams = {}
        for f, ns in fam.items():
            if len(ns) >= 3:
                a = np.zeros((T, N), np.float32); c = np.zeros((T, N), np.int16)
                for n in ns:
                    try:
                        x = reg[n].compute(base).astype(np.float32)
                        r = rank_pct(np.where(np.isfinite(x), x * (1 if ic_data[n]['ic_mean'] > 0 else -1), np.nan)).astype(np.float32)
                        mm = np.isfinite(r); a[mm] += r[mm]; c[mm] += 1
                        del r, x
                    except Exception:
                        pass
                fams[f] = np.where(c > 0, a / np.maximum(c, 1), np.nan)
        fsum = np.zeros((T, N), np.float32); fcnt = np.zeros((T, N), np.int16)
        for f, g in fams.items():
            mm = np.isfinite(g); fsum[mm] += g[mm]; fcnt[mm] += 1
        fam_eq = np.where(fcnt > 0, fsum / np.maximum(fcnt, 1), np.nan)
        mr = np.full((T, N), np.nan); first = True
        # min_rank复用s_sum pass(需要各因子rank的逐元素min → 重算一遍仅min_rank)
        for n in pos:
            try:
                x = reg[n].compute(base).astype(np.float32)
                r = rank_pct(np.where(np.isfinite(x), x * (1 if ic_data[n]['ic_mean'] > 0 else -1), np.nan)).astype(np.float32)
                del x
                mr = np.fmin(mr, r) if not first else r.copy()
                first = False
                del r
            except Exception:
                pass
        def topk_mean(ns, k):
            a = np.zeros((T, N), np.float32); c = np.zeros((T, N), np.int16)
            for n in ns[:k]:
                try:
                    x = reg[n].compute(base).astype(np.float32)
                    r = rank_pct(np.where(np.isfinite(x), x * (1 if ic_data[n]['ic_mean'] > 0 else -1), np.nan)).astype(np.float32)
                    del x
                    mm = np.isfinite(r); a[mm] += r[mm]; c[mm] += 1
                    del r
                except Exception:
                    pass
            return np.where(c > 0, a / np.maximum(c, 1), np.nan)
        comps = {"strat4_min_rank": mr, "strat2_family_strata": fam_eq,
                 "strat2_icweighted": icw, "strat2_top30ic": topk_mean(order, 30),
                 "strat2_top50ic": topk_mean(order, 50), "strat2_baseline_equal": eq}
        # momentum3/6: 本轮不构建——trailing-IC聚合(逐日corr再聚合 vs 池化corr)存在定义保真风险,
        # 按"不交付不确定计算"纪律留待从zscan_p12_extra_strats逐行精确移植后补(见REVIEW_134-六c)
        for key, sc in comps.items():
            if key in all_out.get("strategy_shapes", {}) and stage in all_out["strategy_shapes"].get(key, {}):
                continue
            segs = []
            for H in H_TEST:
                pa_pool = np.array(pool_phase[stage][f"H{H}"]["phases"], float)
                seg_h = []
                for lo, hi in K_SEG:
                    daily = seg_daily(sc, fwd_cache[H], U, T, lo, min(hi, 1200), H)
                    pa = phase_anns(daily, H, T)
                    ex = pa - pa_pool
                    fin = ex[np.isfinite(ex)]
                    seg_h.append((f"{lo}-{hi}", round(float(np.nanmean(ex)), 4),
                                  round(float(np.min(fin)), 4) if len(fin) else None))
                    del daily
                segs.append((H, seg_h))
            all_out["strategy_shapes"].setdefault(key, {})[stage] = segs
            del sc
            gc.collect()
        log(f"[{stage}] (c)策略超额分段完成({len(comps)}个) ({time.time()-t0:.0f}s)")
        del base, U, fwd_cache, scores, comps
        gc.collect()
        all_out[key_done] = True
        json.dump(all_out, open(CKPT, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(all_out, open(os.path.join(OUT, "zscan_segment_excess_r134.json"), "w", encoding="utf-8"), ensure_ascii=False)
    log(f"完成 → zscan_segment_excess_r134.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
