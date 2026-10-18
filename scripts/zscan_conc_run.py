# -*- coding: utf-8 -*-
"""zscan_conc_run.py — 阶段 2 浓度曲线 runner（ZSCAN_CONC_PREREG，2026-10-14 冻结）。

用法：python scripts/zscan_conc_run.py [--stage w2|w3]
对 102 条因子 × 5 个 K 值计算浓度曲线（绝对收益/命中率/MC 分布）。
"""
import argparse
import gc
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(REPO, "out", "research")
H = 10
K_GRID = [1, 3, 5, 10, 30]
PER_YEAR = 243.0 / H
COST_RT = 0.003  # 单边保守成本（佣金+滑点+冲击）
MC_N = 1000
MC_SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_FLOOR_DATE = None   # 统计地板: 日期 < 地板的期不计入浓度统计(仅W3分段模式)
_FLOOR_IDX = 0


def load_base(end="20211231", start=None, seal_study=None, seal_purpose=None):
    """按阶段自动判别窗口（2026-10-15 W3合并窗事故修复）：
    end≤2022 → W2: start=20200102, 无地板（与历史发布W2结果完全一致）
    end≥2023 → W3: start=20200102(特征预热), 统计地板=20220104
    end≥2024 → sealed: start=20240102, 无地板, 需 seal_study/purpose
    """
    import research_engine as RE
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    global _FLOOR_DATE, _FLOOR_IDX
    if end >= "20240101":
        _start = start or "20240102"
        _FLOOR_DATE = None   # 封存窗 = 纯2024-2025, 无预热无地板
        _fam = seal_study or "zscan_holdout_2425_gaps"  # check_holdout用family=study名查
    elif end >= "20230101":
        _start = start or "20200102"
        _FLOOR_DATE = "20220104"
        _fam = "zscan_v1"
    else:
        _start = start or "20200102"
        _FLOOR_DATE = None
        _fam = "zscan_v1"
    con = connect_ro()
    try:
        base = augment_base(RE.load_base(con, start=_start, end=end, family=_fam,
                                         seal_study=seal_study, seal_purpose=seal_purpose), con)
        import research_run as RR
        RR.add_pit_grids(base, con, _fam)
    finally:
        con.close()
    if _FLOOR_DATE is not None:
        ds = [str(d) for d in base["dates"]]
        _FLOOR_IDX = next(i for i, d in enumerate(ds) if d >= _FLOOR_DATE)
        log(f"[窗口修复] W3分段: 特征自{_start}预热, 统计自{_FLOOR_DATE}"
            f" (idx={_FLOOR_IDX}, T={base['T']})")
    else:
        _FLOOR_IDX = 0
    return base


def get_floor_idx():
    """当前统计地板索引（W2=0；W3=首个≥20220104的日期索引）。"""
    return _FLOOR_IDX


def conc_curve(score, fwd, universe, rng, anti=False):
    """一条因子的浓度曲线：每 K 一个 dict。anti=True 时取 Bottom-K（反浓度/排雷器）。
    统计自 _FLOOR_IDX 起（W3分段模式=20220104, W2=0 全窗）。"""
    T, N = score.shape
    rows = list(range(_FLOOR_IDX, T - H - 1, H))
    if anti:
        score = -score  # 反浓度：翻转分数，使 bottom 变 top
    # 池等权日收益（命中率基准）
    pool_ret = np.full(T, np.nan)
    for t in range(max(1, _FLOOR_IDX), T):
        m = universe[t]
        if m.sum() > 100:
            pool_ret[t] = np.nanmean(fwd[t][m]) if np.isfinite(fwd[t][m]).any() else np.nan

    # 每期每 K 的收益
    k_rets = {k: [] for k in K_GRID}
    k_hits = {k: [] for k in K_GRID}
    mc_rets = {k: [] for k in K_GRID}
    top30pct_idx_cache = {}

    for t in rows:
        m = universe[t] & np.isfinite(score[t]) & np.isfinite(fwd[t])
        if m.sum() < 50:
            continue
        idx = np.where(m)[0]
        sc = score[t, idx]
        order = np.argsort(-sc)  # 降序
        ranked = idx[order]
        fwd_vals = fwd[t, ranked]
        pr = pool_ret[t] if np.isfinite(pool_ret[t]) else 0.0

        # 池内前 30% 的索引（MC 用）
        n30 = max(int(len(ranked) * 0.3), K_GRID[-1])
        top30 = ranked[:n30]
        top30_fwd = fwd[t, top30]

        for k in K_GRID:
            # 确定性 Top-K
            kk = min(k, len(ranked))
            r_top = float(np.mean(fwd_vals[:kk])) - COST_RT
            k_rets[k].append(r_top)
            k_hits[k].append(1.0 if r_top > pr else 0.0)
            # MC：从前 30% 带内随机抽 k 只
            if len(top30) >= k:
                mc_samples = rng.choice(top30_fwd, size=(MC_N, k), replace=True)
                mc_means = np.mean(mc_samples, axis=1) - COST_RT
                mc_rets[k].append(mc_means)

    results = {}
    for k in K_GRID:
        r = np.array(k_rets[k])
        if len(r) == 0:
            results[k] = {"ann_ret": np.nan, "hit_rate": np.nan, "n_periods": 0}
            continue
        nav = np.cumprod(1 + r)
        peak = np.maximum.accumulate(nav)
        dd = float(np.max((peak - nav) / peak)) if len(nav) > 1 else 0.0
        mc = np.array(mc_rets[k])  # (periods, MC_N)
        mc_flat = mc.mean(axis=0)  # 每个 MC 路径的期均收益
        results[k] = {
            "ann_ret": float(np.mean(r) * PER_YEAR),
            "hit_rate": float(np.mean(k_hits[k])),
            "max_dd": dd,
            "n_periods": len(r),
            "mc_median": float(np.median(mc_flat) * PER_YEAR),
            "mc_p5": float(np.percentile(mc_flat, 5) * PER_YEAR),
            "mc_p95": float(np.percentile(mc_flat, 95) * PER_YEAR),
        }
    return results


def classify(conc):
    """浓度曲线类型标签（预登记 §4 机械分类）。"""
    r1 = conc.get(1, {}).get("ann_ret", np.nan)
    r10 = conc.get(10, {}).get("ann_ret", np.nan)
    r30 = conc.get(30, {}).get("ann_ret", np.nan)
    if all(np.isnan(x) for x in (r1, r10, r30)):
        return "N"
    if r1 > r10 + 0.05:
        return "T"  # tip-concentrated
    if r30 > r1 + 0.05:
        return "H"  # hump
    if all(x < 0 for x in (r1, r10, r30) if np.isfinite(x)):
        return "N"  # all negative
    return "F"  # flat


def passes_gate(conc):
    """预登记 §5：至少一个 K 满足三条。"""
    for k in K_GRID:
        d = conc.get(k, {})
        if (d.get("ann_ret", -9) > 0.05 and
                d.get("mc_p5", -9) > -0.15 and
                d.get("hit_rate", 0) > 0.52):
            return True, k
    return False, None


def load_1619_base_conc(study="zscan_1619_blindspots"):
    """1619 段装载(浓度版): 自建网格绕过 PITGrids 硬闭。
    时序: DECISION_FLOOR 先于 universe(09:5x 事故教训)。
    网格: augment_base(chfq/ohfq/amount) + 自建(turnover/raw_high/low/vol/touch_lu/
    mf_*/margin_*/bb_*) = 覆盖448因子所需白名单的全部键。
    内存安全: 逐网格构建即释放, 峰值=base(~2GB)+1个网格(~40MB)。"""
    import research_engine as RE
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    from vinf.alpha import evaluate as E
    from vinf.research.protocol import guard_range
    global _FLOOR_DATE, _FLOOR_IDX

    E.DECISION_FLOOR = "20160104"   # 必须在 default_universe 之前!
    _FLOOR_DATE = "20160104"       # 浓度统计地板=2016-01-04(预热2015-06起)
    _FLOOR_IDX = 0                  # 装载后计算实际索引

    # REVIEW_128: 1619段封存守卫(此前此连接无守卫)
    guard_range("20150601", "20191231", study=study, unseal=True,
                purpose="sealed_1619_backtest")
    con = connect_ro()
    try:
        base = augment_base(RE.load_base(
            con, start="20150601", end="20191231", family="zscan_v1",
            seal_study=study, seal_purpose="sealed_1619_backtest"), con)

        # ---- 自建网格(逐个构建+释放) ----
        import pandas as pd
        codes = list(base["codes"])
        ci = {c: j for j, c in enumerate(codes)}
        T, N = base["T"], base["N"]
        d0, d1 = str(base["dates"][0]), str(base["dates"][-1])
        di = {str(d): t for t, d in enumerate(base["dates"])}

        def grid(df, col):
            g = np.full((T, N), np.nan)
            ii = df.trade_date.astype(str).map(di).to_numpy()
            jj = df.ts_code.astype(str).str[:6].map(ci).to_numpy()
            m = ~pd.isna(ii) & ~pd.isna(jj)
            g[ii[m].astype(int), jj[m].astype(int)] = pd.to_numeric(df[col], errors="coerce").to_numpy()[m]
            return g

        ph = ",".join("?" * len(codes))
        suf = [f"{c}.SH" if c[0] == "6" else f"{c}.SZ" for c in codes]

        # 1. 日线基础
        daily = pd.read_sql_query(
            f"SELECT ts_code, trade_date, high, low, vol FROM daily WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
            con, params=suf + [d0, d1])
        base["raw_high"] = grid(daily, "high")
        base["raw_low"] = grid(daily, "low")
        base["raw_vol"] = grid(daily, "vol")
        del daily

        # 2. daily_basic → turnover_rate + volume_ratio
        db = pd.read_sql_query(
            f"SELECT ts_code, trade_date, turnover_rate, volume_ratio FROM daily_basic WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
            con, params=suf + [d0, d1])
        base["turnover_rate"] = grid(db, "turnover_rate")
        base["volume_ratio"] = grid(db, "volume_ratio")
        del db

        # 3. stk_limit → touch_lu
        stk = pd.read_sql_query(
            f"SELECT ts_code, trade_date, up_limit FROM stk_limit WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
            con, params=suf + [d0, d1])
        hi = base["raw_high"]
        up = grid(stk, "up_limit")
        ok = np.isfinite(hi) & np.isfinite(up)
        base["touch_lu"] = np.where(ok, (np.round(hi, 2) >= np.round(up, 2) - 1e-9).astype(float), np.nan)
        del stk, up, hi

        # 4. moneyflow → mf_buy/sell_*_amount (PIT: close_t, 无滞后)
        mf = pd.read_sql_query(
            f"SELECT ts_code, trade_date, buy_sm_amount, sell_sm_amount, buy_lg_amount, sell_lg_amount, buy_elg_amount, sell_elg_amount FROM moneyflow WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
            con, params=suf + [d0, d1])
        # G22修复(2026-10-16): batch3的mf_*因子读mf_前缀键(PITGrids.moneyflow同口径,万元原样)
        for col in mf.columns[2:]:
            base["mf_" + col] = grid(mf, col)
        del mf

        # 5. margin_detail → margin_rzye_lag/rzmre_lag (沪滞后1/深滞后2交易日)
        md = pd.read_sql_query(
            f"SELECT ts_code, trade_date, rzye, rzmre FROM margin_detail WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
            con, params=suf + [d0, d1])
        for col, key in [("rzye", "margin_rzye_lag"), ("rzmre", "margin_rzmre_lag")]:
            g = grid(md, col)
            # 沪市滞后1日, 深市滞后2日: 按代码前缀shift
            sh = np.array([c[0] == '6' for c in codes])
            lagged = np.full_like(g, np.nan)
            lagged[1:, sh] = g[:-1, sh]   # SH: shift 1
            lagged[2:, ~sh] = g[:-2, ~sh]  # SZ: shift 2
            base[key] = lagged
            del g, lagged
        del md

        # 6. top_list → bb_* (batch3's attach_grids 逻辑, 但直接内联)
        tl = pd.read_sql_query(
            f"SELECT ts_code, trade_date, net_amount, amount FROM top_list WHERE trade_date>=? AND trade_date<=?",
            con, params=[d0, d1])
        if len(tl) > 0:
            tl["net_amount"] = pd.to_numeric(tl["net_amount"], errors="coerce")
            tl["amount"] = pd.to_numeric(tl["amount"], errors="coerce")
            tl["nb"] = tl.net_amount / tl.amount.replace(0, np.nan)
            tl["f"] = 1.0
            tl["sd"] = (tl.net_amount < 0).astype(float)
            for key, col in (("bb_flag", "f"), ("bb_net", "nb"), ("bb_sell_dom", "sd")):
                g = np.full((T, N), np.nan)
                tc = tl["ts_code"].astype(str).str[:6]
                rr = tl["trade_date"].astype(str)
                m = tc.isin(ci) & rr.isin(di)
                ii = rr[m].map(di).to_numpy()
                jj = tc[m].map(ci).to_numpy()
                g[ii, jj] = tl[col][m].astype(float).to_numpy()
                g[1:] = g[:-1]  # PIT前移
                g[0] = np.nan
                base[key] = g
        del tl

        # 7. G21(2026-10-16): forecast/express → ev_yoy_ann (PIT语义: 公告日次一交易行生效)
        #    快报 yoy_net_profit 优先(src=1), 无快报用预告 p_change_min(src=0); 同日取src大的
        ev = np.full((T, N), np.nan)
        src = np.full((T, N), -1.0)
        parts_ev = []
        try:
            d0_ann = str(int(d0[:4]) - 1) + d0[4:]  # 窗口前1年起(覆盖跨窗公告)
            fc = pd.read_sql_query(
                "SELECT ts_code, ann_date, p_change_min FROM forecast WHERE ann_date>=? AND ann_date<=?",
                con, params=[d0_ann, d1])
            if len(fc) > 0:
                parts_ev.append(pd.DataFrame({"tc": fc["ts_code"].astype(str).str[:6],
                                              "ann": fc["ann_date"].astype(str),
                                              "v": pd.to_numeric(fc["p_change_min"], errors="coerce"),
                                              "s": 0.0}))
            ex = pd.read_sql_query(
                "SELECT ts_code, ann_date, yoy_net_profit FROM express WHERE ann_date>=? AND ann_date<=?",
                con, params=[d0_ann, d1])
            if len(ex) > 0:
                parts_ev.append(pd.DataFrame({"tc": ex["ts_code"].astype(str).str[:6],
                                              "ann": ex["ann_date"].astype(str),
                                              "v": pd.to_numeric(ex["yoy_net_profit"], errors="coerce"),
                                              "s": 1.0}))
        except Exception as e:
            log(f"[1619] ev_yoy_ann 读取失败(表缺): {repr(e)[:60]}")
        if parts_ev:
            evdf = pd.concat(parts_ev, ignore_index=True)
            evdf = evdf[evdf["v"].notna()].reset_index(drop=True)
            ds_sorted = np.array(sorted(di.keys()))  # 窗口交易日升序
            anns = evdf["ann"].to_numpy()
            # ann → 次一交易日的字符串(二分): 公告日t收盘后公告, t+1开盘可用
            idx = np.searchsorted(ds_sorted, anns, side="right")
            nxt = np.where(idx < len(ds_sorted), ds_sorted[np.minimum(idx, len(ds_sorted) - 1)], "")
            # G18修复(2026-10-16): 全程numpy掩码——pandas Series索引对齐曾致Unalignable崩溃
            tc_arr = evdf["tc"].to_numpy()
            m = np.isin(tc_arr, list(ci.keys())) & np.isin(nxt, list(di.keys())) & (nxt != "")
            nxt_m = nxt[m]
            tc_m = tc_arr[m]
            ii = np.array([di[x] for x in nxt_m])
            jj = np.array([ci[x] for x in tc_m])
            vv = evdf["v"].to_numpy()[m]
            ss = evdf["s"].to_numpy()[m]
            for t, j, v, s in zip(ii, jj, vv, ss):
                if s >= src[t, j]:   # 同格快报覆盖预告
                    ev[t, j] = v
                    src[t, j] = s
            del evdf
        base["ev_yoy_ann"] = ev
        n_ev = int(np.isfinite(ev).sum())
        log(f"[1619] ev_yoy_ann 网格: {n_ev} 个事件格")

        log(f"[1619] 自建网格完成: raw_h/l/v + turnover + vol_ratio + touch_lu "
            f"+ mf(6) + margin(2) + bb(3) + ev_yoy_ann = {sum(1 for k in base if k not in ('T','N','dates','codes'))}个网格")
    finally:
        con.close()

    # 统计地板索引
    ds = [str(d) for d in base["dates"]]
    _FLOOR_IDX = next((i for i, d in enumerate(ds) if d >= "20160104"), 0)
    log(f"[1619] base T={base['T']} {ds[0]}..{ds[-1]} | 统计地板 idx={_FLOOR_IDX} ({ds[_FLOOR_IDX]})")
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["w2", "w3", "sealed", "sealed1619"], default="w2")
    ap.add_argument("--anti", action="store_true", help="反浓度：Bottom-K 亏损稳定性（排雷器发现）")
    ap.add_argument("--seal-study", default="zscan_1619_blindspots",
                    help="1619封存条目名(池耗尽时换r2/r3)")
    a = ap.parse_args()
    t0 = time.time()

    if a.stage == "sealed1619":
        end = "20191231"
        base = load_1619_base_conc(study=a.seal_study)
    elif a.stage == "sealed":
        end = "20251231"
        seal_kw = {"seal_study": "zscan_holdout_2425_gaps",
                   "seal_purpose": "holdout_2425"}
        base = load_base(end, **seal_kw)
    else:
        end = "20211231" if a.stage == "w2" else "20231229"
        base = load_base(end)
    log(f"base: T={base['T']} {base['dates'][0]}..{base['dates'][-1]}")

    from vinf.alpha import evaluate as E
    U = E.default_universe(base)
    fwd = E.forward_returns(base, H, seal_to=end)

    from vinf.alpha.library import LIB_REGISTRY, load_all
    from vinf.alpha.zscan_strata import STRATA_REGISTRY
    from vinf.alpha.zscan_technical import TECH_REGISTRY
    from vinf.alpha.zscan_batch3 import BATCH3_REGISTRY, attach_grids as b3_attach
    load_all()
    b3_attach(base, "zscan_conc_w2_regen")   # REVIEW_127: family必传(红线9); 幂等
    all_reg = {**LIB_REGISTRY, **STRATA_REGISTRY, **TECH_REGISTRY, **BATCH3_REGISTRY}

    # 102 条因子名单
    frozen = {}
    frozen.update(json.load(open(os.path.join(OUT_DIR, "zscan_frozen_signs.json"), encoding="utf-8")))
    frozen.update(json.load(open(os.path.join(OUT_DIR, "zscan_strata_frozen_signs.json"), encoding="utf-8")))

    w2_lib = {}
    for fn in ("zscan_lib_w2.jsonl", "zscan_tech_w2.jsonl"):
        fp = os.path.join(OUT_DIR, fn)
        if os.path.exists(fp):
            w2_lib.update({json.loads(l)["name"]: json.loads(l) for l in open(fp, encoding="utf-8")})
    w2_st = {json.loads(l)["name"]: json.loads(l) for l in open(os.path.join(OUT_DIR, "zscan_strata_w2.jsonl"), encoding="utf-8")}
    w2_all = {**w2_lib, **w2_st}
    survivors = [n for n, r in w2_all.items() if r["status"] in ("keep", "sign_flip")]
    # 全量 409 条（用户 2026-10-16 指示：不用 IC 截断，避免选样偏差）
    eliminated = sorted(w2_all.items(), key=lambda x: -abs(x[1].get("ic_mean", 0)))
    eliminated = [n for n, r in eliminated if r["status"] == "weak"]
    names = list(dict.fromkeys(survivors + eliminated))
    # 批次3增量: 新因子无L/S历史, 直接并入迭代集(2026-10-15)
    from vinf.alpha.zscan_batch3 import BATCH3_REGISTRY as _B3
    names += [n for n in _B3 if n not in set(names)]
    log(f"因子: {len(survivors)} 存活 + {len(eliminated)} 淘汰全量"
        f" + {len(_B3)} 批次3 = {len(names)} 条")

    rng = np.random.default_rng(MC_SEED)
    suffix = "_anti" if a.anti else ""
    out_path = os.path.join(OUT_DIR, f"zscan_conc_{a.stage}{suffix}.jsonl")
    done = set()
    if os.path.exists(out_path):
        # G28修复: error行不算完成, 断点续跑时重试它们
        done = {json.loads(l)["name"] for l in open(out_path, encoding="utf-8")
                if "error" not in json.loads(l)}
        log(f"断点续跑：已完成 {len(done)}")

    fh = open(out_path, "a", encoding="utf-8")
    for i, n in enumerate(names):
        if n in done or n not in all_reg:
            continue
        try:
            x = all_reg[n].compute(base).astype(np.float32)
            d = int(frozen.get(n, 1))
            score = np.where(np.isfinite(x), x * d, np.nan)
            conc = conc_curve(score, fwd, U, rng, anti=a.anti)
            ctype = classify(conc)
            passed, best_k = passes_gate(conc)
            row = {"name": n, "stage": a.stage, "type": ctype, "passed": passed, "best_k": best_k,
                   "conc": {str(k): v for k, v in conc.items()}}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            del x, score
            gc.collect()
        except Exception as e:
            fh.write(json.dumps({"name": n, "stage": a.stage, "error": repr(e)[:150]}, ensure_ascii=False) + "\n")
            fh.flush()
        if (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(names)} ({time.time() - t0:.0f}s)")

    fh.close()
    # 汇总
    rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
    from collections import Counter
    tc = Counter(r.get("type", "?") for r in rows)
    np_ = sum(1 for r in rows if r.get("passed"))
    log(f"浓度曲线: {dict(tc)}；通过 {np_}/{len(rows)}；总耗时 {time.time() - t0:.0f}s")
    log(f"输出 → {out_path}")


if __name__ == "__main__":
    main()
