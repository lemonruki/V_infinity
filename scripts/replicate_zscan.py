# -*- coding: utf-8 -*-
"""ZSCAN 结果的独立复算（任务一）。真实数据由 Zcode 在本机运行；云端只用合成数据测试。

    python scripts/replicate_zscan.py --out <新目录> [--config <配置>] [--objects a191_095,a158_MAX60,...]
                                      [--eliminated 名称:方向:来源,名称:方向:来源,名称:方向:来源]
                                      [--panels <面板目录>] [--data local|snapshot:<快照目录>]

独立性：不导入、也不复制任何 zscan_* 代码（运行结束前检查 sys.modules，发现 zscan 模块直接失败）。
标签、股票池、调仓、扣费、超额和参数规则都在本文件里按规格原文重写：
- 数据：只经带 S10 守卫的接口读（research_engine.load_base + engine2.augment_base + PITGrids，或设计期快照），
  family 固定为 replicate_zscan_2023，日期固定 20200102–20231229；读到窗口外的日期直接报错。
- 标签（CLAUDE.md 第 3 节第 6 条）：t 日收盘决策，t+1 开盘（后复权 ohfq）买入，t+1+H 开盘卖出；
  t+1 停牌或开盘涨停 → 缺失；(t+1, t+1+H] 内退市 → −1；卖出日停牌 → 用此前最后一个收盘价（chfq）估值。
- 股票池（第 7 条，逐日 PIT，含已退市股）：主板、非 ST、非 S 前缀、当天有成交、原价收盘 ≥ 2 元、总市值 ≥ 10 亿。
- 组合：每 H 天调仓，前 K 名（只从当天股票池里选）等权，标签缺失的名额空着（不顺延补位）；
  全部 H 个相位（起点偏移 0..H−1）各跑一遍。费率取 research_engine 的 FEE、STAMP，滑点默认 0.001
  （买 FEE+滑点，卖 FEE+STAMP+滑点，往返 0.3%），只对换手部分收费。
- 超额 = 组合扣费年化 − 同一 H、同一批调仓日的主板股票池等权年化（池子不扣费）。
- H：只在 W2 上按 R-20261018-02/03 的规则（平区间取中心、朝衰减较慢一侧偏一档）从
  {5,10,15,20,30,40,60} 里选，指标 = 该 K 的最差相位超额；W3 只在选出的 H 上算、只报告。
判定性数字全部写进输出目录的 result.json（附 sha256）。不登记试验、不写任何生产文件。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

FAMILY = "replicate_zscan_2023"
START, END = "20200102", "20231229"
WINDOWS = {"W2": ("20200102", "20211231"), "W3": ("20220104", "20231229")}
H_GRID = (5, 10, 15, 20, 30, 40, 60)
KS = (10, 30)
SLIP = 0.001
ANN_DAYS = 243
PX_MIN, MV_MIN_WAN = 2.0, 100000.0          # 原价 2 元；total_mv 单位万元，10 亿 = 100000 万元
N_ELIMINATED = 3
OBJECT_ORDER = ("a191_095", "a158_MAX60", "family_strata", "L1", "eliminated")
SOURCES = ("library", "registry", "panel")
DEFAULT_CONFIG = os.path.join(ROOT, "docs", "zscan", "REPLICATE_ZSCAN_CONFIG.json")
PROD_DIR = r"D:\stockdb\vinf_factors"


# ---------------------------------------------------------------- 费率

def fees(slip=SLIP):
    """(买入费率, 卖出费率)，FEE、STAMP 取自 research_engine（与其口径一致）。"""
    from research_engine import FEE, STAMP
    return FEE + slip, FEE + STAMP + slip


# ---------------------------------------------------------------- 股票池与标签

def is_main_board(codes):
    """主板：不是创业板（30）、科创板（68）、北交所（4/8/92）。"""
    c = np.asarray(codes).astype(str)
    other = np.char.startswith(c, "30") | np.char.startswith(c, "68") | np.char.startswith(c, "4") \
        | np.char.startswith(c, "8") | np.char.startswith(c, "92")
    return ~other


def pool_mask(base):
    """T×N 布尔：当天在主板等权股票池里（只用 t 日及以前已知的信息）。"""
    with np.errstate(invalid="ignore"):
        ok = (np.asarray(base["traded"], bool)
              & ~np.asarray(base["st"], bool)
              & ~np.asarray(base["s_prefix"], bool)
              & ~np.asarray(base["delist"], bool)
              & (np.nan_to_num(np.asarray(base["amount"], float)) > 0)
              & (np.nan_to_num(np.asarray(base["raw_close"], float)) >= PX_MIN)
              & (np.nan_to_num(np.asarray(base["total_mv"], float)) >= MV_MIN_WAN))
    return ok & is_main_board(base["codes"])[None, :]


def _ffill_rows(x):
    """沿时间向前填充（只用过去的值）。"""
    x = np.asarray(x, float)
    idx = np.where(np.isfinite(x), np.arange(x.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return x[idx, np.arange(x.shape[1])[None, :]]       # 第 0 行之前没有值的仍是 NaN


def labels(base, h):
    """R[t, j]：t 日收盘决策、t+1 开盘买入、t+1+h 开盘卖出的收益。没有足够持有期的行全 NaN。"""
    T = base["T"]
    o = np.asarray(base["ohfq"], float)
    traded = np.asarray(base["traded"], bool)
    lu_open = np.asarray(base["limit_up_open"], bool)
    delist = np.asarray(base["delist"], bool)
    last_close = _ffill_rows(base["chfq"])
    R = np.full(o.shape, np.nan)
    n = T - 1 - h
    if n <= 0:
        return R
    e = np.arange(1, n + 1)                     # 买入日 t+1
    x = e + h                                   # 卖出日 t+1+h
    p_in = o[e]
    buy_ok = traded[e] & ~lu_open[e] & np.isfinite(p_in) & (p_in > 0) & ~delist[e]
    sell_open = traded[x] & np.isfinite(o[x])
    p_out = np.where(sell_open, o[x], last_close[x - 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p_out / np.where(buy_ok, p_in, 1.0) - 1.0
    r = np.where(delist[x] & ~delist[e], -1.0, r)
    R[:n] = np.where(buy_ok, r, np.nan)
    return R


# ---------------------------------------------------------------- 打分

def rank_pct(x, universe):
    """逐日截面百分位（平均名次 / 有效数，取值 (0, 1]）；只在 universe 内、有限值上排。"""
    import pandas as pd
    v = np.where(universe & np.isfinite(x), x, np.nan)
    return pd.DataFrame(v).rank(axis=1, pct=True, method="average").to_numpy(float)


def rank_universe(base, kind):
    if kind == "all_a":                         # base 已不含北交所：全 A 股当天有成交的
        return np.asarray(base["traded"], bool)
    if kind == "pool":
        return pool_mask(base)
    raise ValueError(f"rank_universe 只能是 all_a / pool：{kind!r}")


def load_panel(name, panels_dir, base):
    """Zcode 提供的 T×N 面板（npz：values、dates、codes），按日期与代码对齐到 base。"""
    if not panels_dir:
        raise ValueError(f"{name} 的来源是 panel，但没有给 --panels")
    p = os.path.join(panels_dir, f"{name}.npz")
    with np.load(p, allow_pickle=False) as z:
        vals = np.asarray(z["values"], float)
        dates = [str(d) for d in z["dates"]]
        codes = [str(c) for c in z["codes"]]
    if vals.shape != (len(dates), len(codes)):
        raise ValueError(f"面板 {p} 的形状 {vals.shape} 与 dates/codes 不符")
    if dates and (min(dates) < START or max(dates) > END):
        raise ValueError(f"面板 {p} 的日期越界 [{min(dates)}, {max(dates)}]，只允许 {START}–{END}")
    di = {d: t for t, d in enumerate(base["dates"])}
    ci = {c: j for j, c in enumerate(base["codes"])}
    tt = np.array([di.get(d, -1) for d in dates])
    jj = np.array([ci.get(c, -1) for c in codes])
    out = np.full((base["T"], base["N"]), np.nan)
    rt, rj = tt >= 0, jj >= 0
    out[np.ix_(tt[rt], jj[rj])] = vals[np.ix_(rt, rj)]
    with open(p, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return out, {"path": p, "sha256": sha, "dates_matched": int(rt.sum()), "dates_total": len(dates),
                 "codes_matched": int(rj.sum()), "codes_total": len(codes)}


def factor_values(name, source, base, panels_dir, prov):
    if source == "library":
        from vinf.alpha import library as L
        L.load_all()
        if name not in L.LIB_REGISTRY:
            raise KeyError(f"因子库里没有 {name}")
        v = L.LIB_REGISTRY[name].compute(base)
    elif source == "registry":
        import export_registry
        from vinf.alpha import registry as R
        export_registry.load_all_features()
        v = R.get(name).compute(base)
    elif source == "panel":
        v, info = load_panel(name, panels_dir, base)
        prov.setdefault("panels", {})[name] = info
    else:
        raise ValueError(f"未知来源 {source!r}（只能是 {SOURCES}）")
    v = np.asarray(v, float).copy()
    v[~np.isfinite(v)] = np.nan
    return v


def build_scores(spec, base, panels_dir, universe, prov):
    """返回 dict：factor / composite → {"score"}；filter → {"excluded"}。"""
    kind = spec["kind"]
    if kind == "factor":
        return {"score": spec["sign"] * factor_values(spec["name"], spec["source"], base, panels_dir, prov)}
    comps = spec["components"]
    if kind == "composite":
        acc = np.zeros((base["T"], base["N"]))
        cnt = np.zeros((base["T"], base["N"]))
        for c in comps:
            r = rank_pct(c["sign"] * factor_values(c["name"], c["source"], base, panels_dir, prov), universe)
            ok = np.isfinite(r)
            acc[ok] += r[ok]
            cnt += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"score": np.where(cnt > 0, acc / np.where(cnt > 0, cnt, 1), np.nan)}
    if kind == "filter":
        ex = np.zeros((base["T"], base["N"]), bool)
        for c in comps:
            r = rank_pct(c["sign"] * factor_values(c["name"], c["source"], base, panels_dir, prov), universe)
            ex |= np.isfinite(r) & (r <= spec["cut"])
        return {"excluded": ex}
    raise ValueError(f"未知对象类型 {kind!r}")


def topk_sets(score, pool, k):
    """每个决策日：股票池内、分数有限的前 k 名（同分按代码顺序）。"""
    out = []
    for t in range(score.shape[0]):
        s = np.where(pool[t] & np.isfinite(score[t]), score[t], np.nan)
        idx = np.flatnonzero(np.isfinite(s))
        if len(idx) > k:
            order = np.argsort(-s[idx], kind="stable")
            idx = np.sort(idx[order[:k]])
        out.append(idx)
    return out


def filter_sets(excluded, pool):
    keep = [np.flatnonzero(pool[t] & ~excluded[t]) for t in range(pool.shape[0])]
    drop = [np.flatnonzero(pool[t] & excluded[t]) for t in range(pool.shape[0])]
    return keep, drop


# ---------------------------------------------------------------- 回测（单个相位）

def _ann(nav, days):
    if days <= 0 or not np.isfinite(nav) or nav <= 0:
        return float("nan") if days <= 0 else -1.0
    return float(nav ** (ANN_DAYS / days) - 1.0)


def run_phase(sets, R, pool, decisions, h, buy, sell, *, charge=True):
    """decisions：升序的决策日下标（相邻相差 h）。返回该相位的统计。"""
    nav = navg = navp = 1.0
    prev = set()
    n_sel = n_miss = 0
    held, turn = [], []
    for t in decisions:
        sel = np.asarray(sets[t], int)
        r = R[t, sel]
        ok = np.isfinite(r)
        cur = set(sel[ok].tolist())
        n_sel += len(sel)
        n_miss += int((~ok).sum())
        sold = len(prev - cur) / len(prev) if prev else 0.0
        bought = len(cur - prev) / len(cur) if cur else 0.0
        gross = float(r[ok].mean()) if cur else 0.0
        if charge:
            nav *= (1.0 - sell * sold) * (1.0 - buy * bought)
        nav *= 1.0 + gross
        navg *= 1.0 + gross
        pr = R[t, pool[t]]
        pr = pr[np.isfinite(pr)]
        navp *= 1.0 + (float(pr.mean()) if len(pr) else 0.0)
        held.append(len(cur))
        turn.append(0.5 * (sold + bought))
        prev = cur
    if prev and charge:
        nav *= 1.0 - sell
    days = (decisions[-1] + 1 + h) - (decisions[0] + 1) if len(decisions) else 0
    a_net, a_pool = _ann(nav, days), _ann(navp, days)
    return {"n_periods": len(decisions), "days": int(days), "ann_net": a_net, "ann_gross": _ann(navg, days),
            "ann_pool": a_pool, "excess": a_net - a_pool,
            "avg_held": float(np.mean(held)) if held else 0.0,
            "missing_rate": n_miss / n_sel if n_sel else float("nan"),
            "avg_turnover": float(np.mean(turn)) if turn else float("nan")}


def window_index(dates, window):
    d = np.asarray(dates).astype(str)
    lo = int(np.searchsorted(d, window[0], "left"))
    hi = int(np.searchsorted(d, window[1], "right")) - 1
    return lo, hi


def phase_decisions(first, hi, h, p):
    """相位 p：决策日 first+p, first+p+h, …，要求卖出日 t+1+h ≤ hi（不越出窗口）。"""
    return list(range(first + p, hi - h, h))


def first_decision(sets, lo, hi, need):
    for t in range(lo, hi + 1):
        if len(sets[t]) >= need:
            return t
    return None


def evaluate(sets, R, pool, dates, window, h, buy, sell, need):
    """全部 h 个相位；返回最差相位与均值。need：开始调仓所需的最少可选只数（因子预热期内不调仓）。"""
    lo, hi = window_index(dates, window)
    first = first_decision(sets, lo, hi, need)
    if first is None:
        return {"status": "NO_DECISION_DAY", "window": list(window)}
    phases = []
    for p in range(h):
        dec = phase_decisions(first, hi, h, p)
        if dec:
            st = run_phase(sets, R, pool, dec, h, buy, sell)
            st.update(phase=p, first_decision=str(dates[dec[0]]), last_exit=str(dates[dec[-1] + 1 + h]))
            phases.append(st)
    if not phases:
        return {"status": "NO_PHASE", "window": list(window)}
    ex = [x["excess"] for x in phases]
    net = [x["ann_net"] for x in phases]
    worst = int(np.argmin(ex))
    return {"status": "OK", "window": list(window), "first_decision": str(dates[first]),
            "n_phases": len(phases), "worst_phase_excess": float(min(ex)), "mean_phase_excess": float(np.mean(ex)),
            "worst_phase": phases[worst]["phase"], "worst_phase_ann_net": float(min(net)),
            "mean_phase_ann_net": float(np.mean(net)), "worst_excess_phase_ann_pool": phases[worst]["ann_pool"],
            "phases": phases}


# ---------------------------------------------------------------- 参数规则（R-20261018-02/03）

def pick_h(grid, values):
    """平区间 = 含最大值、每档都 ≥ max(0, 0.5×最大值) 的最长连续档；没有正值 → None。
    奇数档取中心并朝衰减较慢一侧偏一档（仍在区间内）；偶数档取两中心中靠慢侧的一档，没有慢侧取较小的一档。
    慢侧 = 区间外紧邻一档指标较高的一侧；区间碰到网格边界（或两侧相等、有缺值）不偏。返回 (H, 过程记录)。"""
    v = np.array([np.nan if x is None else float(x) for x in values])
    trace = {"grid": list(grid), "values": [None if not np.isfinite(x) else float(x) for x in v]}
    if not np.isfinite(v).any() or np.nanmax(v) <= 0:
        trace["reason"] = "没有正值，不选"
        return None, trace
    m = int(np.nanargmax(v))
    thr = max(0.0, 0.5 * float(v[m]))
    ok = np.isfinite(v) & (v >= thr)
    lo = hi = m
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    while hi + 1 < len(v) and ok[hi + 1]:
        hi += 1
    slow = 0                                    # −1 = 左侧慢，+1 = 右侧慢，0 = 不偏
    if lo - 1 >= 0 and hi + 1 < len(v) and np.isfinite(v[lo - 1]) and np.isfinite(v[hi + 1]):
        slow = -1 if v[lo - 1] > v[hi + 1] else 1 if v[hi + 1] > v[lo - 1] else 0
    n = hi - lo + 1
    if n % 2 == 1:
        c = lo + n // 2
        if n > 1:
            c += slow
    else:
        c = lo + n // 2 if slow == 1 else lo + n // 2 - 1
    trace.update(peak=grid[m], threshold=thr, flat=[grid[lo], grid[hi]], n_flat=n, slow_side=slow,
                 picked=grid[c], picked_is_peak=bool(c == m))
    return grid[c], trace


# ---------------------------------------------------------------- 配置

def parse_eliminated(text):
    out = []
    for item in [s.strip() for s in (text or "").split(",") if s.strip()]:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"--eliminated 每项写成 名称:方向:来源，收到 {item!r}")
        name, sign, src = parts
        out.append({"name": name, "sign": int(sign), "source": src})
    return out


def resolve_objects(cfg, wanted, eliminated):
    """展开要跑的对象；缺项（名称、方向、来源未填）一律在读数据之前报错。"""
    objs, problems = {}, []
    conf = cfg.get("objects", {})

    def check_comp(owner, c):
        if not c.get("name"):
            problems.append(f"{owner}：成分缺名称")
        if c.get("sign") not in (1, -1):
            problems.append(f"{owner}/{c.get('name')}：方向必须是 +1 或 −1，现在是 {c.get('sign')!r}")
        if c.get("source") not in SOURCES:
            problems.append(f"{owner}/{c.get('name')}：来源必须是 {SOURCES} 之一，现在是 {c.get('source')!r}")

    for w in wanted:
        if w == "eliminated":
            if len(eliminated) != N_ELIMINATED:
                problems.append(f"被淘汰因子必须正好 {N_ELIMINATED} 个（由 Zcode 填入），现在 {len(eliminated)} 个")
            for c in eliminated:
                check_comp("eliminated", c)
                objs[f"elim:{c.get('name')}"] = {"kind": "factor", **c}
            continue
        spec = conf.get(w)
        if spec is None:
            problems.append(f"配置里没有对象 {w}")
            continue
        spec = dict(spec)
        if spec["kind"] == "factor":
            spec.setdefault("name", w)
            check_comp(w, spec)
        else:
            comps = spec.get("components")
            if not comps:
                problems.append(f"{w}：成分名单未填")
            for c in comps or []:
                check_comp(w, c)
            if spec["kind"] == "filter" and not (0 < float(spec.get("cut", 0)) < 1):
                problems.append(f"{w}：cut 必须在 (0, 1) 内")
        objs[w] = spec
    if problems:
        raise ValueError("配置不完整，未读任何数据：\n  " + "\n  ".join(problems))
    return objs


# ---------------------------------------------------------------- 数据

def _add_grids(base, con, family):
    from vinf.data.pit_grids import PITGrids
    g = PITGrids(con, [str(d) for d in base["dates"]], base["codes"], family=family)
    for part in (g.daily_hl(), g.daily_vol()):
        base.update({k: np.asarray(v, float) for k, v in part.items()})
    return base


def load_local(family):
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        con.execute("PRAGMA busy_timeout=30000")
        base = augment_base(load_base(con, start=START, end=END, family=family), con)
        _add_grids(base, con, family)
    finally:
        con.close()
    return base


def load_snapshot(path, family):
    from vinf.data import snapshot as S
    m = S.verify(path)
    base = S.load_base(path, family, manifest=m)
    con = S.connect(path, manifest=m)
    try:
        _add_grids(base, con, family)
    finally:
        con.close()
    return base


def check_base(base):
    d = [str(x) for x in base["dates"]]
    if not d or d[0] < START or d[-1] > END:
        raise ValueError(f"数据日期 [{d[0] if d else None}, {d[-1] if d else None}] 越出 {START}–{END}")
    if d != sorted(d):
        raise ValueError("数据日期不是升序")
    need = ("ohfq", "chfq", "traded", "limit_up_open", "delist", "st", "s_prefix",
            "amount", "raw_close", "total_mv", "codes")
    miss = [k for k in need if k not in base]
    if miss:
        raise KeyError(f"base 缺少 {miss}")


# ---------------------------------------------------------------- 主流程

def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git_head():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None


def zscan_modules():
    """已导入的 zscan_* 模块（按模块名最后一段的前缀判断；本脚本 replicate_zscan 不算）。"""
    return sorted(m for m in sys.modules if m.rsplit(".", 1)[-1].lower().startswith("zscan"))


def run_object(name, spec, base, pool, universe, labels_by_h, buy, sell, panels_dir, prov):
    sc = build_scores(spec, base, panels_dir, universe, prov)
    dates = base["dates"]
    res = {"spec": spec}
    if spec["kind"] == "filter":
        keep, drop = filter_sets(sc["excluded"], pool)
        w2 = {h: evaluate(keep, labels_by_h[h], pool, dates, WINDOWS["W2"], h, buy, sell, 1) for h in H_GRID}
        h_star, trace = pick_h(H_GRID, [w2[h].get("worst_phase_excess") for h in H_GRID])
        block = {"K": "pool_minus_excluded", "W2_grid": {str(h): _brief(w2[h]) for h in H_GRID},
                 "H_selected": h_star, "rule_trace": trace}
        if h_star is not None:
            block["W2"] = w2[h_star]
            block["W3"] = evaluate(keep, labels_by_h[h_star], pool, dates, WINDOWS["W3"], h_star, buy, sell, 1)
            block["excluded_group"] = {
                wn: _gross(drop, labels_by_h[h_star], pool, dates, WINDOWS[wn], h_star) for wn in ("W2", "W3")}
        res["K_all"] = block
        res["K10"] = res["K30"] = {"status": "NOT_APPLICABLE", "reason": "L1 是剔除规则，没有前 K 名；见 K_all"}
        return res
    for k in KS:
        sets = topk_sets(sc["score"], pool, k)
        w2 = {h: evaluate(sets, labels_by_h[h], pool, dates, WINDOWS["W2"], h, buy, sell, k) for h in H_GRID}
        h_star, trace = pick_h(H_GRID, [w2[h].get("worst_phase_excess") for h in H_GRID])
        block = {"W2_grid": {str(h): _brief(w2[h]) for h in H_GRID}, "H_selected": h_star, "rule_trace": trace}
        if h_star is None:
            block["status"] = "NO_H_SELECTED"
        else:
            block["status"] = "OK"
            block["W2"] = w2[h_star]
            block["W3"] = evaluate(sets, labels_by_h[h_star], pool, dates, WINDOWS["W3"], h_star, buy, sell, k)
        res[f"K{k}"] = block
    return res


def _brief(ev):
    keys = ("status", "worst_phase_excess", "mean_phase_excess", "worst_phase_ann_net", "mean_phase_ann_net",
            "first_decision", "n_phases")
    return {k: ev[k] for k in keys if k in ev}


def _gross(sets, R, pool, dates, window, h):
    """被剔除组的不扣费全相位超额（描述用）。"""
    lo, hi = window_index(dates, window)
    first = first_decision(sets, lo, hi, 1)
    if first is None:
        return {"status": "NO_DECISION_DAY"}
    ex = []
    for p in range(h):
        dec = phase_decisions(first, hi, h, p)
        if dec:
            ex.append(run_phase(sets, R, pool, dec, h, 0.0, 0.0, charge=False)["excess"])
    if not ex:
        return {"status": "NO_PHASE"}
    return {"status": "OK", "worst_phase_excess_gross": float(min(ex)), "mean_phase_excess_gross": float(np.mean(ex)),
            "n_phases": len(ex)}


def parse(argv=None):
    ap = argparse.ArgumentParser(description="ZSCAN 结果独立复算（family=replicate_zscan_2023，20200102–20231229）")
    ap.add_argument("--out", required=True, help="输出目录（必须是不存在的新目录，不能在生产目录下）")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="对象配置（默认 docs/zscan/REPLICATE_ZSCAN_CONFIG.json）")
    ap.add_argument("--objects", default=",".join(OBJECT_ORDER), help=f"逗号分隔，取自 {OBJECT_ORDER}")
    ap.add_argument("--eliminated", default=None,
                    help="被淘汰因子（Zcode 填）：名称:方向:来源，三项逗号分隔；不给则用配置里的 eliminated")
    ap.add_argument("--panels", default=None, help="来源为 panel 的因子面板目录（<名称>.npz：values、dates、codes）")
    ap.add_argument("--data", default="local", help="local（本机库）或 snapshot:<快照目录>")
    ap.add_argument("--slip", type=float, default=SLIP, help=f"单边滑点（默认 {SLIP}，往返合计 0.3%%）")
    return ap.parse_args(argv)


def main(argv=None, loader=None):
    a = parse(argv)
    out = os.path.abspath(a.out)
    if os.path.normcase(out).startswith(os.path.normcase(PROD_DIR)):
        sys.exit(f"输出目录不能在生产目录 {PROD_DIR} 下：{out}")
    if os.path.exists(out):
        sys.exit(f"输出目录已存在（只写新目录，不覆盖）：{out}")
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    wanted = [s.strip() for s in a.objects.split(",") if s.strip()]
    bad = [w for w in wanted if w not in OBJECT_ORDER]
    if bad:
        sys.exit(f"未知对象 {bad}，只能取 {OBJECT_ORDER}")
    try:
        elim = parse_eliminated(a.eliminated) if a.eliminated is not None else list(cfg.get("eliminated") or [])
        objs = resolve_objects(cfg, wanted, elim)
    except ValueError as e:
        sys.exit(str(e))
    buy, sell = fees(a.slip)
    t0 = time.time()
    if loader is None:
        from vinf.data.snapshot import parse_source
        snap = parse_source(a.data)
        loader = (lambda fam: load_snapshot(snap, fam)) if snap else load_local
    base = loader(FAMILY)
    check_base(base)
    print(f"[load] T={base['T']} N={base['N']} {base['dates'][0]}..{base['dates'][-1]} {time.time() - t0:.0f}s",
          flush=True)
    pool = pool_mask(base)
    universe = rank_universe(base, cfg.get("rank_universe", "all_a"))
    labels_by_h = {h: labels(base, h) for h in H_GRID}
    prov, results = {}, {}
    for name, spec in objs.items():
        t1 = time.time()
        results[name] = run_object(name, spec, base, pool, universe, labels_by_h, buy, sell, a.panels, prov)
        print(f"[obj] {name} {time.time() - t1:.0f}s", flush=True)
    zs = zscan_modules()
    if zs:
        sys.exit(f"检测到已导入的 zscan 模块 {zs}：复算不独立，不写结果")
    import research_engine
    import vinf
    delist = np.asarray(base["delist"], bool)
    ever_traded = np.asarray(base["traded"], bool).any(axis=0)
    meta = {
        "script": "scripts/replicate_zscan.py", "script_sha256": _sha(os.path.abspath(__file__)),
        "git_head": _git_head(), "config_path": os.path.abspath(a.config), "config_sha256": _sha(a.config),
        "family": FAMILY, "data": a.data, "dates": [str(base["dates"][0]), str(base["dates"][-1])],
        "T": int(base["T"]), "N": int(base["N"]),
        "n_codes_delisted_in_data": int((delist[-1] & ever_traded).sum()),
        "windows": WINDOWS, "H_grid": list(H_GRID), "K": list(KS), "fee_buy": buy, "fee_sell": sell,
        "slip": a.slip, "ann_days": ANN_DAYS, "rank_universe": cfg.get("rank_universe", "all_a"),
        "pool_rule": {"board": "main（非 30/68/4/8/92 开头）", "st": "exclude", "s_prefix": "exclude",
                      "traded": True, "amount_gt": 0, "raw_close_min": PX_MIN, "total_mv_min_wan": MV_MIN_WAN},
        "price": "后复权 ohfq 开盘买卖；停牌卖出用此前最后后复权收盘 chfq；股票池价格用原价 raw_close",
        "calendar": "base['dates']（load_base 的 daily 交易日并集，未与 trade_cal 核对）",
        "excess_definition": "组合扣费年化 − 同一批调仓日主板股票池等权（不扣费）年化；年化 = nav^(243/持有交易日) − 1",
        "h_rule": "R-20261018-02/03：只看 W2 的最差相位超额",
        "python": sys.executable, "vinf_file": vinf.__file__, "research_engine_file": research_engine.__file__,
        "zscan_modules_loaded": zs, "elapsed_s": round(time.time() - t0, 1), **prov,
    }
    os.makedirs(out)
    path = os.path.join(out, "result.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:     # 字节与平台无关，sha256 可复核
        json.dump(_clean({"meta": meta, "results": results}), f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, path)
    sha = _sha(path)
    with open(path + ".sha256.tmp", "w", encoding="utf-8") as f:
        f.write(f"{sha}  result.json\n")
    os.replace(path + ".sha256.tmp", path + ".sha256")
    print(f"[done] {path} sha256={sha}", flush=True)
    return path


def _clean(x):
    """转成严格 JSON：numpy 标量转 Python 数，NaN / inf 写成 null，dict 键转字符串。"""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


if __name__ == "__main__":
    main()
