# -*- coding: utf-8 -*-
"""C4 事件研究框架（给 E1–E15 用）。

口径（与项目时间约定一致）：
- 事件按公告日对齐：公告日 a 的下一个交易日 td 是“知道这件事后的第一个决策日”（与 C3a
  PIT 规则相同，盘后公告当天用不上）。成交在 td+1 开盘；td+1 停牌或开盘涨停 → 该事件剔除
  （买不进，红线 6）。
- 累计异常收益（CAR）按买入持有口径：事件股从 td+1 开盘到 td+1+h 开盘的收益，减去对照组同期
  收益的均值（BHAR）。价格用后复权开盘价 ohfq，窗口内停牌用最后有效价（不丢停牌期间的涨跌）；
  持有期内退市记 −1。h < 0 给出事件前的走势（td+1+h 到 td+1）。
- 对照组：同一 td、同行业、同市值档（当日股票池内总市值分档）、在股票池内、且在事件窗口
  附近自身没有事件的股票；对照股少于 min_controls 的事件剔除（不降级成全市场对照）。
- t 值：按日期聚类（同一 td 的事件先取平均，再对日期做 t 检验）；另在交易日历上对“每日平均
  CAR”序列算 evaluate.conservative_t（处理相邻日期持有期重叠），两者取绝对值较小者为主 t。
- 动量匹配（SO-20261012-02 第一阶段，mom_buckets > 0 时）：对照股另须与事件股在 td 日处于同一动量档
  （股票池内过去 mom_window 日收益 chfq[td] / chfq[td − mom_window] − 1 分档，只用 td 及以前的价格）；
  事件股动量缺失 → 剔除（计入 no_controls）。
- 聚类稳健 t（cluster_t=True 时）：事件层面的异常收益对常数回归，按日期与股票双向聚类的稳健标准误
  （Cameron–Gelbach–Miller：V = V_日期 + V_股票 − V_日期×股票，各维小样本修正 G/(G−1)；V ≤ 0 时取两个单向中较大者）；
  主 t 取 t_cluster、t_date、t_cons 中绝对值最小者。event_ar_study 是按开工令口径（1/5/10/20 日、市值 + 动量匹配、
  行业 = 当前截面并标注、聚类稳健 t）打包的入口。
- S10：family 必填，每次调用都登记 trials.register。决策日或出场日晚于 seal_to（默认
  SEAL3_TO=20231229）的部分一律为 NaN；seal_to 晚于封存线必须给 holdout_family 并通过
  check_holdout_access（一次性），与 model.walk_forward_predict 相同。
"""
import numpy as np
import pandas as pd

from .evaluate import default_universe, norm_dates, conservative_t

SEAL3_TO = "20231229"
DROP_REASONS = ("unknown_code", "after_window", "sealed", "entry_infeasible", "no_controls")
SW_NOTE = "行业 = 当前截面"        # sw_l1 不是 PIT（D-C8-5），用到时报告必须标注


def align_events(dates, codes, events):
    """events（DataFrame：code、ann_date）→ 每行的 (j, td)；对不上的给 -1。"""
    d = np.asarray(norm_dates(dates), dtype=object)
    ci = {str(c): j for j, c in enumerate(codes)}
    j = np.array([ci.get(str(c)[:6], -1) for c in events["code"]], int)
    ann = np.asarray([str(a) for a in events["ann_date"]], dtype=object)
    td = np.searchsorted(d, ann, side="right")          # 公告日的下一个交易日
    return j, td


def _ffill_limited(p, limit):
    return pd.DataFrame(p).ffill(limit=limit).to_numpy(copy=True)   # pandas 3：否则可能只读


def _guard(family, seal_to, holdout_family):
    if not family:
        raise ValueError("event_study 需要显式传 family（S10）")
    if seal_to is None or str(seal_to) > SEAL3_TO:
        if not holdout_family:
            raise PermissionError(f"seal_to={seal_to} 越过 S10 封存线 {SEAL3_TO}；"
                                  "必须传 holdout_family 并通过注册表（一次性）")
        from vinf.research.protocol import check_holdout_access
        check_holdout_access(str(holdout_family))


def event_study(base, events, *, family, name="event", horizons=(1, 5, 10, 20), pre=5,
                industry="base", size_buckets=5, universe=None, min_controls=5,
                seal_to=SEAL3_TO, holdout_family=None, primary_h=10, study="event_study",
                mom_buckets=0, mom_window=20, cluster_t=False, _trials_path=None):
    """返回结果字典（见 to_markdown）。industry：(T, N) 或 (N,) 的行业标签（整数或字符串；
    缺失用 None/NaN/-1）。默认 "base"：用 base["sw_l1"]（C8 的申万一级网格，PITGrids.industry），
    base 里没有时与 None 相同——对照组只按市值分档，结果里 control="size_only" 并提示。
    本机证实 sw_l1 只有当前截面（out_date 全空，2021 年以前按 2021 版回填），不是 PIT（D-C8-5）：
    用到 sw_l1 时结果的 industry_note = "行业 = 当前截面"，报告里同样标注。
    事件股在决策日没有行业标签时剔除（计入 no_controls）。"""
    _guard(family, seal_to, holdout_family)
    dates = norm_dates(base["dates"])
    T, N = base["T"], base["N"]
    U = default_universe(base) if universe is None else np.asarray(universe, bool)
    o = np.asarray(base["ohfq"], float)
    traded = np.asarray(base.get("traded", np.isfinite(o)), bool)
    lu_open = np.asarray(base.get("limit_up_open", np.zeros((T, N), bool)), bool)
    delist = np.asarray(base.get("delist", np.zeros((T, N), bool)), bool)
    H = max(horizons)
    P = _ffill_limited(np.where(traded, o, np.nan), H + pre + 1)
    P[delist] = np.nan
    seal_idx = len(dates) if seal_to is None else int(np.searchsorted(dates, str(seal_to), "right"))

    if isinstance(industry, str):
        if industry != "base":
            raise ValueError('industry 只能是 "base"、None 或行业标签数组')
        industry = base.get("sw_l1")
    from_sw = industry is not None and industry is base.get("sw_l1")
    ind = None if industry is None else np.asarray(industry, dtype=object)
    if ind is not None and ind.ndim == 1:
        ind = np.broadcast_to(ind, (T, N))
    mv = np.asarray(base["total_mv"], float)
    if mom_buckets:
        c = np.asarray(base["chfq"], float)
        mom = np.full((T, N), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            mom[mom_window:] = c[mom_window:] / c[:-mom_window] - 1.0      # 只用 td 及以前的价格

    j_ev, td_ev = align_events(dates, base["codes"], events)
    drops = {k: 0 for k in DROP_REASONS}
    ev_flag = np.zeros((T, N), bool)                     # 有事件的股票-日（用来排除对照）
    for j, td in zip(j_ev, td_ev):
        if j >= 0 and td < T:
            ev_flag[max(0, td - pre - H): min(T, td + H + 2), j] = True

    ks = sorted(set([-k for k in range(1, pre + 1)] + list(horizons)))
    rows = []
    for e, (j, td) in enumerate(zip(j_ev, td_ev)):
        if j < 0:
            drops["unknown_code"] += 1
            continue
        if td + 1 >= T:
            drops["after_window"] += 1
            continue
        if td + 1 >= seal_idx:
            drops["sealed"] += 1
            continue
        if not traded[td + 1, j] or lu_open[td + 1, j] or delist[td + 1, j]:
            drops["entry_infeasible"] += 1
            continue
        cand = U[td].copy()
        cand[j] = False
        cand &= ~ev_flag[td]
        cand &= traded[td + 1] & ~lu_open[td + 1] & ~delist[td + 1]
        bucket = _size_bucket(mv[td], U[td], size_buckets)
        cand &= bucket == bucket[j]
        if mom_buckets:
            mb = _size_bucket(mom[td], U[td], mom_buckets)                 # 同一套分档（池内分位）
            if not np.isfinite(mom[td, j]):
                drops["no_controls"] += 1
                continue
            cand &= mb == mb[j]
        if ind is not None:
            lab = ind[td, j]
            if lab is None or (isinstance(lab, float) and np.isnan(lab)) or lab == -1:
                drops["no_controls"] += 1
                continue
            cand &= ind[td] == lab
        if cand.sum() < min_controls:
            drops["no_controls"] += 1
            continue
        rec = {"j": int(j), "td": int(td), "date": dates[td], "n_controls": int(cand.sum())}
        entry = td + 1
        for k in ks:
            rec[k] = _bhar(P, delist, j, cand, entry, k, seal_idx)
        rows.append(rec)

    df = pd.DataFrame(rows)
    control = ("industry+size" if ind is not None else "size_only") + ("+momentum" if mom_buckets else "")
    res = {"name": name, "family": family, "n_input": int(len(events)), "n_used": int(len(df)),
           "drops": drops, "control": control, "size_buckets": size_buckets,
           "mom_buckets": mom_buckets, "mom_window": mom_window if mom_buckets else None,
           "cluster_t": bool(cluster_t), "min_controls": min_controls,
           "industry_note": SW_NOTE if from_sw else None,
           "horizons": list(horizons), "pre": pre, "primary_h": primary_h,
           "curve": {}, "by_year": {}, "seal_to": seal_to, "events": df}
    for k in ks:
        res["curve"][k] = _stats(df, k, T, abs(k), cluster_t)
    if len(df) and primary_h in df:
        yr = df["date"].str[:4]
        for y, g in df.groupby(yr):
            res["by_year"][y] = _stats(g, primary_h, T, primary_h, cluster_t)
    _register(res, dates, study, family, name, horizons, _trials_path)
    return res


def _size_bucket(mv_row, u_row, nb):
    """当日股票池内总市值分 nb 档（0 = 最小）；池外为 -1。"""
    out = np.full(mv_row.shape, -1)
    m = u_row & np.isfinite(mv_row)
    if m.sum() < nb:
        return out
    q = np.quantile(mv_row[m], np.linspace(0, 1, nb + 1)[1:-1])
    out[np.isfinite(mv_row)] = np.searchsorted(q, mv_row[np.isfinite(mv_row)], side="right")
    return out


def _cum(P, delist, j_idx, a, b):
    """从 a 行开盘到 b 行开盘的收益（b > a）；b 之前（含）已退市 → −1。j_idx 可为整数或布尔掩码。"""
    pa, pb = P[a, j_idx], P[b, j_idx]
    dl = delist[b, j_idx] & ~delist[a, j_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = pb / pa - 1.0
    return np.where(dl, -1.0, r)


def _bhar(P, delist, j, cand, entry, k, seal_idx):
    if k == 0:
        return 0.0
    if k > 0:
        a, b = entry, entry + k
        if b >= P.shape[0] or b >= seal_idx:
            return np.nan                                 # 出场日晚于封存线 → 缺失
    else:
        a, b = entry + k, entry
        if a < 0:
            return np.nan
    re = _cum(P, delist, j, a, b)
    rc = _cum(P, delist, cand, a, b)
    rc = rc[np.isfinite(rc)]
    if not np.isfinite(re) or len(rc) == 0:
        return np.nan
    return float(re - rc.mean())


def cluster_t2(x, g1, g2):
    """均值的双向聚类稳健 t（Cameron–Gelbach–Miller）。x：事件层面的值；g1、g2：两个聚类维度的标签。
    V = V_g1 + V_g2 − V_g1×g2，各维小样本修正 G/(G−1)；V ≤ 0 时取两个单向方差中较大者。少于 2 个簇 → NaN。"""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return np.nan
    e = x - x.mean()
    d = pd.DataFrame({"e": e, "a": np.asarray(g1), "b": np.asarray(g2)})

    def v(keys):
        s = d.groupby(keys)["e"].sum().to_numpy()
        G = len(s)
        return (G / (G - 1.0) if G > 1 else np.nan) * float((s ** 2).sum()) / n ** 2, G
    va, ga = v("a")
    vb, gb = v("b")
    vab, _ = v(["a", "b"])
    if ga < 2 or gb < 2:
        return np.nan
    V = va + vb - vab
    if not np.isfinite(V) or V <= 0:
        V = max(va, vb)
    return float(x.mean() / np.sqrt(V)) if V > 0 else np.nan


def _stats(df, k, T, h, cluster=False):
    empty = {"mean": np.nan, "t_date": np.nan, "t_cons": np.nan, "t": np.nan,
             "n_events": 0, "n_dates": 0}
    if cluster:
        empty["t_cluster"] = np.nan
    if not len(df) or k not in df:
        return empty
    x = df[["td", "j", k]].dropna() if "j" in df else df[["td", k]].dropna()
    if not len(x):
        return empty
    by_date = x.groupby("td")[k].mean()
    n = len(by_date)
    sd = by_date.std(ddof=1) if n > 1 else np.nan
    t_date = float(by_date.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else np.nan
    series = np.full(T, np.nan)
    series[by_date.index.to_numpy()] = by_date.to_numpy()
    t_cons = float(conservative_t(series, max(int(h), 1))) if n > 2 else np.nan
    cands = [t_date, t_cons]
    out = {}
    if cluster:
        out["t_cluster"] = cluster_t2(x[k].to_numpy(float), x["td"].to_numpy(), x["j"].to_numpy())
        cands.append(out["t_cluster"])
    ts = [v for v in cands if np.isfinite(v)]
    t = min(ts, key=abs) if ts else np.nan
    return {"mean": float(x[k].mean()), "t_date": t_date, "t_cons": t_cons, "t": t,
            "n_events": int(len(x)), "n_dates": int(n), **out}


def _register(res, dates, study, family, name, horizons, path):
    from . import trials
    p = res["curve"].get(res["primary_h"], {})
    trials.register(study, family, name,
                    {"horizons": list(horizons), "control": res["control"],
                     "size_buckets": res["size_buckets"], "mom_buckets": res["mom_buckets"],
                     "mom_window": res["mom_window"], "cluster_t": res["cluster_t"]},
                    dates[0], res["seal_to"] or dates[-1],
                    {"car_primary": p.get("mean"), "t_primary": p.get("t"),
                     "n_used": res["n_used"]},
                    note="event_study", _fallback_path=path)


def to_markdown(res):
    """事件研究报告（CAR 曲线、按年份稳定性、剔除明细）。"""
    def f(v, d=4):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"
    L = [f"# 事件研究：{res['name']}（family={res['family']}）", "",
         f"- 输入事件 {res['n_input']}，可用 {res['n_used']}；对照组口径：{res['control']}"
         + (f"（{res['industry_note']}，非 PIT）" if res.get("industry_note") else ""),
         f"- 剔除：" + "，".join(f"{k} {v}" for k, v in res["drops"].items()),
         f"- 封存线：{res['seal_to']}（出场日晚于封存线的收益为缺失）",
         ("- t 值：日期 × 股票双向聚类稳健 t（t_cluster）、按日期聚类（t_date）与日历序列保守 t（t_cons）中绝对值最小者；"
          if res.get("cluster_t") else
          "- t 值：按日期聚类（t_date）与日历序列保守 t（t_cons）中绝对值较小者；") + "**不构成显著性结论**", "",
         "## CAR 曲线（相对 td+1 开盘，事件股减对照组均值）", ""]
    cl = bool(res.get("cluster_t"))
    L += ["| h | CAR 均值 | t | t_date | t_cons |" + (" t_cluster |" if cl else "") + " 事件数 | 日期数 |",
          "|---|---|---|---|---|" + ("---|" if cl else "") + "---|---|"]
    for k in sorted(res["curve"]):
        s = res["curve"][k]
        L.append(f"| {k} | {f(s['mean'])} | {f(s['t'], 2)} | {f(s['t_date'], 2)} | {f(s['t_cons'], 2)} | "
                 + (f"{f(s.get('t_cluster', np.nan), 2)} | " if cl else "")
                 + f"{s['n_events']} | {s['n_dates']} |")
    L += ["", f"## 按年份（h = {res['primary_h']}）", "",
          "| 年份 | CAR 均值 | t | 事件数 |", "|---|---|---|---|"]
    for y, s in sorted(res["by_year"].items()):
        L.append(f"| {y} | {f(s['mean'])} | {f(s['t'], 2)} | {s['n_events']} |")
    signs = [np.sign(s["mean"]) for s in res["by_year"].values() if np.isfinite(s["mean"])]
    if signs:
        L += ["", f"同号年份：{max(signs.count(1.0), signs.count(-1.0))}/{len(signs)}"]
    if res["control"] == "size_only":
        L += ["", "> 注意：未提供行业标签，对照组只按市值分档。"]
    return "\n".join(L) + "\n"


# ---------- 开工令口径（SO-20261012-02）：1/5/10/20 日异常收益，市值 + 动量匹配，行业 = 当前截面并标注，聚类稳健 t ----------
AR_DEFAULTS = {"horizons": (1, 5, 10, 20), "pre": 5, "industry": "base", "size_buckets": 3, "mom_buckets": 3,
               "mom_window": 20, "min_controls": 5, "cluster_t": True, "primary_h": 10}


def event_ar_study(base, events, *, family, name="event", **kw):
    """事件的异常收益评估（开工令口径，参数见 AR_DEFAULTS，可逐项覆盖并随试验登记）。行业默认用 base["sw_l1"]
    （当前截面、非 PIT，结果与报告都标注 industry_note）；base 没有 sw_l1 时只按市值 + 动量匹配。"""
    return event_study(base, events, family=family, name=name, **{**AR_DEFAULTS, **kw})


def events_from_grid(base, grid, *, nonzero=True):
    """事件网格（只在事件行 = 决策日 td 有值，例如 R1b / R1c2 的事件网格）→ events（code、ann_date）。
    ann_date 写成 td 的前一个交易日，event_study 对齐后决策日正好是 td。第 0 行的事件无法表示，丢弃。"""
    g = np.asarray(grid, float)
    m = np.isfinite(g) & ((g != 0) if nonzero else True)
    m[0] = False
    tt, jj = np.nonzero(m)
    d = norm_dates(base["dates"])
    codes = np.asarray(base["codes"]).astype(str)
    return pd.DataFrame({"code": codes[jj], "ann_date": [d[t - 1] for t in tt], "value": g[tt, jj]})
