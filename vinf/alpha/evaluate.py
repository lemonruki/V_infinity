# -*- coding: utf-8 -*-
"""W2 统一检验流水线。

原则：这一步只用来**淘汰**明显无效或重复的特征，不用来挑“最好看”的。
所有统计量都在事先固定的口径下计算：
- 决策在 t 日收盘，成交在 t+1 日开盘（和 Engine2 一致）；
- 持有 h 天的远期收益 = ohfq[t+1+h] / ohfq[t+1] - 1；
- 股票池默认：主板、非 ST、t 日有成交、未退市、价格 ≥ 2 元、总市值 ≥ 10 亿；
- 决策日下限 DECISION_FLOOR（20200102，D1a v2）：base 可以带预热段（价格网格从 20190102 起，只作特征输入），
  预热段的决策日不进股票池、远期收益（标签）一律 NaN，所以 IC、分组收益、相关性等一切统计都只用决策日 ≥ 20200102。
  与 pit_grids.FIN_HISTORY_FLOOR 一样是写死的常量，不随调用参数放宽。
"""
import warnings

import numpy as np
import pandas as pd

DEFAULT_HORIZONS = (1, 5, 10, 20)
PRIMARY_HORIZON = 10          # 淘汰规则使用的事先固定周期
MIN_CROSS_SECTION = 100       # 截面有效股票数低于这个数，当天不计 IC
DECISION_FLOOR = "20200102"   # 决策日下限（D1a v2 预热段只作特征输入；见模块说明）


# ---------- 基础 ----------
def default_universe(base):
    """主板、非 ST、当天有成交、未退市、价格 ≥ 2、总市值 ≥ 10 亿（万元口径 1e5）。"""
    T, N = base["T"], base["N"]
    m = np.ones((T, N), bool)
    if "board" in base:
        m &= (np.asarray(base["board"]) == 2)[None, :]
    if "st_kind" in base:
        m &= np.asarray(base["st_kind"]) == 0
    if "traded" in base:
        m &= np.asarray(base["traded"], bool)
    if "delist" in base:
        m &= ~np.asarray(base["delist"], bool)
    if "raw_close" in base:
        px = np.asarray(base["raw_close"], float)
        m &= np.isfinite(px) & (px >= 2.0)
    if "total_mv" in base:
        mv = np.asarray(base["total_mv"], float)
        m &= np.isfinite(mv) & (mv >= 1e5)
    if "s_prefix" in base:
        m &= ~np.asarray(base["s_prefix"], bool)
    m[: decision_start_idx(base["dates"])] = False          # 预热段的决策日不进股票池
    return m


def decision_start_idx(dates):
    """第一个决策日 ≥ DECISION_FLOOR 的行号（预热段的行数）。"""
    d = norm_dates(dates)
    return int(np.searchsorted(np.asarray(d, dtype=object), DECISION_FLOOR))


def check_decision_window(start):
    """统计窗口的起点不能早于 DECISION_FLOOR（预热段只作特征输入）；越线报错。"""
    if start is not None and norm_dates([start])[0] < DECISION_FLOOR:
        raise ValueError(f"统计窗口起点 {start} 早于决策日下限 {DECISION_FLOOR}：预热段只作特征输入，"
                         "标签、IC 与一切统计只用决策日 ≥ 20200102")
    return start


def norm_dates(dates):
    """统一成 YYYYMMDD 字符串（接受 str / int / Timestamp）。"""
    out = []
    for d in dates:
        if hasattr(d, "strftime"):
            out.append(d.strftime("%Y%m%d"))
        else:
            x = str(d).replace("-", "")[:8]
            if not (len(x) == 8 and x.isdigit()):
                raise ValueError(f"日期格式无法识别：{d!r}")
            out.append(x)
    return out


def forward_returns(base, h, seal_to=None):
    """t 日决策、t+1 开盘买入、t+1+h 开盘卖出的收益。
    - 入场：t+1 必须有成交，且（有该网格时）不是开盘涨停（买不进）→ 否则 NaN；
    - 出场：t+1+h 无价格（停牌）→ 用 (t+1, t+1+h] 内最后一个有效开盘价；
      期间退市（delist 网格为 True）→ 收益记 -1（退市归零，避免幸存者偏差）；
    - seal_to：出场日晚于这个日期的收益一律 NaN（防止标签读到封存段）；
    - 决策日早于 DECISION_FLOOR（预热段）的行一律 NaN（标签只从决策日 ≥ 20200102 起）。
    最后 h+1 行为 NaN。"""
    o = np.asarray(base["ohfq"], float)
    T, N = o.shape
    out = np.full_like(o, np.nan)
    if T <= h + 1:
        return out
    # 出场价：向前填充，但只在窗口内（最多回看 h 天）
    filled = pd.DataFrame(o).ffill(limit=h).to_numpy()
    entry = o[1: T - h]
    exitp = filled[1 + h:]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[: T - h - 1] = exitp / entry - 1.0
    if "traded" in base:
        tr = np.asarray(base["traded"], bool)
        out[: T - h - 1][~tr[1: T - h]] = np.nan
    if "limit_up_open" in base:
        lu = np.asarray(base["limit_up_open"], bool)
        out[: T - h - 1][lu[1: T - h]] = np.nan
    if "delist" in base:
        dl = np.asarray(base["delist"], bool)
        died = dl[1 + h:] & ~dl[1: T - h]
        out[: T - h - 1][died & np.isfinite(entry)] = -1.0
    if seal_to is not None:
        d = norm_dates(base["dates"])
        for t in range(T - h - 1):
            if d[t + 1 + h] > seal_to:
                out[t:] = np.nan
                break
    out[: decision_start_idx(base["dates"])] = np.nan
    return out


def _rank_rows(x):
    return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy(copy=True)


def rank_ic_series(feat, fwd, universe):
    """逐日 Spearman IC；样本不足的日子为 NaN。"""
    f = np.where(universe, feat, np.nan)
    r = np.where(universe, fwd, np.nan)
    ok = np.isfinite(f) & np.isfinite(r)
    f = np.where(ok, f, np.nan)
    r = np.where(ok, r, np.nan)
    fr, rr = _rank_rows(f), _rank_rows(r)
    with warnings.catch_warnings():          # 末尾无远期收益的行全为 NaN，属正常
        warnings.simplefilter("ignore", RuntimeWarning)
        fr -= np.nanmean(fr, axis=1, keepdims=True)
        rr -= np.nanmean(rr, axis=1, keepdims=True)
    num = np.nansum(fr * rr, axis=1)
    den = np.sqrt(np.nansum(fr ** 2, axis=1) * np.nansum(rr ** 2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = num / den
    ic[ok.sum(axis=1) < MIN_CROSS_SECTION] = np.nan
    return ic


def newey_west_t(x, lags):
    """均值的 Newey-West t 值。缺失值留在原位（按缺失对处理），不压缩序列，
    以免缺口打乱滞后。"""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n < 10:
        return np.nan
    m = x[ok].mean()
    e = np.where(ok, x - m, 0.0)
    s = e @ e / n
    for L in range(1, min(lags, len(x) - 1) + 1):
        w = 1.0 - L / (lags + 1.0)
        s += 2.0 * w * (e[L:] @ e[:-L]) / n
    return m / np.sqrt(s / n) if s > 0 else np.nan


def nonoverlap_t(x, h):
    """每 h 天取一个点后的普通 t 值（不依赖带宽选择）。"""
    x = np.asarray(x, float)[::max(h, 1)]
    x = x[np.isfinite(x)]
    if len(x) < 10 or np.std(x, ddof=1) == 0:
        return np.nan
    return float(np.mean(x) / (np.std(x, ddof=1) / np.sqrt(len(x))))


def conservative_t(x, h):
    """取三种 t 中绝对值最小的那个（带符号）：NW(滞后 2h)、不重叠、NW(滞后 h-1)。
    带宽 h-1 在持久性特征上明显偏大（独立审查实测：名义 5% 实际约 11%），所以门槛用这个。"""
    ts = [newey_west_t(x, max(2 * h, 1)), nonoverlap_t(x, h), newey_west_t(x, max(h - 1, 1))]
    ts = [t for t in ts if np.isfinite(t)]
    if not ts:
        return np.nan
    return float(min(ts, key=abs))


def ic_summary(ic, h, dates=None):
    v = ic[np.isfinite(ic)]
    out = {"h": h, "n_days": int(len(v)),
           "ic_mean": float(np.mean(v)) if len(v) else np.nan,
           "ic_std": float(np.std(v)) if len(v) else np.nan,
           "ic_ir": float(np.mean(v) / np.std(v)) if len(v) > 1 and np.std(v) > 0 else np.nan,
           "t_nw": float(conservative_t(ic, h)),
           "t_nw_lag2h": float(newey_west_t(ic, max(2 * h, 1))),
           "t_nonoverlap": float(nonoverlap_t(ic, h))}
    if dates is not None:
        yrs = np.array([d[:4] for d in norm_dates(dates)])
        out["by_year"] = {y: float(np.nanmean(ic[yrs == y]))
                          for y in sorted(set(yrs)) if np.isfinite(ic[yrs == y]).any()}
    return out


def quantile_returns(feat, fwd, universe, h, n_q=10, cost_roundtrip=0.002, direction=1):
    """非重叠（每 h 天）分组：各组平均收益、多空差、多头组换手、扣成本后的多空年化。
    direction：+1 = 做多特征最高组、做空最低组；-1 = 反过来（按事先假设的方向 sign_prior，
    使“特征按假设方向有效”时多空差为正）。换手率以前一期的多头组为分母。"""
    if direction not in (1, -1):
        raise ValueError("direction 必须是 +1 或 -1")
    T = feat.shape[0]
    rows = list(range(0, T - h - 1, h))
    grp_ret, top_sets, ls = [], [], []
    for t in rows:
        m = universe[t] & np.isfinite(feat[t]) & np.isfinite(fwd[t])
        if m.sum() < MIN_CROSS_SECTION:
            continue
        idx = np.where(m)[0]
        q = pd.qcut(pd.Series(feat[t, idx]).rank(method="first"), n_q, labels=False).to_numpy()
        g = [float(np.mean(fwd[t, idx[q == k]])) for k in range(n_q)]
        grp_ret.append(g)
        ls.append((g[-1] - g[0]) * direction)
        long_q = n_q - 1 if direction == 1 else 0
        top_sets.append(set(idx[q == long_q].tolist()))
    if not grp_ret:
        return {"n_periods": 0}
    turn = [1.0 - len(a & b) / max(len(a), 1) for a, b in zip(top_sets[:-1], top_sets[1:])]
    per_year = 243.0 / h
    ls = np.array(ls)
    mean_turn = float(np.mean(turn)) if turn else np.nan
    net = ls - 2 * cost_roundtrip * (mean_turn if np.isfinite(mean_turn) else 1.0)
    return {"n_periods": len(grp_ret),
            "group_mean": np.mean(np.array(grp_ret), axis=0).round(5).tolist(),
            "direction": direction,
            "ls_ann_gross": float(np.mean(ls) * per_year),
            "top_turnover": mean_turn,
            "ls_ann_net": float(np.mean(net) * per_year),
            "monotonic_rho": _monotonic_rho(np.mean(np.array(grp_ret), axis=0))}


def _monotonic_rho(gm):
    """各组平均收益与组号的 Spearman 相关；各组收益完全相同时返回缺失。"""
    gm = np.asarray(gm, float)
    if not np.isfinite(gm).all() or np.ptp(gm) == 0:
        return float("nan")
    return float(pd.Series(gm).corr(pd.Series(range(len(gm))), method="spearman"))


def feature_corr(feats: dict, universe, every=5):
    """特征之间平均截面 Spearman 相关（每 every 天取一次）。"""
    names = list(feats)
    k = len(names)
    acc = np.zeros((k, k))
    cnt = np.zeros((k, k))
    T = universe.shape[0]
    for t in range(0, T, every):
        cols = {}
        for n in names:
            x = np.where(universe[t], feats[n][t], np.nan)
            cols[n] = x
        df = pd.DataFrame(cols).dropna(how="all")
        if len(df) < MIN_CROSS_SECTION:
            continue
        c = df.rank().corr(min_periods=MIN_CROSS_SECTION).to_numpy()
        ok = np.isfinite(c)
        acc[ok] += c[ok]
        cnt[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame(acc / cnt, index=names, columns=names)


# ---------- 报告与淘汰 ----------
def evaluate_feature(name, feat, base, universe=None, horizons=DEFAULT_HORIZONS,
                     sign_prior=0, end=None):
    """end：只用决策日 ≤ end 的行做统计（淘汰窗口必须早于 W3 的第一个测试段）。"""
    if PRIMARY_HORIZON not in horizons:
        horizons = tuple(sorted(set(horizons) | {PRIMARY_HORIZON}))
    universe = default_universe(base) if universe is None else universe
    if end is not None:
        d = np.array(norm_dates(base["dates"]))
        universe = universe & (d <= str(end))[:, None]
    rep = {"name": name, "decay": {}, "sign_prior": sign_prior, "window_end": end}
    for h in horizons:
        fwd = forward_returns(base, h, seal_to=end)
        ic = rank_ic_series(feat, fwd, universe)
        rep["decay"][h] = ic_summary(ic, h, base["dates"] if h == PRIMARY_HORIZON else None)
        if h == PRIMARY_HORIZON:
            rep["quantiles"] = quantile_returns(feat, fwd, universe, h,
                                                direction=-1 if sign_prior < 0 else 1)
    return rep


def elimination(reports, corr=None, t_min=1.5, corr_max=0.9):
    """只淘汰，不挑选。规则事先固定：
    1) 主周期 |保守 t| < t_min → weak（保守 t = NW 滞后 2h、不重叠 t、NW 滞后 h-1 三者中最小）；
    2) 事先给了方向、而实际方向相反且 |t| ≥ t_min → sign_flip（保留但标记，需人工复核理由）；
    3) 与登记顺序更早的、未被淘汰的特征 |相关| > corr_max → redundant。
    返回 {name: 状态}，状态 ∈ keep / weak / sign_flip / redundant。"""
    status = {}
    for r in reports:
        p = r["decay"][PRIMARY_HORIZON]
        t = p["t_nw"]
        if not np.isfinite(t) or abs(t) < t_min:
            status[r["name"]] = "weak"
        elif r["sign_prior"] and np.sign(p["ic_mean"]) != r["sign_prior"]:
            status[r["name"]] = "sign_flip"
        else:
            status[r["name"]] = "keep"
    if corr is not None:
        kept = []
        for r in reports:
            n = r["name"]
            if status[n] not in ("keep", "sign_flip"):
                continue
            if any(abs(corr.loc[n, k]) > corr_max for k in kept if k in corr.index):
                status[n] = "redundant"
            else:
                kept.append(n)
    return status


def to_markdown(reports, status):
    rows = ["| 特征 | IC(1) | IC(5) | IC(10) | t(10) | IC(20) | 多空年化(毛) | 多空年化(净) | 顶组换手 | 状态 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in reports:
        d = r["decay"]
        q = r.get("quantiles", {})

        def g(h, k="ic_mean"):
            return f"{d[h][k]:+.4f}" if h in d and np.isfinite(d[h][k]) else "—"
        rows.append(f"| {r['name']} | {g(1)} | {g(5)} | {g(10)} | "
                    f"{d[PRIMARY_HORIZON]['t_nw']:+.2f} | {g(20)} | "
                    f"{q.get('ls_ann_gross', np.nan):+.2%} | {q.get('ls_ann_net', np.nan):+.2%} | "
                    f"{q.get('top_turnover', np.nan):.2f} | {status.get(r['name'], '')} |")
    return "\n".join(rows)
