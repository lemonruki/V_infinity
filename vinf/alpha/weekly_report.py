# -*- coding: utf-8 -*-
"""C7 衰减监控与周报（W5 按周批量运行）。

每期报告以某个交易日 asof 为截止（默认每周最后一个交易日），只用 asof 当时已知的数据：
- 滚动 IC：特征 t 日的 IC 要用到 t+1+h 日开盘价，所以只统计 t+1+h ≤ asof 的日子；
  给出近 20 日、近 60 日、全部历史的平均 IC 与保守 t（evaluate.conservative_t）。
- 报警：monitor.decay_status（近 20 日均值相对历史同长窗口分布的 z 值，连续 3 次 ≤ −2 报警）。
  预期方向用特征的 sign_prior；为 0 时用报告期内历史平均 IC 的符号（并在报告里注明）。
- 前推账户与随机分布对照：同一时期、同一 Engine2 口径（K、H、ExecConfig），用 n_random 组随机分数回放，
  得到随机组合收益的分布，报告账户收益在分布中的分位。
- S10：family 必填。非 A1016 家族的 asof 不得晚于 SEAL3_TO（每周监控不能消耗一次性的 holdout 访问）；
  A1016（含 A1016_*）沿用现行规则。
报告不构成显著性结论。
"""
import numpy as np
import pandas as pd

from .evaluate import (default_universe, forward_returns, rank_ic_series, conservative_t,
                       norm_dates, PRIMARY_HORIZON)
from .monitor import decay_status

SEAL3_TO = "20231229"


def _is_a1016(family):
    return family == "A1016" or str(family).startswith("A1016_")


def _guard(family, asof_date):
    if not family:
        raise ValueError("weekly_report 需要显式传 family（S10）")
    if not _is_a1016(family) and str(asof_date) > SEAL3_TO:
        raise PermissionError(f"family={family} 的周报截止日 {asof_date} 越过 S10 封存线 {SEAL3_TO}；"
                              "研究家族的监控只在设计期内运行（不消耗 holdout 访问）")


def week_ends(dates):
    """每个自然周（ISO 周）的最后一个交易日的行号。"""
    d = pd.to_datetime(pd.Series(norm_dates(dates)), format="%Y%m%d")
    key = d.dt.isocalendar().year.astype(str) + "-" + d.dt.isocalendar().week.astype(str)
    return [int(i) for i in d.groupby(key, sort=False).apply(lambda s: s.index.max()).sort_values()]


def feature_monitor(base, feat, *, asof, h=PRIMARY_HORIZON, sign_prior=0, universe=None,
                    fwd=None):
    """单个特征截至 asof 行的监控指标。fwd：可复用的 forward_returns(base, h)。"""
    U = default_universe(base) if universe is None else universe
    fwd = forward_returns(base, h) if fwd is None else fwd
    last = asof - h - 1                                  # 第 last 行的标签恰好在 asof 开盘实现
    if last < 1:
        return {"n_days": 0}
    ic = rank_ic_series(np.asarray(feat, float)[: last + 1], fwd[: last + 1], U[: last + 1])
    hist_sign = np.sign(np.nanmean(ic)) if np.isfinite(ic).any() else 1.0
    exp_sign = int(sign_prior) if sign_prior in (1, -1) else int(hist_sign or 1)
    fin = np.flatnonzero(np.isfinite(ic))
    # 去掉开头的预热段（全 NaN），避免 decay_status 对空窗口求均值；不改变报警口径
    st = decay_status(ic[fin[0]:] if len(fin) else ic[:0], expected_sign=exp_sign)

    def m(w):
        x = ic[-w:] if w else ic
        return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
    return {"n_days": int(np.isfinite(ic).sum()), "ic_20": m(20), "ic_60": m(60), "ic_all": m(0),
            "t_all": float(conservative_t(ic, h)) if np.isfinite(ic).sum() > 2 * h else np.nan,
            "expected_sign": exp_sign, "sign_from_history": sign_prior not in (1, -1),
            "z": st["latest_z"], "streak": st["streak"], "alarm": bool(st["alarm"])}


def account_vs_random(base, account_nav, *, asof, start=None, K=10, H=30, n_random=100,
                      seed=0, pool="main", cfg=None):
    """账户在 [start, asof] 的收益，在同期同口径随机组合收益分布中的分位。
    account_nav：与 base["dates"] 对齐的净值序列（NaN = 当天无记录）。"""
    from .bridge import replay
    nav = np.asarray(account_nav, float)
    ok = np.flatnonzero(np.isfinite(nav[: asof + 1]))
    if len(ok) < 2:
        return {"n_days": 0}
    s0 = int(ok[0]) if start is None else int(start)
    acc = float(nav[asof] / nav[s0] - 1) if np.isfinite(nav[asof]) else float(nav[ok[-1]] / nav[s0] - 1)
    sub = _slice_base(base, s0, asof)
    rng = np.random.default_rng(seed)
    rets = []
    for _ in range(n_random):
        sc = rng.standard_normal((sub["T"], sub["N"]))
        r = replay(sub, sc, H=H, K=K, pool=pool, cfg=cfg, top_n=None)
        v = r["nav"][np.isfinite(r["nav"])]
        rets.append(float(v[-1] / r["nav"][0] - 1) if len(v) else np.nan)
    rets = np.array(rets)
    rets = rets[np.isfinite(rets)]
    return {"n_days": int(asof - s0 + 1), "account_return": acc,
            "random_median": float(np.median(rets)), "random_p05": float(np.quantile(rets, 0.05)),
            "random_p95": float(np.quantile(rets, 0.95)),
            "percentile": float((rets < acc).mean()), "n_random": int(len(rets))}


def _slice_base(base, a, b):
    """base 的 [a, b] 行（含两端）；股利事件表按行号平移。"""
    T = base["T"]
    out = {}
    for k, v in base.items():
        if k == "dates":
            out[k] = list(v)[a: b + 1]
        elif isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] == T:
            out[k] = v[a: b + 1]
        elif k == "dividends":
            out[k] = [(j, t - a, *rest) for j, t, *rest in v if a <= t <= b]
        else:
            out[k] = v
    out["T"] = b - a + 1
    return out


def weekly_report(base, feats, *, family, asof=None, sign_priors=None, h=PRIMARY_HORIZON,
                  accounts=None, account_kw=None, universe=None):
    """生成一期周报（dict）。feats：{名称: (T, N) 网格}；accounts：{账户名: 净值序列}。"""
    dates = norm_dates(base["dates"])
    asof = base["T"] - 1 if asof is None else int(asof)
    _guard(family, dates[asof])
    sign_priors = sign_priors or {}
    U = default_universe(base) if universe is None else universe
    fwd = forward_returns(base, h)
    feats_out = {n: feature_monitor(base, f, asof=asof, h=h, sign_prior=sign_priors.get(n, 0),
                                    universe=U, fwd=fwd) for n, f in feats.items()}
    alerts = [n for n, r in feats_out.items() if r.get("alarm")]
    acc_out = {n: account_vs_random(base, nav, asof=asof, **(account_kw or {}))
               for n, nav in (accounts or {}).items()}
    return {"family": family, "asof": dates[asof], "h": h, "features": feats_out,
            "alerts": alerts, "accounts": acc_out}


def weekly_batch(base, feats, *, family, start=None, end=None, **kw):
    """按周批量：对 [start, end] 内每个自然周的最后一个交易日各出一期周报。"""
    d = norm_dates(base["dates"])
    out = []
    for i in week_ends(d):
        if (start and d[i] < start) or (end and d[i] > end):
            continue
        out.append(weekly_report(base, feats, family=family, asof=i, **kw))
    return out


def to_markdown(rep):
    def f(v, n=4):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{n}f}"
    L = [f"# 衰减监控周报（截至 {rep['asof']}，family={rep['family']}）", "",
         f"- 主周期 h = {rep['h']}；IC 只统计出场日不晚于截止日的样本",
         "- 本报告不构成显著性结论", "",
         "## 滚动 IC", "",
         "| 特征 | IC 20 日 | IC 60 日 | IC 全部 | 保守 t | 预期方向 | z | 连续次数 | 报警 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rep["features"].items():
        if not r.get("n_days"):
            L.append(f"| {n} | — | — | — | — | — | — | — | 样本不足 |")
            continue
        sgn = ("+" if r["expected_sign"] > 0 else "−") + ("（按历史）" if r["sign_from_history"] else "")
        L.append(f"| {n} | {f(r['ic_20'])} | {f(r['ic_60'])} | {f(r['ic_all'])} | {f(r['t_all'], 2)} | "
                 f"{sgn} | {f(r['z'], 2)} | {r['streak']} | {'**报警**' if r['alarm'] else ''} |")
    L += ["", "## 报警", ""]
    L += [f"- {n}：近期 IC 相对历史分布持续偏低（连续 {rep['features'][n]['streak']} 次 z ≤ −2）"
          for n in rep["alerts"]] or ["- 无"]
    if rep["accounts"]:
        L += ["", "## 前推账户与随机组合对照（同期、同 Engine2 口径）", "",
              "| 账户 | 天数 | 账户收益 | 随机中位数 | 随机 5% | 随机 95% | 分位 | 随机组数 |",
              "|---|---|---|---|---|---|---|---|"]
        for n, a in rep["accounts"].items():
            if not a.get("n_days"):
                L.append(f"| {n} | 0 | — | — | — | — | — | — |")
                continue
            L.append(f"| {n} | {a['n_days']} | {f(a['account_return'])} | {f(a['random_median'])} | "
                     f"{f(a['random_p05'])} | {f(a['random_p95'])} | {f(a['percentile'], 2)} | "
                     f"{a['n_random']} |")
    return "\n".join(L) + "\n"
