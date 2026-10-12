# -*- coding: utf-8 -*-
"""C7 衰减监控与周报（W5 按周批量运行）。

每期报告以某个交易日 asof 为截止（默认每周最后一个交易日），只用 asof 当时已知的数据：
- 滚动 IC：特征 t 日的 IC 要用到 t+1+h 日开盘价，所以只统计 t+1+h ≤ asof 的日子；
  给出近 20 日、近 60 日、全部历史的平均 IC 与保守 t（evaluate.conservative_t）。
- 报警：monitor.decay_status（近 20 日均值相对历史同长窗口分布的 z 值，连续 3 次 ≤ −2 报警）。
  预期方向用特征的 sign_prior；为 0 时用 sign_freeze 登记表里冻结的方向（2020–2021 淘汰窗口算一次，
  D-C7-2），没有冻结方向的特征只报 IC、不报警。
- 前推账户与随机分布对照：同一时期、同一 Engine2 口径（K、H、ExecConfig），用 n_random 组随机分数回放，
  得到随机组合收益的分布，报告账户收益在分布中的分位。
- S10（D-C7-1）：family 必填，读数区间由 family_registry.read_window 决定——登记了 forward_start 的家族
  只读 [forward_start, asof]（数据由生产通道提供）；没有登记的只能在 [20200101, asof ≤ 20231229] 内回放；
  2024-01-01..2026-09-30 一律不读。base 先切到这个区间再计算，区间外的行一概不碰。
- 市场状态（R3，D-R3-4）：周报只接收状态标签列，不接收原始数据或指标值。
  前推家族：读生产通道给的标签序列（regime_labels_src，regime.write_labels 的 CSV 或 DataFrame）中
  forward_start..截止日的行——生产通道读全部历史，没有预热空窗；没有给标签序列就不报告。
  研究家族：阈值已冻结（或调用方给了阈值）时，在读数区间内从 base 计算，先去掉指标列再交给周报。
报告不构成显著性结论。
"""
import numpy as np
import pandas as pd

from .evaluate import (default_universe, forward_returns, rank_ic_series, conservative_t,
                       norm_dates, PRIMARY_HORIZON)
from .family_registry import read_window
from .monitor import decay_status
from .sign_freeze import load_frozen_signs


def week_ends(dates):
    """每个自然周（ISO 周）的最后一个交易日的行号。"""
    d = pd.to_datetime(pd.Series(norm_dates(dates)), format="%Y%m%d")
    key = d.dt.isocalendar().year.astype(str) + "-" + d.dt.isocalendar().week.astype(str)
    return [int(i) for i in d.groupby(key, sort=False).apply(lambda s: s.index.max()).sort_values()]


def feature_monitor(base, feat, *, asof, h=PRIMARY_HORIZON, sign_prior=0, frozen_sign=None,
                    universe=None, fwd=None):
    """单个特征截至 asof 行的监控指标。fwd：可复用的 forward_returns(base, h)。
    预期方向：sign_prior 为 ±1 时用它；为 0 时用 frozen_sign（冻结方向）；两者都没有时不报警。"""
    U = default_universe(base) if universe is None else universe
    fwd = forward_returns(base, h) if fwd is None else fwd
    last = asof - h - 1                                  # 第 last 行的标签恰好在 asof 开盘实现
    if last < 1:
        return {"n_days": 0}
    ic = rank_ic_series(np.asarray(feat, float)[: last + 1], fwd[: last + 1], U[: last + 1])
    if sign_prior in (1, -1):
        exp_sign, src = int(sign_prior), "prior"
    elif frozen_sign in (1, -1):
        exp_sign, src = int(frozen_sign), "frozen"
    else:
        exp_sign, src = None, "none"
    if exp_sign is None:
        st = {"latest_z": np.nan, "streak": 0, "alarm": False}
    else:
        fin = np.flatnonzero(np.isfinite(ic))
        # 去掉开头的预热段（全 NaN），避免 decay_status 对空窗口求均值；不改变报警口径
        st = decay_status(ic[fin[0]:] if len(fin) else ic[:0], expected_sign=exp_sign)

    def m(w):
        x = ic[-w:] if w else ic
        return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
    return {"n_days": int(np.isfinite(ic).sum()), "ic_20": m(20), "ic_60": m(60), "ic_all": m(0),
            "t_all": float(conservative_t(ic, h)) if np.isfinite(ic).sum() > 2 * h else np.nan,
            "expected_sign": exp_sign, "sign_source": src,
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


def weekly_report(base, feats, *, family, asof=None, sign_priors=None, frozen_signs=None,
                  h=PRIMARY_HORIZON, accounts=None, account_kw=None, universe=None,
                  regime_thresholds=None, regime_labels_src=None, _forward_path=None, _regime_path=None):
    """生成一期周报（dict）。feats：{名称: (T, N) 网格}；accounts：{账户名: 净值序列}；
    frozen_signs：{名称: ±1}，默认读 sign_freeze 登记表；regime_thresholds：市场状态阈值，默认读冻结登记表，
    没有冻结时不报市场状态。"""
    dates = norm_dates(base["dates"])
    asof = base["T"] - 1 if asof is None else int(asof)
    lo, _ = read_window(family, dates[asof], _forward_path)
    a = next(i for i, d in enumerate(dates) if d >= lo)
    sub = _slice_base(base, a, asof)                     # 只把读数区间交给后面的计算
    k = asof - a
    sign_priors = sign_priors or {}
    if frozen_signs is None:
        frozen_signs = {n: r["sign"] for n, r in load_frozen_signs().items()}
    U = default_universe(sub) if universe is None else np.asarray(universe)[a: asof + 1]
    fwd = forward_returns(sub, h)
    feats_out = {n: feature_monitor(sub, np.asarray(f, float)[a: asof + 1], asof=k, h=h,
                                    sign_prior=sign_priors.get(n, 0),
                                    frozen_sign=frozen_signs.get(n), universe=U, fwd=fwd)
                 for n, f in feats.items()}
    alerts = [n for n, r in feats_out.items() if r.get("alarm")]
    acc_out = {n: account_vs_random(sub, np.asarray(nav, float)[a: asof + 1], asof=k,
                                    **(account_kw or {}))
               for n, nav in (accounts or {}).items()}
    reg = _regime_section(sub, family, dates[asof], k, U, regime_thresholds, regime_labels_src,
                          _forward_path, _regime_path)
    return {"family": family, "asof": dates[asof], "window": [dates[a], dates[asof]], "h": h,
            "features": feats_out, "alerts": alerts, "accounts": acc_out, "regime": reg}


def _regime_section(sub, family, asof_date, k, U, thresholds, labels_src, forward_path, regime_path):
    from . import regime as RG
    from .family_registry import forward_start
    fs = forward_start(family, forward_path)
    if fs:                                               # 前推家族：只读生产通道的标签序列
        if labels_src is None:
            return None
        lab = RG.read_labels(labels_src)
        lab = lab[(lab.index >= fs) & (lab.index <= asof_date)]
        if asof_date not in lab.index:
            return None
        return RG.weekly_section(lab, lab.index.get_loc(asof_date))
    th = thresholds if thresholds is not None else RG.load_thresholds(regime_path)
    if not th:
        return None
    lab = RG.labels_only(RG.regime_labels(sub, family=family, thresholds=th, universe=U,
                                          _forward_path=forward_path))
    return RG.weekly_section(lab, k)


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
         f"- 读数区间 {rep['window'][0]}..{rep['window'][1]}；主周期 h = {rep['h']}；"
         "IC 只统计出场日不晚于截止日的样本",
         "- 本报告不构成显著性结论", "",
         "## 滚动 IC", "",
         "| 特征 | IC 20 日 | IC 60 日 | IC 全部 | 保守 t | 预期方向 | z | 连续次数 | 报警 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rep["features"].items():
        if not r.get("n_days"):
            L.append(f"| {n} | — | — | — | — | — | — | — | 样本不足 |")
            continue
        if r["expected_sign"] is None:
            sgn = "未冻结（不报警）"
        else:
            sgn = ("+" if r["expected_sign"] > 0 else "−") + ("（冻结）" if r["sign_source"] == "frozen" else "")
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
    L += ["", "## 市场状态（R3，定义与阈值事先冻结）", ""]
    rg = rep.get("regime")
    if not rg:
        L.append("- 本期没有市场状态（研究家族：阈值尚未冻结；前推家族：生产通道的标签序列未提供或不含截止日）")
    else:
        s = rg["states"]
        L += [f"- 截止 {rg['date']}：综合状态 **{s['regime']}**（默认目标仓位 {rg['exposure']:.1f}）",
              f"- 趋势 {s['trend']}；涨跌家数 {s['breadth']}；涨停跌停 {s['limit']}；成交额 {s['amount']}；"
              f"波动率 {s['vol']}",
              f"- 近 {rg['n_recent']} 个交易日综合状态：" + "，".join(f"{k} {n} 天" for k, n in rg["recent"].items())]
    return "\n".join(L) + "\n"
