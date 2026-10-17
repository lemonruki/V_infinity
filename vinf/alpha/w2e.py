# -*- coding: utf-8 -*-
"""第二阶段 W2E（开工令 SO-20261012-02，预登记 docs/W2E_PREREG.md）：W2 里 IC 天数 < 200、无法用 IC 评估的事件特征，
改用事件研究评估器（event_study.event_ar_study）在 2020–2021 年重新评估，每个特征 1 次试验。

- e6_fcst_upgrade_60 → 事件 E6_fcst_upgrade（events_info.e6_events(g, "fcst_upgrade")：业绩预告比同一报告期更早的
  上一次预告上修），事先方向 +1；对照：同一 td、行业（sw_l1，当前截面，标注）× 市值 3 档 × 动量 3 档；
- e10_seal_ratio → 事件 = 当天收盘涨停且封单比例有值的股票里，封单比例排在当天前三分之一的（当天这类股票 ≥ 3 只），
  事先方向 +1；对照 = 同一天其余收盘涨停、封单比例有值的股票（不分档，至少 3 只）——检验的是“封单强弱”，
  不是“涨停本身”；
- 窗口：决策日 20200102..20211231，出场日也不越过 20211231（标签不读 2022 年以后）；
- 判定（与 W2 同一套阈值）：主周期 h = 10；可用事件 < 30 → 无法评估；|t| < 1.5 → 淘汰（weak）；
  |t| ≥ 1.5 且与事先方向同号 → 存活；反号 → 存活（sign_flip，方向由 2020–2021 数据决定，待审查方裁定）。
  t 为 t_cluster、t_date、t_cons 中绝对值最小者。只报“淘汰 / 存活”和原始统计量。
"""
import numpy as np
import pandas as pd

from . import event_study as ES
from . import longrun
from .evaluate import default_universe, norm_dates

FEATURES = ("e6_fcst_upgrade_60", "e10_seal_ratio")
SIGN_PRIOR = {"e6_fcst_upgrade_60": 1, "e10_seal_ratio": 1}
WINDOW = ("20200102", "20211231")
PRIMARY_H = 10
T_MIN = 1.5
MIN_EVENTS = 30
E10_MIN_PER_DAY = 3
E10_TOP = 1.0 / 3


def _in_window(base, events):
    """只留决策日 td 在 WINDOW 内的事件。"""
    d = norm_dates(base["dates"])
    _, td = ES.align_events(d, base["codes"], events)
    ok = np.array([0 <= t < len(d) and WINDOW[0] <= d[t] <= WINDOW[1] for t in td], bool)
    return events.loc[ok].reset_index(drop=True)


def e10_seal_events(base, seal):
    """封单比例前三分之一的涨停股（事件）与同日其余涨停股（对照池）。返回 (events, 对照池掩码)。"""
    T, N = base["T"], base["N"]
    s = np.asarray(seal, float)
    lu = np.asarray(base["close_lu"], bool) & np.isfinite(s) & default_universe(base)
    d = norm_dates(base["dates"])
    codes = np.asarray(base["codes"]).astype(str)
    rows, pool = [], np.zeros((T, N), bool)
    for t in range(1, T):
        js = np.flatnonzero(lu[t])
        if len(js) < E10_MIN_PER_DAY:
            continue
        r = pd.Series(s[t, js]).rank(pct=True).to_numpy()
        top = js[r > 1 - E10_TOP]
        pool[t, js] = True
        rows += [(codes[j], d[t - 1], float(s[t, j])) for j in top]
    return pd.DataFrame(rows, columns=["code", "ann_date", "value"]), pool


def verdict(res, sign_prior, h=PRIMARY_H):
    c = res["curve"].get(h, {})
    n, t = int(c.get("n_events", 0)), c.get("t", np.nan)
    if n < MIN_EVENTS or not np.isfinite(t):
        return "无法评估", "few_events"
    if abs(t) < T_MIN:
        return "淘汰", "weak"
    if np.sign(t) == np.sign(sign_prior):
        return "存活", "keep"
    return "存活", "sign_flip"


def run_w2e(base, *, trials_path, e6_events, e10_seal, start_order=longrun.START_ORDER):
    """base：设计期 base（含 sw_l1 时对照组按行业匹配并标注）；e6_events：e6_events(g, "fcst_upgrade") 的结果；
    e10_seal：e10_seal_ratio 特征网格。先核对本阶段试验上限，再各跑 1 次（各登记 1 次试验）。"""
    fam = longrun.family("w2e")
    used_before = longrun.check_stage(trials_path, "w2e", len(FEATURES))
    out = {"family": fam, "start_order": start_order, "auth": longrun.AUTH, "window": list(WINDOW),
           "primary_h": PRIMARY_H, "used_before": used_before, "features": {}}
    ev6 = _in_window(base, e6_events[["code", "ann_date"]])
    r6 = ES.event_ar_study(base, ev6, family=fam, name="e6_fcst_upgrade_60", seal_to=WINDOW[1],
                           study="w2e", _trials_path=trials_path)
    ev10, pool = e10_seal_events(base, e10_seal)
    ev10 = _in_window(base, ev10)
    r10 = ES.event_ar_study(base, ev10[["code", "ann_date"]], family=fam, name="e10_seal_ratio",
                            seal_to=WINDOW[1], study="w2e", universe=pool, industry=None, size_buckets=1,
                            mom_buckets=0, min_controls=E10_MIN_PER_DAY, _trials_path=trials_path)
    for name, r in (("e6_fcst_upgrade_60", r6), ("e10_seal_ratio", r10)):
        v, why = verdict(r, SIGN_PRIOR[name])
        out["features"][name] = {"verdict": v, "reason": why, "sign_prior": SIGN_PRIOR[name], "result": r}
    return out


def to_markdown(out):
    def f(v, d=4):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"
    L = [f"# W2E 事件特征重新评估（family={out['family']}，开工令 {out['start_order']}，{out['auth']}）", "",
         f"- 窗口：决策日 {out['window'][0]}..{out['window'][1]}，出场日不越过 {out['window'][1]}；主周期 h = {out['primary_h']}",
         f"- 判定：可用事件 < {MIN_EVENTS} → 无法评估；|t| < {T_MIN} → 淘汰；t 取 t_cluster、t_date、t_cons 中绝对值最小者",
         f"- 本阶段已用试验（运行前）：{out['used_before']}；本次 {len(out['features'])}",
         "- 只报“淘汰 / 存活”和原始统计量；结论由审查方裁定。", "",
         "| 特征 | 事先方向 | 对照口径 | 可用事件 | h | CAR 均值 | t | t_cluster | t_date | t_cons | 结果 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, x in out["features"].items():
        r = x["result"]
        for h in r["horizons"]:
            c = r["curve"][h]
            res = f"{x['verdict']}（{x['reason']}）" if h == out["primary_h"] else ""
            L.append(f"| {name} | {x['sign_prior']:+d} | {r['control']}"
                     + (f"（{r['industry_note']}）" if r.get("industry_note") else "")
                     + f" | {r['n_used']} | {h} | {f(c['mean'])} | {f(c['t'], 2)} | {f(c.get('t_cluster', np.nan), 2)} | "
                     f"{f(c['t_date'], 2)} | {f(c['t_cons'], 2)} | {res} |")
    L += ["", "## 剔除明细", ""]
    for name, x in out["features"].items():
        L.append(f"- {name}：输入 {x['result']['n_input']}，" + "，".join(f"{k} {v}" for k, v in x["result"]["drops"].items()))
    return "\n".join(L) + "\n"
