# -*- coding: utf-8 -*-
"""第三阶段 W3（开工令 SO-20261012-02，预登记 docs/W3_PREREG.md）：W2 存活特征在 2022–2023 年的逐季滚动检验，每个特征 1 次试验。

- 方向事先固定（W2 的方向；lu_seal_5_neg 为 −1；top10_conc_chg 为 +1，D-SO1-2），检验期内不改；
- 测试块：2022Q1..2023Q4 共 8 个季度（决策日 ≥ 20220104，出场日不越过 20231229）；每个季度另报扩展窗口
  （决策日 20200102 起，到该季度第一个决策日之前 h + 1 行为止，标签不进入测试季度 = purge；embargo h 行）上的训练段平均 IC，
  和它的符号是否与固定方向一致（只报告，不参与判定）；
- 统计：主周期 h = 10 的逐日带方向 rank IC（direction × IC）；保守 t（evaluate.conservative_t）；8 个季度的季度平均 IC；
  逐日多空（前后各 10%，h = 1）的年化 Sharpe；DSR，N = 运行时试验台账的累计试验数（全部家族），试验 Sharpe 方差 = 本阶段
  各特征逐日多空 Sharpe 的方差；
- 判定：保守 t ≥ 1.5 且季度平均 IC > 0 的季度 ≥ 5 个 → 存活；否则淘汰。DSR 只报告、不参与判定。
- 事件特征（第二阶段存活者）用事件研究评估器在 2022–2023 年同口径重跑：|t| ≥ 1.5 且与方向同号 → 存活，否则淘汰
  （可用事件 < 30 → 无法评估）。
只报“淘汰 / 存活”和原始统计量。
"""
import json
import os

import numpy as np

from . import event_study as ES
from . import evaluate as E
from . import longrun, overfit, trials
from .research_pipeline import ls_daily

# 对象与事先固定的方向（docs/W3_PREREG.md 第 2 节）：名字 → (主登记表里的特征, 方向)
SUBJECTS = {
    "mom_20": ("mom_20", -1), "mom_60": ("mom_60", -1), "vol_20": ("vol_20", -1), "vol_60": ("vol_60", -1),
    "downside_vol_20": ("downside_vol_20", -1), "skew_20": ("skew_20", -1), "max_ret_20": ("max_ret_20", -1),
    "amihud_20": ("amihud_20", 1), "turnover_20": ("turnover_20", -1), "turn_shock": ("turn_shock", -1),
    "intraday_20": ("intraday_20", -1), "e1_spike_fade": ("e1_spike_fade", -1),
    "e2_holder_drop": ("e2_holder_drop", 1), "e3_inst_net_5": ("e3_inst_net_5", 1),
    "e3_hot_net_5": ("e3_hot_net_5", -1), "turnover_rate_20": ("turnover_rate_20", -1),
    "lu_streak": ("lu_streak", -1), "lu_count_20": ("lu_count_20", -1), "lu_break_20": ("lu_break_20", -1),
    "lu_seal_5_neg": ("lu_seal_5", -1),          # D-SO1-2：新假设，方向由 2020–2021 年数据决定
    "top10_conc_chg": ("top10_conc_chg", 1),     # D-SO1-2：W3 用 +1
    "e10_high_break": ("e10_high_break", -1),
}

FIRST_TEST, LAST_TEST = "20220104", "20231229"
DATA_DIR_NOTE = "方向由 2020–2021 年数据决定"      # D-SO2-2 / D-SO2-4：这类特征的 W3 结果是第一份独立证据
TRAIN_FROM = "20200102"
H = E.PRIMARY_HORIZON
T_MIN = 1.5
MIN_POS_QUARTERS = 5
N_QUARTERS = 8


def quarters(dates):
    """测试段的季度块：[(标签, 起始行, 结束行（不含）)]。"""
    d = E.norm_dates(dates)
    out, cur = [], None
    for t, x in enumerate(d):
        if x < FIRST_TEST or x > LAST_TEST:
            continue
        q = f"{x[:4]}Q{(int(x[4:6]) - 1) // 3 + 1}"
        if cur is None or cur[0] != q:
            if cur is not None:
                out.append(tuple(cur))
            cur = [q, t, t + 1]
        else:
            cur[2] = t + 1
    if cur is not None:
        out.append(tuple(cur))
    return out


def ledger_total(path):
    """试验台账的累计试验数（全部家族，只计 research 来源，按 n_configs 累加）——DSR 的 N。"""
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                if r.get("source", "research") == "research":
                    n += int(r.get("params", {}).get("n_configs", 1))
    return n


def eval_feature(base, feat, direction, U, fwd, fwd1):
    """一个特征的 W3 统计（不登记试验）。"""
    d = np.asarray(E.norm_dates(base["dates"]), dtype=object)
    s = direction * np.asarray(feat, float)
    ic = E.rank_ic_series(s, fwd, U)
    test = (d >= FIRST_TEST) & (d <= LAST_TEST)
    ic_test = np.where(test, ic, np.nan)
    q_rows = []
    for lab, a, b in quarters(base["dates"]):
        tr_end = a - H - 1                              # 训练段标签止于测试季度之前（purge + embargo）
        tr = ic[: max(tr_end, 0)]
        tr = tr[(d[: max(tr_end, 0)] >= TRAIN_FROM)]
        v = ic[a:b]
        q_rows.append({"quarter": lab, "ic_mean": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan,
                       "n_days": int(np.isfinite(v).sum()),
                       "train_ic": float(np.nanmean(tr)) if np.isfinite(tr).any() else np.nan,
                       "train_sign_agrees": bool(np.nanmean(tr) > 0) if np.isfinite(tr).any() else None})
    summ = E.ic_summary(ic_test, H)
    ls = ls_daily(s, fwd1, U & test[:, None])
    ls = ls[test]
    pos = sum(1 for q in q_rows if np.isfinite(q["ic_mean"]) and q["ic_mean"] > 0)
    tc = float(E.conservative_t(ic_test[test], H)) if np.isfinite(ic_test).sum() > 2 else np.nan
    return {"direction": int(direction), "ic_mean": summ.get("ic_mean"), "t_cons": tc,
            "n_days": summ.get("n_days"), "quarters": q_rows, "pos_quarters": pos,
            "ls_sharpe_ann": float(overfit.sharpe(ls)) if np.isfinite(ls).sum() > 2 else np.nan, "_ls": ls}


def verdict(r):
    t = r.get("t_cons")
    if t is None or not np.isfinite(t) or not r.get("n_days"):
        return "无法评估", "no_ic"
    if t >= T_MIN and r["pos_quarters"] >= MIN_POS_QUARTERS:
        return "存活", "keep"
    return "淘汰", "weak_t" if t < T_MIN else "unstable_quarters"


def run_w3(base, subjects, *, trials_path, events=None, start_order=longrun.START_ORDER, prereg=None, stage="w3",
           data_direction=()):
    """subjects：{名字: (特征网格, 方向)}；events：{名字: (events DataFrame, event_ar_study 的参数 dict, 方向)}（第二阶段存活者）。
    先核对本阶段上限，再逐个评估并各登记 1 次试验。"""
    events = events or {}
    if stage not in ("w3", "lib_w3"):
        raise ValueError("stage 只能是 w3 或 lib_w3")
    fam = longrun.family(stage)
    n = len(subjects) + len(events)
    used_before = longrun.check_stage(trials_path, stage, n)
    d = E.norm_dates(base["dates"])
    if d[0] > TRAIN_FROM or d[-1] < LAST_TEST:
        raise ValueError(f"base 的日期 {d[0]}..{d[-1]} 没有覆盖 {TRAIN_FROM}..{LAST_TEST}")
    if d[-1] > LAST_TEST:
        raise PermissionError(f"base 的日期越过 {LAST_TEST}（S10）")
    U = E.default_universe(base)
    fwd = E.forward_returns(base, H, seal_to=LAST_TEST)
    fwd1 = E.forward_returns(base, 1, seal_to=LAST_TEST)
    out = {"family": fam, "start_order": start_order, "auth": longrun.AUTH, "prereg": prereg,
           "used_before": used_before, "n_planned": n, "features": {}, "events": {}}
    for name, (feat, direction) in subjects.items():
        r = eval_feature(base, feat, direction, U, fwd, fwd1)
        r["verdict"], r["reason"] = verdict(r)
        r["direction_note"] = DATA_DIR_NOTE if name in set(data_direction) else ""
        trials.register(stage, fam, name, {"direction": int(direction), "h": H, "prereg": prereg},
                        FIRST_TEST, LAST_TEST,
                        {"ic_mean": r["ic_mean"], "t_cons": r["t_cons"], "pos_quarters": r["pos_quarters"],
                         "verdict": r["verdict"]}, note="w3", _fallback_path=trials_path)
        out["features"][name] = r
    for name, (ev, kw, direction) in events.items():
        dd = np.asarray(d, dtype=object)
        _, td = ES.align_events(d, base["codes"], ev)
        keep = np.array([0 <= t < len(d) and FIRST_TEST <= dd[t] <= LAST_TEST for t in td], bool)
        r = ES.event_ar_study(base, ev.loc[keep].reset_index(drop=True), family=fam, name=name,
                              seal_to=LAST_TEST, study="w3", _trials_path=trials_path, **kw)
        c = r["curve"].get(H, {})
        t, ne = c.get("t", np.nan), int(c.get("n_events", 0))
        if ne < 30 or not np.isfinite(t):
            v = ("无法评估", "few_events")
        elif abs(t) >= T_MIN and np.sign(t) == np.sign(direction):
            v = ("存活", "keep")
        else:
            v = ("淘汰", "weak" if abs(t) < T_MIN else "sign_flip")
        out["events"][name] = {"direction": int(direction), "verdict": v[0], "reason": v[1], "result": r}
    # DSR：N = 累计试验数（运行后，含本阶段）；试验 Sharpe 方差 = 本阶段各特征逐日多空 Sharpe 的方差
    n_total = ledger_total(trials_path)
    srs = []
    for r in out["features"].values():
        x = r["_ls"][np.isfinite(r["_ls"])]
        if len(x) > 2 and np.std(x, ddof=1) > 0:
            srs.append(np.mean(x) / np.std(x, ddof=1))
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else np.nan
    for r in out["features"].values():
        ls = r.pop("_ls")
        if np.isfinite(var_sr) and np.isfinite(ls).sum() > 2:
            r["dsr"], _ = overfit.deflated_sharpe(ls[np.isfinite(ls)], max(n_total, 2), var_sr)
        else:
            r["dsr"] = np.nan
    out["dsr_n"], out["var_sr_trials"] = n_total, var_sr
    return out


def to_markdown(out):
    def f(v, k=4):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{k}f}"
    L = [f"# W3 逐季滚动检验（family={out['family']}，开工令 {out['start_order']}，{out['auth']}）", "",
         f"- 预登记：{out.get('prereg') or '—'}；测试段 {FIRST_TEST}..{LAST_TEST}（8 个季度），主周期 h = {H}，方向事先固定",
         f"- 判定：保守 t ≥ {T_MIN} 且季度平均 IC > 0 的季度 ≥ {MIN_POS_QUARTERS} → 存活；否则淘汰。DSR 只报告",
         f"- DSR 的 N = 累计试验数 {out['dsr_n']}；本阶段运行前已用 {out['used_before']}，本次 {out['n_planned']}",
         "- 只报“淘汰 / 存活”和原始统计量；结论由审查方裁定。", "",
         "| 特征 | 方向 | 方向来源 | IC(10) 均值 | 保守 t | IC 天数 | 正 IC 季度 | 多空年化 Sharpe | DSR | 训练段方向一致的季度 | 结果 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in out["features"].items():
        agree = sum(1 for q in r["quarters"] if q["train_sign_agrees"])
        L.append(f"| {name} | {r['direction']:+d} | {r.get('direction_note') or '事先'} | {f(r['ic_mean'])} | {f(r['t_cons'], 2)} | {r['n_days']} | "
                 f"{r['pos_quarters']}/{len(r['quarters'])} | {f(r['ls_sharpe_ann'], 2)} | {f(r['dsr'], 3)} | "
                 f"{agree}/{len(r['quarters'])} | {r['verdict']}（{r['reason']}） |")
    if out["features"]:
        qs = [q["quarter"] for q in next(iter(out["features"].values()))["quarters"]]
        L += ["", "## 季度平均 IC（带方向）", "", "| 特征 | " + " | ".join(qs) + " |",
              "|---|" + "---|" * len(qs)]
        for name, r in out["features"].items():
            L.append(f"| {name} | " + " | ".join(f(q["ic_mean"]) for q in r["quarters"]) + " |")
    if out["events"]:
        L += ["", "## 事件特征（事件研究，2022–2023）", "",
              "| 特征 | 方向 | 可用事件 | CAR(10) | t | 结果 |", "|---|---|---|---|---|---|"]
        for name, x in out["events"].items():
            c = x["result"]["curve"].get(H, {})
            L.append(f"| {name} | {x['direction']:+d} | {x['result']['n_used']} | {f(c.get('mean'))} | "
                     f"{f(c.get('t'), 2)} | {x['verdict']}（{x['reason']}） |")
    return "\n".join(L) + "\n"
