# -*- coding: utf-8 -*-
"""R1 研究流水线：integrity → W2 淘汰 → W3 滚动组合 → PBO → DSR，一次跑完，输出标准化报告。

入口是 scripts/research_run.py（真实数据，Zcode 在本机运行）；本模块不读任何数据，只接收调用方给的 base，
所以测试可以直接喂合成数据。各阶段的口径事先固定，不随结果调整：

| 阶段 | 数据段 | 做什么 | 停止条件 |
|---|---|---|---|
| 0 守卫 | — | family、开工令必填；base 只能是设计期 20200101..20231229；按计划的配置数检查本周预算 | 任何一项不满足直接报错，什么也不算 |
| 1 integrity | 全窗口（不算收益） | 每个特征过截断一致性测试 | 有失败 → 停，不计算任何收益 |
| 2 W2 淘汰 | 决策日 ≤ 20211231，标签也不越过 | evaluate_feature + elimination（只淘汰，不挑选） | 没有 keep → 停 |
| 3 W3 组合 | 测试段 20220104..20231229 | 只用 keep 的特征；岭回归 + 嵌套选 alpha（主模型）；另跑等权和固定 alpha 的岭回归，作为 PBO 的候选配置 | — |
| 4 PBO | 测试段 | 候选配置（等权 + 每个 alpha 的岭回归）逐日多空收益的 CSCV（10 段） | — |
| 5 DSR | 测试段 | 主模型逐日多空收益；试验次数 = 本家族累计登记的全部配置数 | — |

逐日多空收益：t 日分数前 10% 减后 10%，收益为 t+1 开盘到 t+2 开盘（1 日周期的 forward_returns，退市记 −1）。
门槛（README_ALPHA_FACTORY）：PBO < 0.2，DSR ≥ 0.95。报告只核对门槛，**不构成显著性结论**。
每次评估、训练都登记试验（trials.register）；预算按计划的总配置数事先检查。
"""
import json
import os
import re
import subprocess

import numpy as np

from . import evaluate as E
from . import model as M
from . import overfit as O
from . import trials
from . import truncation

DESIGN_FROM, DESIGN_TO = "20200101", "20231229"
SCREEN_END = "20211231"                         # W2 淘汰窗口终点（W3 第一个测试段之前）
FIRST_TEST = "20220104"                         # W3 第一个测试段
PBO_BLOCKS = 10
PBO_MAX, DSR_MIN = 0.2, 0.95
LS_Q = 0.1
DEGENERATE_CORR = 0.99                          # 候选配置两两相关都高于它 → PBO 标记为无信息
START_ORDER_RE = re.compile(r"^(REVIEW_\d{3,}|SO-\d{8}-\d{2})$")   # 审查意见编号或开工令编号（SO-YYYYMMDD-NN）
INTEGRITY_POINTS = 6


def planned_configs(n_features, alphas=M.RIDGE_ALPHAS):
    """本次运行会登记的配置总数：W2 每个特征 1 个；主模型（嵌套选 alpha）len(alphas) 个；
    PBO 候选里等权 1 个、固定 alpha 的岭回归 len(alphas) 个。按全部特征都进入 W3 的上限计。"""
    return int(n_features) + 2 * len(alphas) + 1


def check_start_order(start_order):
    if not start_order or not START_ORDER_RE.match(str(start_order)):
        raise ValueError(f"开工令必填，格式为 REVIEW_<编号>（例如 REVIEW_106）或 SO-YYYYMMDD-NN"
                         f"（例如 SO-20261012-01）：{start_order!r}")
    return str(start_order)


def check_window(base):
    d = E.norm_dates(base["dates"])
    if d[0] < DESIGN_FROM or d[-1] > DESIGN_TO:
        raise PermissionError(f"base 的日期 {d[0]}..{d[-1]} 超出设计期 {DESIGN_FROM}..{DESIGN_TO}"
                              "（S10：研究流水线只用设计期数据）")
    if d[0] > SCREEN_END or d[-1] < FIRST_TEST:
        raise ValueError(f"base 的日期 {d[0]}..{d[-1]} 没有同时覆盖 W2 淘汰窗口和 W3 测试段")
    return d


def ls_daily(score, fwd1, universe, q=LS_Q):
    """逐日多空收益：分数前 q 减后 q（等权）。样本不足 20 只的日子为 NaN。"""
    T = score.shape[0]
    out = np.full(T, np.nan)
    for t in range(T):
        m = universe[t] & np.isfinite(score[t]) & np.isfinite(fwd1[t])
        n = int(m.sum())
        k = int(n * q)
        if n < 20 or k < 1:
            continue
        s, r = score[t, m], fwd1[t, m]
        o = np.argsort(s, kind="stable")
        out[t] = float(r[o[-k:]].mean() - r[o[:k]].mean())
    return out


def _sr(x):
    x = x[np.isfinite(x)]
    return float(np.mean(x) / np.std(x, ddof=1)) if len(x) > 2 and np.std(x, ddof=1) > 0 else np.nan


def _git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _clean(x):
    """JSON 友好：numpy → Python，NaN/inf → None。"""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def run(base, features, *, family, start_order, trials_path=None, neutralize_how=None,
        n_points=INTEGRITY_POINTS, alphas=M.RIDGE_ALPHAS):
    """跑完整条流水线，返回结果 dict（to_markdown 生成报告）。features：{名称: registry.Feature}。
    trials_path：试验登记文件；None = 本机正式登记表（protocol.EXPERIMENTS_P）。"""
    if not family:
        raise ValueError("research_run 需要显式传 family（S10、试验登记）")
    start_order = check_start_order(start_order)
    d = check_window(base)
    if not features:
        raise ValueError("没有要检验的特征")
    from vinf.research.protocol import EXPERIMENTS_P
    tpath = trials_path or EXPERIMENTS_P
    n_plan = planned_configs(len(features), alphas)
    used_before = trials.check_budget(tpath, n_plan, family)          # 不够直接 RuntimeError
    res = {"family": family, "start_order": start_order, "commit": _git_commit(),
           "window": [d[0], d[-1]], "screen_end": SCREEN_END, "first_test": FIRST_TEST,
           "h": E.PRIMARY_HORIZON, "neutralize": neutralize_how, "features": list(features),
           "budget": {"weekly": trials.WEEKLY_BUDGET, "used_before": used_before, "planned": n_plan},
           "thresholds": {"pbo_max": PBO_MAX, "dsr_min": DSR_MIN}}

    # ---- 1 integrity（不计算任何收益）----
    integ = truncation.check_all(features, base, n_points=n_points)
    res["integrity"] = {n: {"ok": ok, "failures": det["failures"]} for n, (ok, det) in integ.items()}
    bad = [n for n, (ok, _) in integ.items() if not ok]
    if bad:
        res["status"] = "integrity_failed"
        res["stopped_at"] = f"integrity：{bad} 没有通过截断一致性测试，未计算任何收益"
        return res

    # ---- 2 W2 淘汰 ----
    feats = {n: f.compute(base).astype(np.float32) for n, f in features.items()}
    U = E.default_universe(base)
    sp = {n: f.sign_prior for n, f in features.items()}
    reps = [E.evaluate_feature(n, feats[n], base, U, sign_prior=sp[n], end=SCREEN_END) for n in feats]
    dd = np.array(d)
    corr = E.feature_corr(feats, U & (dd <= SCREEN_END)[:, None])
    status = E.elimination(reps, corr)
    trials.register("research_run_W2", family, "+".join(feats),
                    {"features": list(feats), "start_order": start_order},
                    d[0], SCREEN_END, {"status": status}, n_configs=len(feats),
                    _fallback_path=trials_path)
    res["w2"] = {"reports": reps, "status": status,
                 "corr": corr.round(4).to_dict() if hasattr(corr, "to_dict") else None}
    keep = [n for n in feats if status[n] == "keep"]
    res["w2"]["keep"] = keep
    if not keep:
        res["status"] = "no_survivors"
        res["stopped_at"] = "W2：没有特征通过淘汰（keep 为空），不做 W3"
        return res

    # ---- 3 W3 组合 ----
    kf = {n: feats[n] for n in keep}
    wkw = dict(h=E.PRIMARY_HORIZON, universe=U, first_test=FIRST_TEST, last_test=DESIGN_TO,
               neutralize_how=neutralize_how, family=family, _trials_path=trials_path)
    main_score, main_meta = M.walk_forward_predict(base, kf, M.Ridge, ridge_alphas=alphas, **wkw)
    configs = {"equal_weight": M.walk_forward_predict(
        base, kf, lambda: M.EqualWeight(sign_prior={n: sp[n] for n in keep}), **wkw)[0]}
    for a in alphas:
        configs[f"ridge_{a:g}"] = M.walk_forward_predict(
            base, kf, lambda a=a: M.Ridge(a), **wkw)[0]
    fwd1 = E.forward_returns(base, 1, seal_to=DESIGN_TO)
    test = dd >= FIRST_TEST
    ic = M.oos_ic(base, main_score, E.PRIMARY_HORIZON, U)
    ic[~test] = np.nan
    ls_main = ls_daily(main_score, fwd1, U)
    ls_main[~test] = np.nan
    res["w3"] = {"keep": keep, "blocks": main_meta["blocks"],
                 "oos_ic": E.ic_summary(ic, E.PRIMARY_HORIZON, base["dates"]),
                 "ls_daily_mean": float(np.nanmean(ls_main)) if np.isfinite(ls_main).any() else np.nan,
                 "ls_sharpe_ann": O.sharpe(ls_main)}

    # ---- 4 PBO ----
    ls_cfg = {}
    for k, s in configs.items():
        x = ls_daily(s, fwd1, U)
        x[~test] = np.nan
        ls_cfg[k] = x
    Mx = np.column_stack([ls_cfg[k] for k in configs])
    Mx = Mx[np.isfinite(Mx).all(axis=1)]
    try:
        pbo, pdet = O.pbo_cscv(Mx, n_blocks=PBO_BLOCKS)
    except ValueError as e:
        pbo, pdet = np.nan, {"reason": str(e)}
    # 候选配置几乎相同（例如只有 1 个特征进入 W3）时，CSCV 的排名全是并列，PBO 没有信息量：照算照报，另加标记
    cc = np.corrcoef(Mx.T) if len(Mx) > 2 and Mx.shape[1] > 1 else np.ones((1, 1))
    min_corr = float(np.nanmin(cc)) if np.isfinite(cc).any() else np.nan
    pdet["min_pair_corr"] = min_corr
    pdet["degenerate"] = bool(np.isfinite(min_corr) and min_corr > DEGENERATE_CORR)
    res["pbo"] = {"pbo": pbo, "detail": pdet, "configs": list(configs), "n_periods": int(len(Mx)),
                  "sharpe_ann": {k: O.sharpe(v) for k, v in ls_cfg.items()}}

    # ---- 5 DSR ----
    n_trials = trials.family_total(tpath, family)
    srs = [_sr(v) for v in ls_cfg.values()]
    fwdh_screen = E.forward_returns(base, 1, seal_to=SCREEN_END)
    scr = dd <= SCREEN_END
    for n in feats:                                                   # W2 各特征（按方向）的逐日多空
        r = next(r for r in reps if r["name"] == n)
        sgn = sp[n] or (np.sign(r["decay"][E.PRIMARY_HORIZON]["ic_mean"]) or 1)
        x = ls_daily(sgn * feats[n].astype(float), fwdh_screen, U)
        x[~scr] = np.nan
        srs.append(_sr(x))
    srs = np.array([s for s in srs if np.isfinite(s)])
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else np.nan
    if np.isfinite(var_sr):
        dsr, ddet = O.deflated_sharpe(ls_main, max(n_trials, 2), var_sr)
    else:
        dsr, ddet = np.nan, {"reason": "试验 Sharpe 少于 2 个，无法估计方差"}
    res["dsr"] = {"dsr": dsr, "detail": ddet, "n_trials": n_trials, "var_sr_trials": var_sr,
                  "n_sr_for_var": int(len(srs))}
    res["gates"] = {"pbo_ok": bool(np.isfinite(pbo) and pbo < PBO_MAX),
                    "dsr_ok": bool(np.isfinite(dsr) and dsr >= DSR_MIN)}
    res["status"] = "complete"
    return res


# ---------------- 只做 W2（SO-20261012-01） ----------------

def run_w2(base, features, *, family, start_order, trials_path, budget=None, budget_auth=None,
           prereg=None, dsr_n=None, frozen_path=None, freeze_skip=(), n_points=INTEGRITY_POINTS):
    """只做 integrity → W2 淘汰（决策日 ≤ SCREEN_END，标签也不越过），并在同一窗口上报告 PBO 和 DSR；不做 W3。

    口径（docs/W2_PREREG.md 事先登记）：
    - 预算：本周全部家族合计（不分家族）的已用数 + 特征数 ≤ budget；budget 不是默认值时必须给 budget_auth（用户签发的授权号）。
    - 试验登记：integrity 通过后、计算任何收益之前，**每个特征登记一条**（study = W2，n_configs = 1），按登记顺序；
      之后任何特征出错就停，不重跑、不另记。
    - 淘汰：E.evaluate_feature + E.elimination（|保守 t| < 1.5 → weak；事先方向相反 → sign_flip；与更早未淘汰特征
      |相关| > 0.9 → redundant），主周期 h = 10。
    - sign_prior = 0 的特征：方向 = W2 窗口内 h = 10 平均 IC 的符号，用 sign_freeze.freeze_sign 写进 frozen_signs
      （不另记试验，随该特征的 W2 试验）；freeze_skip 里的特征不写（以本机冻结结果为准），只在报告里给出云端算出的方向。
    - 逐日多空：分数 × 方向（sign_prior，或上面的方向）的前 10% 减后 10%，1 日收益（t+1 开盘到 t+2 开盘），只取 W2 窗口。
    - PBO：上述 len(features) 条逐日多空收益做 CSCV（PBO_BLOCKS 段），缺失日按缺失处理。
    - DSR：每个特征的逐日多空，试验次数 N = dsr_n（默认特征数），试验 Sharpe 方差 = 各特征逐期 Sharpe 的方差。"""
    import traceback
    if not family:
        raise ValueError("run_w2 需要显式传 family（S10、试验登记）")
    if not trials_path:
        raise ValueError("run_w2 需要显式给试验登记文件 trials_path")
    start_order = check_start_order(start_order)
    d = check_window(base)
    if not features:
        raise ValueError("没有要检验的特征")
    names = list(features)
    if budget is not None and budget != trials.WEEKLY_BUDGET and not budget_auth:
        raise PermissionError(f"预算 {budget} 不是默认的 {trials.WEEKLY_BUDGET}：需要用户签发的授权号（budget_auth）")
    budget = trials.WEEKLY_BUDGET if budget is None else int(budget)
    used_before = trials.check_budget(trials_path, len(names), None, budget=budget)
    dsr_n = int(dsr_n or len(names))
    res = {"stage": "w2", "family": family, "start_order": start_order, "commit": _git_commit(),
           "prereg": prereg, "window": [d[0], d[-1]], "screen_end": SCREEN_END, "h": E.PRIMARY_HORIZON,
           "features": names, "neutralize": None,
           "budget": {"weekly": budget, "auth": budget_auth, "used_before": used_before, "planned": len(names)},
           "dsr_n": dsr_n}

    # ---- 1 integrity（不计算任何收益）----
    try:
        integ = truncation.check_all(features, base, n_points=n_points)
    except Exception as e:                                         # noqa: BLE001  出错原文照报，不重跑
        res["status"] = "error"
        res["stopped_at"] = "integrity 计算出错（未登记任何试验）"
        res["error"] = "".join(traceback.format_exception(e))
        return res
    res["integrity"] = {n: {"ok": ok, "failures": det["failures"]} for n, (ok, det) in integ.items()}
    bad = [n for n, (ok, _) in integ.items() if not ok]
    if bad:
        res["status"] = "integrity_failed"
        res["stopped_at"] = f"integrity：{bad} 没有通过截断一致性测试，未登记试验、未计算任何收益"
        return res

    # ---- 2 先登记（每个特征一条），再计算 ----
    for i, n in enumerate(names):
        trials.register("W2", family, n,
                        {"order": i + 1, "of": len(names), "start_order": start_order, "prereg": prereg,
                         "budget_auth": budget_auth, "sign_prior": int(features[n].sign_prior)},
                        d[0], SCREEN_END, {"stage": "preregistered"}, n_configs=1, _fallback_path=trials_path)
    res["trials_registered"] = len(names)

    U = E.default_universe(base)
    dd = np.array(d)
    scr = dd <= SCREEN_END
    fwd1 = E.forward_returns(base, 1, seal_to=SCREEN_END)
    feats, reps = {}, []
    for n in names:
        try:
            feats[n] = features[n].compute(base).astype(np.float32)
            reps.append(E.evaluate_feature(n, feats[n], base, U, sign_prior=features[n].sign_prior,
                                           end=SCREEN_END))
        except Exception as e:                                     # noqa: BLE001
            res["status"] = "error"
            res["stopped_at"] = f"W2：特征 {n} 运行出错，停止（不重跑、不另记试验）"
            res["error"] = "".join(traceback.format_exception(e))
            res["w2"] = {"reports": reps}
            return res
    corr = E.feature_corr(feats, U & scr[:, None])
    status = E.elimination(reps, corr)
    res["w2"] = {"reports": reps, "status": status, "corr": corr.round(4).to_dict()}

    # ---- 3 方向：sign_prior，或 W2 窗口内 IC 的符号（sign_prior = 0 的写进 frozen_signs） ----
    from . import sign_freeze
    direction, frozen = {}, {}
    for r in reps:
        n, sp = r["name"], int(features[r["name"]].sign_prior)
        if sp:
            direction[n] = sp
            continue
        ic_sign = int(np.sign(r["decay"][E.PRIMARY_HORIZON]["ic_mean"])) or 1
        direction[n] = ic_sign
        if n in freeze_skip:
            frozen[n] = {"cloud_sign": ic_sign, "written": False, "note": "以本机冻结结果为准，云端不写"}
            continue
        rec = sign_freeze.freeze_sign(n, base, feats[n], family=family, path=frozen_path, register=False,
                                      trial_note=f"W2 试验（{start_order}）")
        frozen[n] = {"cloud_sign": ic_sign, "written": True, "frozen_sign": rec["sign"],
                     "ic_mean": rec["ic_mean"], "n_days": rec["n_days"]}
    res["w2"]["direction"] = direction
    res["w2"]["frozen_signs"] = frozen

    # ---- 4 逐日多空、PBO、DSR（都只在 W2 窗口） ----
    ls = {}
    for n in names:
        x = ls_daily(direction[n] * feats[n].astype(float), fwd1, U)
        x[~scr] = np.nan
        ls[n] = x
    srs = {n: _sr(x) for n, x in ls.items()}
    fin = np.array([v for v in srs.values() if np.isfinite(v)])
    var_sr = float(np.var(fin, ddof=1)) if len(fin) > 1 else np.nan
    dsr = {}
    for n, x in ls.items():
        if np.isfinite(var_sr):
            v, det = O.deflated_sharpe(x, max(dsr_n, 2), var_sr)
        else:
            v, det = np.nan, {"reason": "试验 Sharpe 少于 2 个，无法估计方差"}
        dsr[n] = {"dsr": v, "detail": det}
    Mx = np.column_stack([ls[n] for n in names])[scr]
    Mx = Mx[np.isfinite(Mx).any(axis=1)]
    try:
        pbo, pdet = O.pbo_cscv(Mx, n_blocks=PBO_BLOCKS)
    except ValueError as e:
        pbo, pdet = np.nan, {"reason": str(e)}
    best = max((n for n in names if np.isfinite(srs[n])), key=lambda n: srs[n], default=None)
    res["w2"]["ls"] = {n: {"sharpe_ann": O.sharpe(ls[n]), "sr_per_period": srs[n],
                           "n_days": int(np.isfinite(ls[n]).sum()), "dsr": dsr[n]["dsr"]} for n in names}
    res["pbo"] = {"pbo": pbo, "detail": pdet, "n_periods": int(len(Mx)), "n_configs": len(names)}
    res["dsr"] = {"n_trials": dsr_n, "var_sr_trials": var_sr, "best": best,
                  "best_dsr": dsr[best]["dsr"] if best else np.nan,
                  "best_detail": dsr[best]["detail"] if best else {}}
    res["w2"]["survivors"] = [n for n in names if status[n] in ("keep", "sign_flip")]
    res["w2"]["eliminated"] = {n: status[n] for n in names if status[n] in ("weak", "redundant")}
    res["status"] = "w2_complete"
    return res


def w2_markdown(res, categories=None):
    """W2 报告（只放汇总统计，不放逐股数据）。"""
    def f(v, n=4):
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}f}"
    categories = categories or {}
    L = [f"# W2 淘汰报告（family={res['family']}，开工令 {res['start_order']}）", "",
         f"- 状态：**{res.get('status')}**" + (f"（{res['stopped_at']}）" if res.get("stopped_at") else ""),
         f"- 预登记：{res.get('prereg') or '—'}；代码版本：{res.get('commit') or '—'}",
         f"- 数据窗口 {res['window'][0]}..{res['window'][1]}；**只用决策日 ≤ {res['screen_end']}**（标签也不越过）；"
         f"主周期 h = {res['h']}；中性化：无（sw_l1 未使用）",
         f"- 试验预算：本周已用 {res['budget']['used_before']}，本次 {res['budget']['planned']}，上限 "
         f"{res['budget']['weekly']}（授权 {res['budget']['auth'] or '—'}）",
         "- 只报告“淘汰 / 存活”和原始统计量；结论由审查方裁定。", ""]
    if res.get("error"):
        L += ["## 出错原文", "", "```", res["error"].rstrip(), "```", ""]
    if "integrity" in res:
        bad = [n for n, r in res["integrity"].items() if not r["ok"]]
        L += ["## 1 integrity（截断一致性）", "",
              f"- {len(res['integrity'])} 个特征，未通过：{', '.join(bad) or '无'}", ""]
    if "status" in res.get("w2", {}):
        w = res["w2"]
        st = w["status"]
        cnt = {k: sum(1 for v in st.values() if v == k) for k in ("keep", "sign_flip", "weak", "redundant")}
        L += [f"## 2 淘汰结果：存活 {cnt['keep'] + cnt['sign_flip']}（keep {cnt['keep']}，sign_flip {cnt['sign_flip']}），"
              f"淘汰 {cnt['weak'] + cnt['redundant']}（weak {cnt['weak']}，redundant {cnt['redundant']}）", "",
              "| # | 特征 | 类别 | sign_prior | 方向 | IC(10) 均值 | 保守 t | t(NW 2h) | t(不重叠) | IC 天数 | "
              "逐日多空年化 Sharpe | DSR | 结果 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(w["reports"]):
            n = r["name"]
            p = r["decay"][E.PRIMARY_HORIZON]
            lsr = w["ls"][n]
            out = {"keep": "存活", "sign_flip": "存活（sign_flip，待复核）", "weak": "淘汰（weak）",
                   "redundant": "淘汰（redundant）"}[st[n]]
            L.append(f"| {i + 1} | {n} | {categories.get(n, '')} | {r['sign_prior']:+d} | {w['direction'][n]:+d} | "
                     f"{f(p['ic_mean'])} | {f(p['t_nw'], 2)} | {f(p['t_nw_lag2h'], 2)} | {f(p['t_nonoverlap'], 2)} | "
                     f"{p['n_days']} | {f(lsr['sharpe_ann'], 2)} | {f(lsr['dsr'], 3)} | {out} |")
        if w.get("frozen_signs"):
            L += ["", "### sign_prior = 0 的方向（W2 窗口 h = 10 平均 IC 的符号）", "",
                  "| 特征 | 云端方向 | 写进 frozen_signs | 说明 |", "|---|---|---|---|"]
            for n, x in w["frozen_signs"].items():
                L.append(f"| {n} | {x['cloud_sign']:+d} | {'是' if x['written'] else '否'} | "
                         f"{x.get('note') or ('IC 均值 ' + f(x.get('ic_mean')) + '，' + str(x.get('n_days')) + ' 天')} |")
    if "pbo" in res:
        p = res["pbo"]
        L += ["", f"## 3 PBO（CSCV，{PBO_BLOCKS} 段；{p['n_configs']} 个特征的逐日多空；{p['n_periods']} 个交易日）", "",
              f"- PBO = {f(p['pbo'], 3)}" + (f"（未能计算：{p['detail']['reason']}）" if "reason" in p["detail"] else
                                           f"（划分 {p['detail'].get('n_splits')}，λ 中位数 {f(p['detail'].get('lambda_median'), 3)}）")]
    if "dsr" in res:
        q = res["dsr"]
        L += ["", "## 4 DSR", "",
              f"- 试验次数 N = {q['n_trials']}（事先固定），试验 Sharpe 方差 {f(q['var_sr_trials'], 6)}",
              f"- 逐日多空 Sharpe 最高的特征：{q['best'] or '—'}，DSR = {f(q['best_dsr'], 3)}；各特征的 DSR 见上表"]
    return "\n".join(L) + "\n"


def to_markdown(res):
    def f(v, n=4):
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}f}"
    L = [f"# 研究流水线报告（family={res['family']}，开工令 {res['start_order']}）", "",
         f"- 状态：**{res.get('status', '?')}**" + (f"（{res['stopped_at']}）" if res.get("stopped_at") else ""),
         f"- 数据窗口 {res['window'][0]}..{res['window'][1]}；W2 淘汰窗口截至 {res['screen_end']}；"
         f"W3 测试段自 {res['first_test']}；主周期 h = {res['h']}；中性化：{res['neutralize'] or '无'}",
         f"- 代码版本：{res.get('commit') or '未知'}",
         f"- 试验预算：本周已用 {res['budget']['used_before']}，本次计划 {res['budget']['planned']}，"
         f"上限 {res['budget']['weekly']}",
         "- **本报告只核对事先固定的门槛，不构成显著性结论。**", "",
         "## 1 integrity（截断一致性）", "",
         "| 特征 | 结果 | 失败点 |", "|---|---|---|"]
    for n, r in res["integrity"].items():
        L.append(f"| {n} | {'通过' if r['ok'] else '**失败**'} | "
                 f"{', '.join(str(x['t']) for x in r['failures']) or '—'} |")
    if "w2" in res:
        L += ["", f"## 2 W2 淘汰（决策日 ≤ {res['screen_end']}，只淘汰不挑选）", "",
              E.to_markdown(res["w2"]["reports"], res["w2"]["status"]), "",
              f"进入 W3：{', '.join(res['w2']['keep']) or '无'}"]
    if "w3" in res:
        w = res["w3"]
        oi = w["oos_ic"]
        L += ["", f"## 3 W3 滚动组合（测试段 {res['first_test']} 起）", "",
              f"- 主模型：岭回归，按块嵌套选 alpha；特征 {len(w['keep'])} 个",
              f"- 测试段 IC 均值 {f(oi['ic_mean'])}，保守 t {f(oi['t_nw'], 2)}，天数 {oi['n_days']}",
              f"- 逐日多空（前后 10%，1 日）均值 {f(w['ls_daily_mean'], 5)}，年化 Sharpe {f(w['ls_sharpe_ann'], 2)}",
              "", "| 测试段 | 选中 alpha | 换手 | 重要性最高 |", "|---|---|---|---|"]
        for b in w["blocks"]:
            sel = (b.get("ridge_selection") or {}).get("alpha")
            imp = b.get("importance") or {}
            top = max(imp, key=imp.get) if imp else "—"
            L.append(f"| {b['test']} | {sel if sel is not None else '—'} | {f(b['turnover'], 2)} | {top} |")
        if oi.get("by_year"):
            L += ["", "按年 IC：" + "；".join(f"{y} {f(v)}" for y, v in oi["by_year"].items())]
    if "pbo" in res:
        p = res["pbo"]
        L += ["", f"## 4 PBO（CSCV，{PBO_BLOCKS} 段，{p['n_periods']} 个交易日）", "",
              f"- PBO = {f(p['pbo'], 3)}（门槛 < {PBO_MAX}）",
              "- 候选配置年化 Sharpe：" + "；".join(f"{k} {f(v, 2)}" for k, v in p["sharpe_ann"].items())]
        if "reason" in p["detail"]:
            L.append(f"- 未能计算：{p['detail']['reason']}")
        if p["detail"].get("degenerate"):
            L.append(f"- **注意**：候选配置几乎相同（两两相关最低 {f(p['detail']['min_pair_corr'], 3)}），"
                     "排名全是并列，这时的 PBO 没有信息量，不能据此判断过拟合程度。")
    if "dsr" in res:
        q = res["dsr"]
        L += ["", "## 5 DSR（deflated Sharpe）", "",
              f"- DSR = {f(q['dsr'], 3)}（门槛 ≥ {DSR_MIN}）；本家族累计试验配置数 {q['n_trials']}；"
              f"试验 Sharpe 方差 {f(q['var_sr_trials'], 6)}（{q['n_sr_for_var']} 个）"]
        if "reason" in q["detail"]:
            L.append(f"- 未能计算：{q['detail']['reason']}")
    if "gates" in res:
        g = res["gates"]
        L += ["", "## 6 门槛核对", "",
              f"- PBO < {PBO_MAX}：{'是' if g['pbo_ok'] else '否'}",
              f"- DSR ≥ {DSR_MIN}：{'是' if g['dsr_ok'] else '否'}",
              "- 门槛只是进入下一步审查的必要条件；结论由审查方裁定。"]
    return "\n".join(L) + "\n"


def write_outputs(res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    md = os.path.join(out_dir, "REPORT.md")
    js = os.path.join(out_dir, "result.json")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write(to_markdown(res))
    with open(js, "w", encoding="utf-8") as fh:
        json.dump(_clean(res), fh, ensure_ascii=False, indent=1, allow_nan=False)
    return md, js
