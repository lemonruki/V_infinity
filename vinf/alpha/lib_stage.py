# -*- coding: utf-8 -*-
"""第四阶段：库内 W2（2020–2021 淘汰）与库内 W3（2022–2023 逐季检验）。预登记 docs/LIB_PREREG.md。

库内 W2 与 research_pipeline.run_w2 同一套口径（evaluate_feature、elimination、保守 t、方向、逐日多空、PBO、DSR），
区别只在内存：359 个公式不同时保存全量网格，逐个计算后只留下 W2 窗口每 5 天一行（相关性用，与 evaluate.feature_corr
every=5 完全相同）和逐日多空序列。
- 开始前核对可计算清单的 sha256（与 docs/LIB_CATALOG.md 一致）、本阶段上限；integrity 通过后、计算收益之前每个公式登记 1 次试验；
- sign_prior = 0 的公式：方向 = W2 窗口 h = 10 平均 IC 的符号，写进库自己的冻结文件 vinf/alpha/library/frozen_signs.json
  （不碰主登记表的 frozen_signs.json，不另记试验）；sign_flip 的方向取 −1；
- 存活者 > 85 时，按登记顺序在存活者之间用 |ρ| > 0.7 再做一轮冗余淘汰；仍 > 85 就停止，报告审查方裁定。
"""
import hashlib
import os
import traceback

import numpy as np

from . import evaluate as E
from . import longrun, overfit, trials, truncation
from .research_pipeline import SCREEN_END, ls_daily, _sr, PBO_BLOCKS, check_window

LIB_FROZEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library", "frozen_signs.json")
CORR_EVERY = 5
W3_CAP = 93                       # D-SO2-4：库内 W3 上限 85 → 93（淘汰规则不变；本次库内 W2 已按 85 停下，不重跑）
TIGHT_CORR = 0.7
INTEGRITY_POINTS = 2


def ok_names_hash(names):
    return hashlib.sha256(",".join(names).encode()).hexdigest()


def run_lib_w2(base, features, *, trials_path, expect_hash, prereg=None, frozen_path=LIB_FROZEN,
               n_points=INTEGRITY_POINTS, start_order=longrun.START_ORDER):
    """features：LIB_REGISTRY（登记顺序）。返回结果 dict（status、survivors、direction、pbo、dsr 等）。"""
    names = list(features)
    got = ok_names_hash(names)
    if got != expect_hash:
        raise ValueError(f"可计算清单与预登记不一致（sha256 {got} ≠ {expect_hash}）：停止")
    fam = longrun.family("lib_w2")
    used_before = longrun.check_stage(trials_path, "lib_w2", len(names))
    d = check_window(base)
    res = {"stage": "lib_w2", "family": fam, "start_order": start_order, "prereg": prereg, "auth": longrun.AUTH,
           "used_before": used_before, "features": names, "list_sha256": got, "window": [d[0], SCREEN_END]}
    # ---- 1 integrity（真实数据上每个公式 n_points 个截断点；合成数据上测试已逐个检查）----
    bad = []
    for n in names:
        try:
            ok, det = truncation.check_feature(features[n], base, n_points=n_points)
        except Exception as e:                                  # noqa: BLE001  原样报告，不重跑
            res.update(status="error", stopped_at=f"integrity：{n} 计算出错（未登记任何试验）",
                       error="".join(traceback.format_exception(e)))
            return res
        if not ok:
            bad.append({"name": n, "failures": det["failures"]})
    if bad:
        res.update(status="integrity_failed", stopped_at="integrity 未通过，未登记试验", integrity_failed=bad)
        return res
    # ---- 2 先登记，再计算 ----
    for i, n in enumerate(names):
        trials.register("lib_W2", fam, n, {"order": i + 1, "of": len(names), "prereg": prereg,
                                           "sign_prior": int(features[n].sign_prior)},
                        d[0], SCREEN_END, {"stage": "preregistered"}, n_configs=1, _fallback_path=trials_path)
    res["trials_registered"] = len(names)
    U = E.default_universe(base)
    dd = np.asarray(d, dtype=object)
    scr = dd <= SCREEN_END
    fwd1 = E.forward_returns(base, 1, seal_to=SCREEN_END)
    sub_rows = np.arange(0, base["T"], CORR_EVERY)
    U_sub = (U & scr[:, None])[sub_rows]
    sub, reps, ls = {}, [], {}
    for n in names:
        try:
            x = features[n].compute(base).astype(np.float32)
            r = E.evaluate_feature(n, x, base, U, sign_prior=features[n].sign_prior, end=SCREEN_END)
        except Exception as e:                                  # noqa: BLE001
            res.update(status="error", stopped_at=f"库内 W2：{n} 运行出错，停止（不重跑、不另记试验）",
                       error="".join(traceback.format_exception(e)), reports=reps)
            return res
        sp = int(features[n].sign_prior)
        direction = sp or (int(np.sign(r["decay"][E.PRIMARY_HORIZON]["ic_mean"])) or 1)
        r["direction"] = direction
        reps.append(r)
        sub[n] = x[sub_rows]
        y = ls_daily(direction * x.astype(float), fwd1, U)
        y[~scr] = np.nan
        ls[n] = y
        del x
    corr = E.feature_corr(sub, U_sub, every=1)
    status = E.elimination(reps, corr)
    surv = [n for n in names if status[n] in ("keep", "sign_flip")]
    tight = None
    if len(surv) > W3_CAP:
        kept, tight = [], {}
        for n in surv:
            if any(abs(corr.loc[n, k]) > TIGHT_CORR for k in kept):
                tight[n] = "redundant_0.7"
            else:
                kept.append(n)
        surv = kept
    # ---- 3 方向：sign_prior；sign_flip → −1；sign_prior = 0 → IC 符号，写库自己的冻结文件 ----
    from . import sign_freeze
    direction = {}
    for r in reps:
        n = r["name"]
        if features[n].sign_prior:
            direction[n] = -int(features[n].sign_prior) if status[n] == "sign_flip" else int(features[n].sign_prior)
        else:
            direction[n] = r["direction"]
            if n in surv:
                sign_freeze.freeze_sign(n, base, features[n].compute(base), family=fam, path=frozen_path,
                                        register=False, trial_note=f"库内 W2 试验（{start_order}）")
    # ---- 4 PBO、DSR（N = 累计试验数）----
    srs = {n: _sr(x) for n, x in ls.items()}
    fin = np.array([v for v in srs.values() if np.isfinite(v)])
    var_sr = float(np.var(fin, ddof=1)) if len(fin) > 1 else np.nan
    from .w3 import ledger_total
    n_total = ledger_total(trials_path)
    dsr = {n: (overfit.deflated_sharpe(x, max(n_total, 2), var_sr)[0] if np.isfinite(var_sr) else np.nan)
           for n, x in ls.items()}
    Mx = np.column_stack([ls[n] for n in names])[scr]
    Mx = Mx[np.isfinite(Mx).any(axis=1)]
    try:
        pbo, pdet = overfit.pbo_cscv(Mx, n_blocks=PBO_BLOCKS)
    except ValueError as e:
        pbo, pdet = np.nan, {"reason": str(e)}
    res.update(status="lib_w2_complete" if len(surv) <= W3_CAP else "too_many_survivors",
               reports=reps, elimination=status, tight=tight, survivors=surv, direction=direction,
               pbo={"pbo": pbo, "detail": pdet, "n_periods": int(len(Mx))},
               dsr={"n_trials": n_total, "var_sr_trials": var_sr, "per_feature": dsr},
               ls_sharpe={n: overfit.sharpe(x) for n, x in ls.items()})
    if len(surv) > W3_CAP:
        res["stopped_at"] = f"收紧冗余门槛后仍有 {len(surv)} 个存活（> {W3_CAP}）：停止，报告审查方裁定"
    return res


def lib_w2_markdown(res, catalog=None):
    def f(v, k=4):
        return "—" if v is None or not isinstance(v, (int, float)) or not np.isfinite(v) else f"{v:.{k}f}"
    L = [f"# 库内 W2（family={res['family']}，开工令 {res['start_order']}，{res['auth']}）", "",
         f"- 预登记：{res.get('prereg') or '—'}；清单 sha256 {res['list_sha256']}；公式 {len(res['features'])} 个（每个 1 次试验）",
         f"- 窗口：决策日 {res['window'][0]}..{res['window'][1]}（标签不越过 {SCREEN_END}）；主周期 h = {E.PRIMARY_HORIZON}",
         f"- 状态：{res['status']}" + (f"；{res.get('stopped_at')}" if res.get("stopped_at") else ""),
         "- 只报“淘汰 / 存活”和原始统计量；结论由审查方裁定。"]
    if "reports" not in res or "elimination" not in res:
        if res.get("error"):
            L += ["", "```", res["error"], "```"]
        return "\n".join(L) + "\n"
    st = res["elimination"]
    from collections import Counter
    cnt = Counter(st.values())
    L += [f"- 存活 {len(res['survivors'])}（keep {cnt.get('keep', 0)}，sign_flip {cnt.get('sign_flip', 0)}"
          + (f"，其中收紧门槛再淘汰 {len(res['tight'])}" if res.get("tight") else "") + "）；"
          f"淘汰 weak {cnt.get('weak', 0)}，redundant {cnt.get('redundant', 0)}",
          f"- PBO（CSCV {PBO_BLOCKS} 段）= {f(res['pbo']['pbo'], 3)}；DSR 的 N = 累计试验数 {res['dsr']['n_trials']}", "",
          "| # | 公式 | sign_prior | 方向 | IC(10) 均值 | 保守 t | IC 天数 | 多空年化 Sharpe | DSR | 结果 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(res["reports"], 1):
        n = r["name"]
        p = r["decay"][E.PRIMARY_HORIZON]
        s = st[n]
        if res.get("tight") and n in res["tight"]:
            s = "redundant_0.7"
        verdict = "存活" if n in res["survivors"] else "淘汰"
        L.append(f"| {i} | {n} | {r['sign_prior']:+d} | {res['direction'][n]:+d} | {f(p['ic_mean'])} | {f(p['t_nw'], 2)} | "
                 f"{p['n_days']} | {f(res['ls_sharpe'][n], 2)} | {f(res['dsr']['per_feature'][n], 3)} | {verdict}（{s}） |")
    return "\n".join(L) + "\n"
