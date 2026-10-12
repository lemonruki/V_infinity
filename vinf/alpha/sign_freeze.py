# -*- coding: utf-8 -*-
"""sign_prior = 0 的特征的冻结方向（审查方裁定 D-C7-2）。

方向只用 W2 淘汰窗口 2020-01-01..2021-12-31 的平均 IC 算**一次**（标签的出场日也不晚于 2021-12-31），
写进登记表 vinf/alpha/frozen_signs.json 后冻结；之后的监控只读这个方向，不按滚动历史重算。
这是给衰减监控用的参照方向，不是检验结论；registry 里的 sign_prior 仍保持 0，不回写。
"""
import json
import os

import numpy as np

from .evaluate import default_universe, forward_returns, rank_ic_series, PRIMARY_HORIZON

ELIM_FROM, ELIM_TO = "20200101", "20211231"
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_signs.json")


def load_frozen_signs(path=None):
    """{特征名: 记录}；记录含 sign（+1 / −1）、ic_mean、n_days、window、family、h、frozen_at。"""
    path = path or DEFAULT_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    for k, v in raw.items():
        if v.get("sign") not in (1, -1):
            raise ValueError(f"frozen_signs.json 里 {k} 的 sign 不是 ±1：{v.get('sign')!r}")
    return raw


def frozen_sign(name, path=None):
    rec = load_frozen_signs(path).get(name)
    return int(rec["sign"]) if rec else None


def elim_window_ic(base, feat, *, h=PRIMARY_HORIZON, universe=None):
    """只用淘汰窗口内的行（含标签）算逐日 IC，返回 (ic, 起止日期)。"""
    from .weekly_report import _slice_base
    d = [str(x) for x in base["dates"]]
    rows = [i for i, x in enumerate(d) if ELIM_FROM <= x <= ELIM_TO]
    if not rows:
        raise ValueError(f"base 里没有 {ELIM_FROM}..{ELIM_TO} 的交易日")
    a, b = rows[0], rows[-1]
    sub = _slice_base(base, a, b)                       # 窗口外的行一概不读（含标签）
    U = default_universe(sub) if universe is None else np.asarray(universe)[a: b + 1]
    ic = rank_ic_series(np.asarray(feat, float)[a: b + 1], forward_returns(sub, h), U)
    return ic, (d[a], d[b])


def freeze_sign(name, base, feat, *, family, h=PRIMARY_HORIZON, universe=None, path=None,
                _trials_path=None, register=True, trial_note=None):
    """计算并冻结一个 sign_prior=0 特征的方向。已冻结的不会重算（直接返回原记录）。
    register=False：不另记试验——只在这次计算已经包含在别的登记试验里时使用（例如 W2 每个特征的试验，
    SO-20261012-01），trial_note 写明归属的试验，记在冻结记录里。"""
    if not family:
        raise ValueError("freeze_sign 需要显式传 family（S10、试验登记）")
    from . import registry
    if name in registry.REGISTRY and registry.get(name).sign_prior != 0:
        raise ValueError(f"{name} 的 sign_prior 已事先写定为 {registry.get(name).sign_prior}，不需要冻结方向")
    path = path or DEFAULT_PATH
    cur = load_frozen_signs(path)
    if name in cur:
        return cur[name]
    ic, (d0, d1) = elim_window_ic(base, feat, h=h, universe=universe)
    ok = np.isfinite(ic)
    if ok.sum() < 60:
        raise ValueError(f"{name} 在淘汰窗口里只有 {int(ok.sum())} 个有效 IC 日，不足 60，不冻结")
    m = float(np.mean(ic[ok]))
    if m == 0:
        raise ValueError(f"{name} 在淘汰窗口里的平均 IC 恰好为 0，无法定方向")
    from vinf.timeutil import now_cn
    from . import trials
    if register:
        trials.register("sign_freeze", family, name, {"h": h}, d0, d1,
                        {"ic_mean": m, "n_days": int(ok.sum())}, _fallback_path=_trials_path)
    elif not trial_note:
        raise ValueError("register=False 时必须用 trial_note 写明这次计算归属哪条已登记的试验")
    rec = {"sign": 1 if m > 0 else -1, "ic_mean": round(m, 6), "n_days": int(ok.sum()),
           "window": [d0, d1], "family": family, "h": h,
           "frozen_at": now_cn().strftime("%F %T")}
    if not register:
        rec["trial"] = trial_note
    cur[name] = rec
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(cur.items())), f, ensure_ascii=False, indent=2)
        f.write("\n")
    return rec
