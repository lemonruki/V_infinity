# -*- coding: utf-8 -*-
"""W1 截断一致性测试：防未来函数的硬门槛。

做法：把 base 截到第 t 天（只保留前 t+1 行），重新计算特征。截断后第 t 行的值
必须和用全量数据算出来的第 t 行完全相同（NaN 位置也要相同）。
任何用到 t 之后数据的特征（shift(-1)、居中窗口、全样本标准化、bfill 等）都会在这里失败。
"""
import numpy as np


def truncate_base(base, t):
    """返回只含前 t+1 个交易日的 base 浅拷贝。"""
    T = base["T"]
    out = {}
    for k, v in base.items():
        if k == "dates":
            out[k] = list(v)[: t + 1]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T \
                and k not in ("codes", "board") and not (v.ndim == 1 and T == base["N"]):
            out[k] = v[: t + 1]
        else:
            out[k] = v
    out["T"] = t + 1
    return out


def check_feature(feature, base, n_points=8, seed=0, rtol=1e-9, atol=1e-12):
    """返回 (是否通过, 明细)。在预热期之后均匀抽 n_points 个截断点。"""
    full = feature.compute(base)
    T = base["T"]
    lo = min(max(feature.lookback + 1, 1), T - 1)
    rng = np.random.default_rng(seed)
    pts = sorted(set(np.linspace(lo, T - 1, n_points).astype(int).tolist()
                     + rng.integers(lo, T, size=2).tolist()))
    bad = []
    for t in pts:
        part = feature.compute(truncate_base(base, t))[t]
        a = full[t]
        same_nan = np.array_equal(np.isnan(a), np.isnan(part))
        ok_vals = np.allclose(np.nan_to_num(a), np.nan_to_num(part),
                              rtol=rtol, atol=atol)
        if not (same_nan and ok_vals):
            diff = np.nanmax(np.abs(np.nan_to_num(a) - np.nan_to_num(part)))
            bad.append({"t": int(t), "max_abs_diff": float(diff),
                        "nan_mismatch": int((np.isnan(a) != np.isnan(part)).sum())})
    return (len(bad) == 0), {"points": pts, "failures": bad}


def check_all(registry, base, names=None, **kw):
    """对登记表里的特征逐个检查，返回 {name: (ok, detail)}。"""
    names = names or list(registry.keys())
    return {n: check_feature(registry[n], base, **kw) for n in names}
