# -*- coding: utf-8 -*-
"""数值判等统一标准（REVIEW_034 补充 1）：

    判等：|Δ| = |a − b| ≤ 1e-9 × max(1, |b|)     （b 为基准值）
    同时必须报告最大差值（绝对与相对）。

NaN 语义：双方均空=相等；单边空=不等。本标准用于因子/指标数值比对；
tgt_doc 三元组（已按 5/6 位四舍五入）仍用精确相等。
"""
import numpy as np


def close_enough(a, b, tol=1e-9) -> bool:
    """REVIEW_034 判等：|a−b| ≤ tol×max(1,|b|)。"""
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    if np.isnan(a) or np.isnan(b):
        return False
    return abs(a - b) <= tol * max(1.0, abs(b))


def diff_stats(a, b, tol=1e-9) -> dict:
    """批量比对（a=计算值, b=基准值）。返回计数与最大差值（必须报告，REVIEW_034）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape 不一致: {a.shape} vs {b.shape}")
    both = ~(np.isnan(a) | np.isnan(b))
    nan_agree = int((np.isnan(a) & np.isnan(b)).sum())
    nan_one = int((np.isnan(a) ^ np.isnan(b)).sum())
    d = np.abs(a[both] - b[both])
    scale = np.maximum(1.0, np.abs(b[both]))
    rel = d / scale
    within = int((rel <= tol).sum())
    over = int(both.sum()) - within
    i_max = int(np.argmax(rel)) if rel.size else 0
    return {"n": int(a.size), "n_both": int(both.sum()), "nan_agree": nan_agree,
            "nan_one_side": nan_one,
            "exact": int((a[both] == b[both]).sum()) if both.sum() else 0,
            "within_tol": within, "over_tol": over,
            "max_abs_diff": float(d[i_max]) if d.size else 0.0,
            "max_rel_diff": float(rel[i_max]) if rel.size else 0.0,
            "pass": (over == 0) and nan_one == 0}
