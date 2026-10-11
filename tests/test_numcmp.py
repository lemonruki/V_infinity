# -*- coding: utf-8 -*-
"""REVIEW_034 判等标准测试：|Δ| ≤ 1e-9 × max(1,|基准|) + 最大差值报告。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

from vinf.numcmp import close_enough, diff_stats


def test_close_enough_scalar():
    assert close_enough(1.0, 1.0)
    assert close_enough(1.0, 1.0 + 5e-10)                 # |Δ|=5e-10 ≤ 1e-9×1
    assert not close_enough(1.0, 1.0 + 2e-9)
    assert close_enough(1e6, 1e6 + 5e-4)                  # 容差随 |基准| 放大: 1e-9×1e6=1e-3
    assert not close_enough(1e6, 1e6 + 2e-3)
    assert close_enough(np.nan, np.nan)                   # 双空=相等
    assert not close_enough(np.nan, 1.0)
    assert not close_enough(1.0, np.nan)


def test_diff_stats_reports_max():
    a = np.array([1.0, 2.0, 1e6, np.nan, 3.0])
    b = np.array([1.0, 2.0 + 1e-12, 1e6 + 5e-4, np.nan, 3.1])
    st = diff_stats(a, b)
    assert st["n"] == 5
    assert st["nan_agree"] == 1
    assert st["within_tol"] == 3                          # 1.0, 2.0(1e-12), 1e6(5e-4≤1e-3)
    assert st["over_tol"] == 1                            # 3.0 vs 3.1
    assert st["max_abs_diff"] == pytest.approx(0.1)
    assert st["max_rel_diff"] == pytest.approx(0.1 / 3.1)  # 分母=max(1,|基准|)
    assert st["pass"] is False
    # 全过情形
    st2 = diff_stats(np.array([1.0, np.nan]), np.array([1.0, np.nan]))
    assert st2["pass"] is True and st2["within_tol"] == 1
    # 单侧空
    st3 = diff_stats(np.array([1.0]), np.array([np.nan]))
    assert st3["nan_one_side"] == 1 and st3["pass"] is False
