# -*- coding: utf-8 -*-
"""REVIEW_058 年化窗口规则回归测试：年化从首个可建仓日算起。
构造序列：z 个前置零收益日 + 243 日已知日收益 → 年化必须精确等于只按后段的值。"""
import numpy as np
import pytest

from vinf.bt.report import first_buildable_idx, window_returns


def _cagr(rr):
    return float(np.prod(1 + rr) ** (243 / len(rr)) - 1)


def test_first_buildable_idx():
    r = np.array([0.0, 0.0, 0.0, 0.001, -0.002, 0.0, 0.003])
    assert first_buildable_idx(r) == 3            # 首个非零日
    assert first_buildable_idx(np.zeros(10)) is None
    assert first_buildable_idx(np.array([0.01])) == 0


def test_annualization_excludes_warmup_zeros():
    z = 64                                          # 预热零收益日
    daily = np.full(243, 0.001)                     # 后段每日 +0.1%
    r = np.concatenate([np.zeros(z), daily])
    rr, n_warm = window_returns(r)
    assert n_warm == z and len(rr) == 243
    assert _cagr(rr) == pytest.approx(1.001 ** 243 - 1, rel=1e-12)
    # 旧口径（含预热）必然偏低，且符合解析关系 new=(1+old)^(n_old/n_new)-1
    old = _cagr(np.concatenate([r[:z + 243]]))
    new = _cagr(rr)
    assert old < new
    assert new == pytest.approx((1 + old) ** ((z + 243) / 243) - 1, rel=1e-9)


def test_window_with_mask_keeps_is_semantics():
    z, n_pre, n_is = 64, 100, 243
    r = np.concatenate([np.zeros(z), np.full(n_pre, 0.002), np.full(n_is, 0.001)])
    mask = np.zeros(len(r), bool)
    mask[z:] = True                                  # is_m：建仓后全在 IS 内
    rr, n_warm = window_returns(r, mask)
    assert n_warm == z
    assert len(rr) == n_pre + n_is
    assert _cagr(rr) == pytest.approx(
        (1.002 ** n_pre * 1.001 ** n_is) ** (243 / (n_pre + n_is)) - 1, rel=1e-12)
    # mask 覆盖预热段（含 2019）时也不重复计预热
    mask2 = np.ones(len(r), bool)
    rr2, n_warm2 = window_returns(r, mask2)
    assert n_warm2 == z and len(rr2) == n_pre + n_is and _cagr(rr2) == _cagr(rr)


def test_nan_dropped_never_build():
    r = np.array([np.nan, 0.0, 0.0, 0.01, np.nan, 0.02])
    rr, n_warm = window_returns(r)
    assert n_warm == 3 and list(np.round(rr, 6)) == [0.01, 0.02]   # NaN 剔除，两值保留
    rr0, n0 = window_returns(np.zeros(5))
    assert n0 == 5 and len(rr0) == 0                 # 从未建仓 → 空序列
