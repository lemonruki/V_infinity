# -*- coding: utf-8 -*-
"""因子库算子：与逐窗口的朴素实现对照（含 NaN），并检查只往回看（改动未来的行不影响过去的值）。"""
import math

import numpy as np
import pytest

from vinf.alpha.library import ops as O


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 7))
    y = x * 0.5 + rng.normal(size=(60, 7))
    x[[3, 10, 11, 30], [0, 2, 2, 5]] = np.nan
    x[:, 6] = np.round(x[:, 6], 0)                    # 并列值
    return x, y


def _naive(x, d, f):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    mp = O.minp(d)
    for t in range(T):
        for j in range(N):
            w = x[max(0, t - d + 1): t + 1, j]
            if t - d + 1 < 0:
                w = np.concatenate([np.full(d - len(w), np.nan), w])
            if (~np.isnan(w)).sum() >= mp:
                out[t, j] = f(w)
    return out


def test_minp_and_win():
    assert O.win(6.94) == 6 and O.win(0.3) == 1
    assert O.minp(1) == 1 and O.minp(2) == 2 and O.minp(5) == 4 and O.minp(10) == 8


@pytest.mark.parametrize("d", [3, 5, 9])
def test_ts_rank(xy, d):
    x = xy[0]

    def f(w):
        cur = w[-1]
        if math.isnan(cur):
            return np.nan
        v = w[~np.isnan(w)]
        return ((v < cur).sum() + 0.5 * ((v == cur).sum() - 1) + 0.5) / len(v)
    np.testing.assert_allclose(O.ts_rank(x, d), _naive(x, d, f), equal_nan=True)


@pytest.mark.parametrize("d", [3, 6])
def test_argmax_argmin(xy, d):
    x = xy[0]

    def amax(w):
        best, pos = -np.inf, np.nan
        for k in range(d):                            # 从今天往回：并列取最近
            v = w[d - 1 - k]
            if not math.isnan(v) and v > best:
                best, pos = v, d - k
        return pos
    np.testing.assert_allclose(O.ts_argmax(x, d), _naive(x, d, amax), equal_nan=True)
    np.testing.assert_allclose(O.ts_argmin(x, d), O.ts_argmax(-x, d), equal_nan=True)
    np.testing.assert_allclose(O.highday(x, d), d - O.ts_argmax(x, d), equal_nan=True)


def test_decay_linear_and_wma(xy):
    x, d = xy[0], 5

    def dl(w):
        ws = np.arange(1, d + 1, dtype=float)
        ok = ~np.isnan(w)
        return (w[ok] * ws[ok]).sum() / ws[ok].sum()

    def wm(w):
        ws = 0.9 ** np.arange(d - 1, -1, -1, dtype=float)
        ok = ~np.isnan(w)
        return (w[ok] * ws[ok]).sum() / ws[ok].sum()
    np.testing.assert_allclose(O.decay_linear(x, d), _naive(x, d, dl), equal_nan=True)
    np.testing.assert_allclose(O.wma(x, d), _naive(x, d, wm), equal_nan=True)


def test_time_regression(xy):
    y, d = xy[1], 8

    def fit(w):
        xs = np.arange(1, d + 1, dtype=float)
        ok = ~np.isnan(w)
        b, a = np.polyfit(xs[ok], w[ok], 1)
        r = np.corrcoef(xs[ok], w[ok])[0, 1] ** 2
        return b, r, w[-1] - (a + b * d)
    for k, op in enumerate((O.ts_slope, O.ts_rsquare, O.ts_resi)):
        np.testing.assert_allclose(op(y, d), _naive(y, d, lambda w: fit(w)[k]), rtol=1e-8, atol=1e-10,
                                   equal_nan=True)
    assert O.regbeta is O.ts_slope and O.regresi is O.ts_resi


def test_rolling_basics(xy):
    x, y = xy
    np.testing.assert_allclose(O.ts_sum(x, 4), _naive(x, 4, np.nansum), equal_nan=True)
    np.testing.assert_allclose(O.ts_max(x, 4), _naive(x, 4, np.nanmax), equal_nan=True)
    np.testing.assert_allclose(O.ts_std(x, 5), _naive(x, 5, lambda w: np.nanstd(w, ddof=1)), equal_nan=True)
    c = O.correlation(x, y, 10)
    assert np.nanmax(np.abs(c)) <= 1 + 1e-12 and np.isfinite(c).any()
    np.testing.assert_allclose(O.delta(x, 2)[2:], (x[2:] - x[:-2]), equal_nan=True)
    assert np.isnan(O.delay(x, 3)[:3]).all()
    p = O.ts_product(np.abs(x) + 0.5, 3)
    np.testing.assert_allclose(p, _naive(np.abs(x) + 0.5, 3, np.nanprod), rtol=1e-10, equal_nan=True)


def test_sma_cn_recursion():
    a = np.array([[1.0], [2.0], [np.nan], [4.0]])
    y = O.sma_cn(a, 3, 1)
    exp = [1.0, (1 * 2 + 2 * 1.0) / 3]
    exp.append(exp[-1])                               # NaN 天沿用上一值
    exp.append((1 * 4 + 2 * exp[-1]) / 3)
    np.testing.assert_allclose(y[:, 0], exp)


def test_rank_scale_where():
    x = np.array([[3.0, 1.0, np.nan, 2.0]])
    np.testing.assert_allclose(O.rank(x), [[1.0, 1 / 3, np.nan, 2 / 3]], equal_nan=True)
    np.testing.assert_allclose(np.nansum(np.abs(O.scale(x))), 1.0)
    w = O.where(np.array([[1.0, 0.0, np.nan, 1.0]]), x, -x)
    np.testing.assert_allclose(w, [[3.0, -1.0, np.nan, 2.0]], equal_nan=True)


@pytest.mark.parametrize("op", [lambda x: O.ts_rank(x, 5), lambda x: O.ts_argmax(x, 5), lambda x: O.decay_linear(x, 5),
                                lambda x: O.ts_slope(x, 6), lambda x: O.sma_cn(x, 6, 2), lambda x: O.ema(x, 5),
                                lambda x: O.correlation(x, x ** 2, 6), lambda x: O.ts_quantile(x, 6, 0.8),
                                lambda x: O.wma(x, 4), lambda x: O.ts_product(np.abs(x) + 1, 4)])
def test_ops_only_look_back(xy, op):
    x = xy[0]
    full = op(x)
    x2 = x.copy()
    x2[40:] = 99.0                                    # 改动未来的行
    np.testing.assert_allclose(op(x2)[:40], full[:40], equal_nan=True)
