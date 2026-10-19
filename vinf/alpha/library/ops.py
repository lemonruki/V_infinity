# -*- coding: utf-8 -*-
"""因子库的算子（Alpha101 / Alpha191 / Alpha158 共用）。

约定：
- 输入输出都是 (T, N) float64 数组，第 t 行只用第 t 行及以前的数据（全部是右对齐的回看窗口，
  没有 shift(-k)、居中窗口、全样本标准化、bfill；截断一致性测试逐个特征检查）；
- 窗口长度 d 不是整数时向下取整（Alpha101 原文的约定），至少 1；
- 回看窗口的有效样本数 ≥ minp(d) = max(2, ceil(0.8 d))（与 features_basic 一致；d = 1 时为 1），否则 NaN；
- 横截面 rank 在当天有值的全部股票里算（0..1 的百分位，并列取平均）；股票池过滤在 evaluate 里做；
- 结果里的 ±inf 由 Feature.compute 统一改成 NaN。

内存：按 5000 只股票 × 1500 天估算，所有算子都按“窗口内逐个滞后”向量化（O(d) 次整表运算），
不展开 (T, N, d) 的滑动窗口。
"""
import math

import numpy as np
import pandas as pd

__all__ = [
    "minp", "win", "delay", "delta", "ts_sum", "ts_mean", "ts_std", "ts_var", "ts_min", "ts_max",
    "ts_argmax", "ts_argmin", "ts_rank", "ts_product", "ts_skew", "ts_kurt", "ts_quantile", "ts_count",
    "correlation", "covariance", "decay_linear", "wma", "sma_cn", "ema", "rank", "scale", "signed_power",
    "sign", "log", "abs_", "ts_slope", "ts_rsquare", "ts_resi", "regbeta", "regresi",
    "where", "safe_div", "highday", "lowday",
]


def win(d):
    """窗口长度：向下取整，至少 1。"""
    return max(1, int(math.floor(float(d))))


def minp(d):
    d = win(d)
    return 1 if d == 1 else max(2, int(math.ceil(0.8 * d)))


def _a(x):
    return np.asarray(x, dtype=float)


def _df(x):
    return pd.DataFrame(_a(x))


def _shift(x, k):
    x = _a(x)
    if k == 0:
        return x
    out = np.full_like(x, np.nan)
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def delay(x, d=1):
    return _shift(x, win(d))


def delta(x, d=1):
    return _a(x) - delay(x, d)


def _roll(x, d, how):
    d = win(d)
    return getattr(_df(x).rolling(d, min_periods=minp(d)), how)().to_numpy(dtype=float, copy=True)


def ts_sum(x, d):
    return _roll(x, d, "sum")


def ts_mean(x, d):
    return _roll(x, d, "mean")


def ts_std(x, d):
    return _roll(x, d, "std")


def ts_var(x, d):
    return _roll(x, d, "var")


def ts_min(x, d):
    return _roll(x, d, "min")


def ts_max(x, d):
    return _roll(x, d, "max")


def ts_skew(x, d):
    return _roll(x, d, "skew")


def ts_kurt(x, d):
    return _roll(x, d, "kurt")


def ts_count(cond, d):
    """窗口内条件成立的天数（cond 为 NaN 的天不计入有效样本）。"""
    c = _a(cond)
    return _roll(np.where(np.isnan(c), np.nan, (c > 0).astype(float)), d, "sum")


def ts_quantile(x, d, q):
    d = win(d)
    return _df(x).rolling(d, min_periods=minp(d)).quantile(q).to_numpy(dtype=float, copy=True)


def _lags(x, d):
    x = _a(x)
    return [x] + [_shift(x, k) for k in range(1, win(d))]


def _valid_count(lags):
    return sum((~np.isnan(v)).astype(int) for v in lags)


def ts_argmax(x, d):
    """窗口内最大值的位置，1..d，从最早一天数起（d = 今天；Alpha101 / Qlib IdxMax 的口径）。并列取最近的一天。"""
    d = win(d)
    lags = _lags(x, d)
    best = np.full_like(lags[0], -np.inf)
    pos = np.full_like(lags[0], np.nan)
    for k, v in enumerate(lags):                       # k = 0 是今天，位置 d - k
        upd = ~np.isnan(v) & (v > best)
        best = np.where(upd, v, best)
        pos = np.where(upd, d - k, pos)
    pos[_valid_count(lags) < minp(d)] = np.nan
    return pos


def ts_argmin(x, d):
    return ts_argmax(-_a(x), d)


def highday(x, d):
    """Alpha191 HIGHDAY：最大值距今的天数（今天 = 0）。"""
    return win(d) - ts_argmax(x, d)


def lowday(x, d):
    return win(d) - ts_argmin(x, d)


def ts_rank(x, d):
    """今天的值在过去 d 天（含今天）里的百分位：(小于今天的天数 + 0.5 × 并列天数 + 0.5) / 有效天数。"""
    d = win(d)
    lags = _lags(x, d)
    cur = lags[0]
    less = np.zeros_like(cur)
    eq = np.zeros_like(cur)
    for v in lags[1:]:
        ok = ~np.isnan(v)
        less += ok & (v < cur)
        eq += ok & (v == cur)
    n = _valid_count(lags).astype(float)
    out = (less + 0.5 * eq + 0.5) / n
    out[(n < minp(d)) | np.isnan(cur)] = np.nan
    return out


def ts_product(x, d):
    """窗口内连乘（log 求和；有负数时按符号另算）。"""
    x = _a(x)
    s = np.sign(x)
    mag = ts_sum(np.log(np.abs(np.where(x == 0, np.nan, x))), d)
    neg = ts_sum(np.where(np.isnan(x), np.nan, (s < 0).astype(float)), d)
    zero = ts_sum(np.where(np.isnan(x), np.nan, (x == 0).astype(float)), d)
    out = np.exp(mag) * np.where(np.mod(neg, 2) == 1, -1.0, 1.0)
    return np.where(zero > 0, 0.0, out)


def correlation(x, y, d):
    d = win(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = _df(x).rolling(d, min_periods=max(2, minp(d))).corr(_df(y)).to_numpy(dtype=float, copy=True)
    out[~np.isfinite(out)] = np.nan
    return out


def covariance(x, y, d):
    d = win(d)
    return _df(x).rolling(d, min_periods=max(2, minp(d))).cov(_df(y)).to_numpy(dtype=float, copy=True)


def decay_linear(x, d):
    """线性衰减加权平均：今天权重 d，最早一天权重 1，按有效值的权重和归一。"""
    d = win(d)
    lags = _lags(x, d)
    num = np.zeros_like(lags[0])
    den = np.zeros_like(lags[0])
    for k, v in enumerate(lags):
        w = float(d - k)
        ok = ~np.isnan(v)
        num += np.where(ok, v * w, 0.0)
        den += ok * w
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    out[_valid_count(lags) < minp(d)] = np.nan
    return out


def wma(x, d):
    """Alpha191 WMA：权重 0.9^i（i = 0 为今天），按有效值的权重和归一。"""
    d = win(d)
    lags = _lags(x, d)
    num = np.zeros_like(lags[0])
    den = np.zeros_like(lags[0])
    for k, v in enumerate(lags):
        w = 0.9 ** k
        ok = ~np.isnan(v)
        num += np.where(ok, v * w, 0.0)
        den += ok * w
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    out[_valid_count(lags) < minp(d)] = np.nan
    return out


def sma_cn(x, n, m):
    """Alpha191 SMA(A, n, m)：Y_t = (m A_t + (n − m) Y_{t−1}) / n，递推（只用过去），NaN 天沿用上一值。
    递推的起点是数据的第一行：截断不改变前缀，所以截断一致；但取值依赖起点，预热段越长越稳定。"""
    return _df(x).ewm(alpha=float(m) / float(n), adjust=False, ignore_na=True).mean().to_numpy(dtype=float, copy=True)


def ema(x, d):
    """Qlib EMA：alpha = 2 / (d + 1)。"""
    return _df(x).ewm(alpha=2.0 / (win(d) + 1.0), adjust=False, ignore_na=True).mean().to_numpy(dtype=float, copy=True)


def rank(x):
    return _df(x).rank(axis=1, pct=True).to_numpy(dtype=float, copy=True)


def scale(x, a=1.0):
    x = _a(x)
    s = np.nansum(np.abs(x), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return a * x / np.where(s > 0, s, np.nan)


def signed_power(x, e):
    x = _a(x)
    return np.sign(x) * np.abs(x) ** e


def sign(x):
    return np.sign(_a(x))


def log(x):
    x = _a(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.where(x > 0, x, np.nan))


def abs_(x):
    return np.abs(_a(x))


def where(cond, a, b):
    c = _a(cond)
    out = np.where(c > 0, _a(a) * np.ones_like(c), _a(b) * np.ones_like(c))
    return np.where(np.isnan(c), np.nan, out)


def safe_div(a, b):
    a, b = _a(a), _a(b)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan)


# ---------- 对时间的回归（Qlib Slope / Rsquare / Resi；Alpha191 REGBETA / REGRESI 对 SEQUENCE(n)） ----------

def _time_reg(y, d):
    """y 对 1..d 的滚动 OLS（只用有效值）。返回 (slope, intercept_at_today_fit, r2, resid_today)。"""
    d = win(d)
    lags = _lags(y, d)                       # lags[k] 对应位置 x = d - k
    n = np.zeros_like(lags[0])
    sx = np.zeros_like(n)
    sy = np.zeros_like(n)
    sxx = np.zeros_like(n)
    sxy = np.zeros_like(n)
    syy = np.zeros_like(n)
    for k, v in enumerate(lags):
        x = float(d - k)
        ok = ~np.isnan(v)
        vv = np.where(ok, v, 0.0)
        n += ok
        sx += ok * x
        sxx += ok * x * x
        sy += vv
        sxy += vv * x
        syy += vv * vv
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        cxy = sxy - sx * sy / n
        slope = cxy / vx
        icpt = (sy - slope * sx) / n
        r2 = np.where(vy > 0, cxy * cxy / (vx * vy), np.nan)
        resid = lags[0] - (icpt + slope * d)
    bad = n < max(2, minp(d))
    for a in (slope, r2, resid):
        a[bad] = np.nan
    return slope, r2, resid


def ts_slope(y, d):
    return _time_reg(y, d)[0]


def ts_rsquare(y, d):
    return _time_reg(y, d)[1]


def ts_resi(y, d):
    return _time_reg(y, d)[2]


regbeta = ts_slope          # Alpha191 REGBETA(A, SEQUENCE(n))
regresi = ts_resi           # Alpha191 REGRESI(A, SEQUENCE(n))（今天的残差）


def _quiet(fn):
    """算子内部的 0/0、log(0) 等按 NaN 处理（结果里的非有限值由 Feature.compute 统一改成 NaN），不发 RuntimeWarning。"""
    import functools
    import warnings

    @functools.wraps(fn)
    def run(*a, **k):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(*a, **k)
    return run


for _n in __all__:
    if _n not in ("minp", "win"):
        globals()[_n] = _quiet(globals()[_n])
regbeta, regresi = ts_slope, ts_resi
