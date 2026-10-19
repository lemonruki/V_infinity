# -*- coding: utf-8 -*-
"""网格算子（日期×股票 2D 面板）——全部向量化。

【停牌口径（第二段审查裁定 2，与第一段一致）】
时序算子按**每只股票自身的有效交易日序列**计算：停牌日不占窗口、不前向填充、
不跨停牌借数据；停牌当日输出 NaN。实现：AlphaPanel.activate() 装入"压实上下文"，
时序算子先把每股有效行压实到顶部（pack）→ 在压实网格上滚动 → 回散（unpack）。
压实网格内窗口含 NaN（该股当日有行情但字段缺失/衍生无效值）→ 输出 NaN。
截面算子（rank/scale/indneutralize）不受影响，仍按日历行、跳过 NaN。
未激活上下文时退化为日历口径（仅供不建面板的独立小测试）。
所有算子只用 ≤t 的数据（严禁未来函数）。
"""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _d(x):
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x, float))


def _n(df):
    return df.to_numpy()


# ---------------- 个股有效交易日压实上下文 ----------------
_CTX = None  # dict(rows, cols, pos, maxL, shape)


def set_context(traded):
    """traded: (T,N) bool，True=该股当日有行情。"""
    global _CTX
    traded = np.asarray(traded, bool)
    T, N = traded.shape
    vb = np.cumsum(traded, axis=0)
    rows, cols = np.nonzero(traded)
    pos = vb[rows, cols] - 1
    _CTX = dict(rows=rows, cols=cols, pos=pos,
                maxL=int(vb.max()) if vb.size else 0, shape=(T, N))


def clear_context():
    global _CTX
    _CTX = None


def _pack(x):
    """日历网格 → 压实网格 (maxL,N)：每股有效行上移至顶部，其余 NaN。"""
    x = np.asarray(x, float)
    if _CTX is None or _CTX["shape"] != x.shape:
        return x, False
    N = x.shape[1]
    comp = np.full(_CTX["maxL"] * N, np.nan)
    comp[_CTX["pos"] * N + _CTX["cols"]] = x[_CTX["rows"], _CTX["cols"]]
    return comp.reshape(_CTX["maxL"], N), True


def _unpack(y, shape):
    if _CTX is None:
        return y
    out = np.full(shape, np.nan)
    out[_CTX["rows"], _CTX["cols"]] = y[_CTX["pos"], _CTX["cols"]]
    return out


def _ts(f, x, *a, **kw):
    """pack → f(压实网格) → unpack 的通用封装。"""
    x0 = np.asarray(x, float)
    xp, pk = _pack(x0)
    y = f(xp, *a, **kw)
    return _unpack(y, x0.shape) if pk else y


# ---------------- 滑动窗口引擎（作用于压实网格） ----------------
def _chunks(x, d, budget=2.0e8):
    x = np.asarray(x, float)
    T, N = x.shape
    if T < d:
        return
    per = max(1, int(budget / max(T * d * 8, 1)))
    for j0 in range(0, N, per):
        j1 = min(j0 + per, N)
        yield sliding_window_view(x[:, j0:j1], d, axis=0), j0, j1


# ---------------- 元素级 ----------------
def sign(x):
    return np.sign(x)


def log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def absx(x):
    return np.abs(x)


def signedpower(x, e):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.sign(x) * np.abs(x) ** e


def safe_div(a, b, clip=1e15):
    """a/b；b=0 → NaN/inf 裁剪。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = a / b
    return np.where(np.isposinf(out), clip, np.where(np.isneginf(out), -clip, out))


def safe_pow(a, b, clip=1e15):
    """a**b；溢出/0^负 → 裁剪。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = a ** b
    return np.where(np.isposinf(out), clip, np.where(np.isneginf(out), -clip, out))


def wma_gtja(x, n):
    """国泰君安附录 2 的 WMA：权重 0.9^i（i=距今天数，当日 i=0），归一化。"""
    w = 0.9 ** np.arange(n, dtype=float)
    return _roll_dot(x, w) / w.sum()


# ---------------- 时序（个股有效序列口径） ----------------
def delay(x, d):
    return _ts(lambda z: _n(_d(z).shift(d)), x)


def delta(x, d):
    return _ts(lambda z: _n(_d(z).diff(d)), x)


def ts_min(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).min()), x)


def ts_max(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).max()), x)


def ts_sum(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).sum()), x)


def ts_mean(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).mean()), x)


def ts_std(x, d, ddof=1):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).std(ddof=ddof)), x)


def ts_median(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).median()), x)


def ts_skew(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).skew()), x)


def ts_kurt(x, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).kurt()), x)


def ts_quantile(x, d, q):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).quantile(q)), x)


def ts_count(cond, d):
    return _ts(lambda z: _n(_d(z).rolling(d, min_periods=d).sum()), cond)


def ts_rank(x, d):
    """当前值在过去 d 个有效值中的分位（<=当前的比例，含自身）。窗口含 NaN → NaN。"""
    def f(z):
        T, N = z.shape
        out = np.full((T, N), np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2) & ~np.isnan(W[:, :, -1])
            cnt = (W <= W[:, :, -1:]).sum(axis=2)
            res = cnt / d
            res[~valid] = np.nan
            out[d - 1:, j0:j1] = res
        return out
    return _ts(f, x)


def ts_argmax(x, d):
    """窗口内最大值距今天数（0=当日，按个股有效序列），并列取最近。"""
    def f(z):
        T, N = z.shape
        out = np.full((T, N), np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2)
            idx = np.argmax(W[:, :, ::-1], axis=2).astype(float)
            idx[~valid] = np.nan
            out[d - 1:, j0:j1] = idx
        return out
    return _ts(f, x)


def ts_argmin(x, d):
    def f(z):
        T, N = z.shape
        out = np.full((T, N), np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2)
            idx = np.argmin(W[:, :, ::-1], axis=2).astype(float)
            idx[~valid] = np.nan
            out[d - 1:, j0:j1] = idx
        return out
    return _ts(f, x)


def ts_product(x, d):
    def f(z):
        T, N = z.shape
        out = np.full((T, N), np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2)
            res = np.prod(W, axis=2)
            res[~valid] = np.nan
            out[d - 1:, j0:j1] = res
        return out
    return _ts(f, x)


def _roll_dot(x, kernel):
    """滑动窗口点积，kernel[0] 对应窗口内最早元素。窗口含 NaN → NaN。"""
    k = np.asarray(kernel, float)
    d = len(k)

    def f(z):
        T, N = z.shape
        out = np.full((T, N), np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2)
            res = W @ k
            res[~valid] = np.nan
            out[d - 1:, j0:j1] = res
        return out
    return _ts(f, x)


def decay_linear(x, d):
    """DECAYLINEAR：线性衰减权重 d,d-1,...,1（最新最重）归一化。"""
    w = np.arange(1.0, d + 1.0)
    return _roll_dot(x, w) / w.sum()


def correlation(x, y, d):
    """滚动 Pearson 相关（按个股有效序列；零方差 → NaN）。"""
    x0 = np.asarray(x, float)
    y0 = np.asarray(y, float)
    xp, pk = _pack(x0)
    yp, _ = _pack(y0)
    x = _d(xp); y = _d(yp)
    mx = x.rolling(d, min_periods=d).mean()
    my = y.rolling(d, min_periods=d).mean()
    mxy = (x * y).rolling(d, min_periods=d).mean()
    mxx = (x * x).rolling(d, min_periods=d).mean()
    myy = (y * y).rolling(d, min_periods=d).mean()
    cov = mxy - mx * my
    vx = np.maximum(mxx - mx * mx, 0)
    vy = np.maximum(myy - my * my, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov / np.sqrt(vx * vy)
    r = r.where((vx > 1e-18) & (vy > 1e-18))
    out = _n(r)
    return _unpack(out, x0.shape) if pk else out


def covariance(x, y, d):
    x0 = np.asarray(x, float)
    y0 = np.asarray(y, float)
    xp, pk = _pack(x0)
    yp, _ = _pack(y0)
    x = _d(xp); y = _d(yp)
    mx = x.rolling(d, min_periods=d).mean()
    my = y.rolling(d, min_periods=d).mean()
    mxy = (x * y).rolling(d, min_periods=d).mean()
    out = _n(mxy - mx * my)
    return _unpack(out, x0.shape) if pk else out


def ema(x, alpha):
    """逐列 EMA 递推（y0=首个有效值；按个股有效序列；NaN 跳过延续）。"""
    return _ts(lambda z: _n(_d(z).ewm(alpha=alpha, adjust=False, ignore_na=True).mean()), x)


def sma_nm(x, n, m=1.0):
    """报告附录 2：SMA(A,n,m)：Y=(A·m+Y_prev·(n−m))/n，即 alpha=m/n 的递推。"""
    return ema(x, m / float(n))


# ---------------- 截面（日历行） ----------------
def rank(x):
    """截面百分位排名（每行，跳过 NaN）。"""
    return _n(_d(x).rank(axis=1, pct=True))


def scale(x, a=1.0):
    """截面 scale：x/Σ|x|×a。"""
    x = np.asarray(x, float)
    s = np.nansum(np.abs(x), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / s * a


def indneutralize(x, ind):
    """行业中性化：x − 行业均值（按行；行业缺失(-1) → NaN）。"""
    x = np.asarray(x, float)
    ind = np.asarray(ind)
    out = x.copy()
    ids = np.unique(ind[(ind >= 0) & ~np.isnan(ind)])
    for g in ids:
        cols = (ind == g).any(axis=0)
        sub = x[:, cols]
        # 某行整组全 NaN → nanmean 用 warnings.warn 报 "Mean of empty slice"
        # （不是浮点错误，np.errstate 管不到），结果本就是 NaN，按预期静音
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
            m = np.nanmean(sub, axis=1, keepdims=True)
        m = np.where(np.isfinite(m), m, np.nan)
        out[:, cols] = sub - m
    out[(ind < 0) | np.isnan(ind)] = np.nan
    out[np.isnan(x)] = np.nan
    return out


# ---------------- 回归（Alpha158 的 BETA/RSQR/RESI；个股有效序列） ----------------
def ols_rolling(y, d):
    """过去 d 个有效点对 0..d-1 的 OLS：返回 (slope, r2, residual_last)。"""
    y0 = np.asarray(y, float)
    i = np.arange(d, dtype=float)

    def f(z):
        sy = _n(_d(z).rolling(d, min_periods=d).sum())
        siy = np.full(z.shape, np.nan)
        for W, j0, j1 in _chunks(z, d):
            valid = ~np.isnan(W).any(axis=2)
            res = W @ i
            res[~valid] = np.nan
            siy[d - 1:, j0:j1] = res
        sii = (i * i).sum(); si = i.sum()
        denom = d * sii - si * si
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (d * siy - si * sy) / denom
        mean = sy / d
        intercept = mean - slope * (si / d)
        fit_last = intercept + slope * (d - 1)
        resid = z - fit_last
        syy = _n((_d(z) * _d(z)).rolling(d, min_periods=d).sum())
        ss_tot = syy - d * mean * mean
        ss_res = ss_tot - slope * slope * denom / d
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = 1.0 - ss_res / ss_tot
        r2 = np.where(ss_tot > 1e-18, r2, np.nan)
        return slope, r2, resid

    yp, pk = _pack(y0)
    sl, r2, res = f(yp)
    if pk:
        return _unpack(sl, y0.shape), _unpack(r2, y0.shape), _unpack(res, y0.shape)
    return sl, r2, res
