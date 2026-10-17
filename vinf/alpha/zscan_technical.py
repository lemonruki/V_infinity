# -*- coding: utf-8 -*-
"""zscan_technical.py — 经典技术指标族（35 条，预登记 ZSCAN_TECH_PREREG，2026-10-14 冻结）。
全部截面化（当日值，截面排名用）；只用后视数据；EMA 用 SMA 种子。"""
import numpy as np
import pandas as pd

from .registry import Feature, check_inputs

TECH_REGISTRY = {}


def register(name, sources, sign_prior, note):
    def deco(fn):
        check_inputs(name, sources)
        TECH_REGISTRY[name] = Feature(name=name, category="zscan_tech", rationale=note,
                                      sources=tuple(sources), lookback=30, fn=fn,
                                      sign_prior=sign_prior)
        return fn
    return deco


def _g(b, k):
    return np.asarray(b[k], float)


def _sma(x, n):
    return pd.DataFrame(x).rolling(n, min_periods=n).mean().to_numpy()


def _ema(x, n):
    """EMA with SMA seed: 前 n 日用 SMA，之后标准 EMA。"""
    sma = _sma(x, n)
    out = sma.copy()
    alpha = 2.0 / (n + 1)
    for t in range(n, x.shape[0]):
        prev = out[t-1]
        cur = x[t]
        m_prev, m_cur = np.isfinite(prev), np.isfinite(cur)
        new = np.where(m_prev & m_cur, alpha * cur + (1-alpha) * prev,
                       np.where(m_cur, cur, prev))
        out[t] = new
    return out


def _std(x, n):
    return pd.DataFrame(x).rolling(n, min_periods=max(n-2, 1)).std().to_numpy()


def _roll_max(x, n):
    return pd.DataFrame(x).rolling(n, min_periods=max(n-2,1)).max().to_numpy()


def _roll_min(x, n):
    return pd.DataFrame(x).rolling(n, min_periods=max(n-2,1)).min().to_numpy()


# ---------- 动量 ----------
@register("tech_macd", ("chfq",), 1, "MACD DIF-DEA / close")
def _(b):
    c = _g(b, "chfq")
    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    dif = ema12 - ema26
    dea = _ema(dif, 9)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (dif - dea) / c


@register("tech_macd_hist", ("chfq",), 1, "MACD histogram × 2 / close")
def _(b):
    c = _g(b, "chfq")
    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    dif = ema12 - ema26
    dea = _ema(dif, 9)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * (dif - dea) / c


@register("tech_rsi14", ("chfq",), 0, "RSI 14 日，(RSI-50)/50 居中")
def _(b):
    c = _g(b, "chfq")
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    gain = np.where(ret > 0, ret, 0)
    loss = np.where(ret < 0, -ret, 0)
    ag = _sma(gain, 14)
    al = _sma(loss, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi = 100 - 100 / (1 + ag / np.where(al > 0, al, 1e-12))
    return (rsi - 50) / 50


@register("tech_rsi6", ("chfq",), 0, "RSI 6 日短周期")
def _(b):
    c = _g(b, "chfq")
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    gain = np.where(ret > 0, ret, 0)
    loss = np.where(ret < 0, -ret, 0)
    ag = _sma(gain, 6)
    al = _sma(loss, 6)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi = 100 - 100 / (1 + ag / np.where(al > 0, al, 1e-12))
    return (rsi - 50) / 50


@register("tech_roc10", ("chfq",), 1, "10 日动量 close/close[-10]-1")
def _(b):
    c = _g(b, "chfq")
    out = np.full_like(c, np.nan)
    out[10:] = c[10:] / c[:-10] - 1
    return out


@register("tech_bias20", ("chfq",), 0, "BIAS 20 日 (C-MA20)/MA20")
def _(b):
    c = _g(b, "chfq")
    ma = _sma(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c - ma) / ma


# ---------- 随机/超卖 ----------
@register("tech_kdj_j", ("raw_high", "raw_low", "raw_close"), 0, "KDJ J 值 (J-50)/50")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    n = 9
    hn = _roll_max(h, n)
    ln = _roll_min(l, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsv = np.where(hn > ln, (c - ln) / np.where(hn - ln > 0, hn - ln, np.nan) * 100, 50)
    K = _ema(rsv, 3)  # 近似（标准 KDJ 用 1/3 平滑，EMA(3) 接近）
    D = _ema(K, 3)
    J = 3 * K - 2 * D
    return (J - 50) / 50


@register("tech_kdj_k", ("raw_high", "raw_low", "raw_close"), 0, "KDJ K 值 / 100")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    hn = _roll_max(h, 9)
    ln = _roll_min(l, 9)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsv = np.where(hn > ln, (c - ln) / np.where(hn - ln > 0, hn - ln, np.nan) * 100, 50)
    K = _ema(rsv, 3)
    return K / 100


@register("tech_wr14", ("raw_high", "raw_low", "raw_close"), 0, "Williams %R（取负，高=超买）")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    hn = _roll_max(h, 14)
    ln = _roll_min(l, 14)
    rng = hn - ln
    with np.errstate(invalid="ignore", divide="ignore"):
        return -(hn - c) / np.where(rng > 0, rng, np.nan)


@register("tech_cci14", ("raw_high", "raw_low", "raw_close"), 0, "CCI 14 日")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    tp = (h + l + c) / 3
    ma = _sma(tp, 14)
    md = _sma(np.abs(tp - ma), 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (tp - ma) / (0.015 * np.where(md > 0, md, np.nan))


# ---------- 波动率 ----------
@register("tech_boll_bw", ("chfq",), 0, "布林带宽 (U-L)/Mid 20 日 2σ")
def _(b):
    c = _g(b, "chfq")
    mid = _sma(c, 20)
    sd = _std(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 4 * sd / mid


@register("tech_boll_pb", ("chfq",), 0, "布林 %B=(C-L)/(U-L)")
def _(b):
    c = _g(b, "chfq")
    mid = _sma(c, 20)
    sd = _std(c, 20)
    upper, lower = mid + 2*sd, mid - 2*sd
    rng = upper - lower
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c - lower) / np.where(rng > 0, rng, np.nan)


@register("tech_atr14", ("raw_high", "raw_low", "raw_close"), -1, "ATR14 / close")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    pc = np.vstack([c[:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = _sma(tr, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        return atr / c


@register("tech_vol_ratio5", ("chfq",), 0, "短长期波动率比 STD(ret,5)/STD(ret,20)")
def _(b):
    c = _g(b, "chfq")
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    s5, s20 = _std(ret, 5), _std(ret, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s5 / np.where(s20 > 0, s20, np.nan)


# ---------- 成交量 ----------
@register("tech_obv_slope", ("chfq", "raw_vol"), 1, "OBV 10 日变化率")
def _(b):
    c, v = _g(b, "chfq"), _g(b, "raw_vol")
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    ret_s = ret[1:]  # (T-1, N) 与 v[1:] 对齐
    obv = np.cumsum(np.where(np.isfinite(ret_s) & (ret_s > 0), v[1:],
                    np.where(np.isfinite(ret_s) & (ret_s < 0), -v[1:], 0)), axis=0)
    obv = np.vstack([np.zeros((1, c.shape[1])), obv])
    out = np.full_like(c, np.nan)
    out[10:] = (obv[10:] - obv[:-10]) / (np.abs(obv[:-10]) + 1)
    return out


@register("tech_vol_ma_ratio", ("raw_vol",), 0, "量比 vol / MA(vol,20)")
def _(b):
    v = _g(b, "raw_vol")
    ma = _sma(v, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.where(ma > 0, ma, np.nan)


@register("tech_amt_chg5", ("amount",), 0, "成交额 5 日变化 amount/MA(amount,5)-1")
def _(b):
    a = _g(b, "amount")
    ma = _sma(a, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        return a / np.where(ma > 0, ma, np.nan) - 1


@register("tech_psy12", ("chfq",), 0, "心理线 count(ret>0,12)/12")
def _(b):
    c = _g(b, "chfq")
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    up = (ret > 0).astype(float)
    return _sma(up, 12)


# ---------- 均线形态 ----------
@register("tech_ema_cross", ("chfq",), 1, "EMA5/EMA20-1 均线偏离")
def _(b):
    c = _g(b, "chfq")
    e5, e20 = _ema(c, 5), _ema(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return e5 / e20 - 1


@register("tech_ma_slope20", ("chfq",), 1, "MA20 斜率 (MA20-MA20[-5])/MA20[-5]")
def _(b):
    c = _g(b, "chfq")
    ma = _sma(c, 20)
    out = np.full_like(c, np.nan)
    out[5:] = (ma[5:] - ma[:-5]) / np.where(np.abs(ma[:-5]) > 0, np.abs(ma[:-5]), np.nan)
    return out


@register("tech_close_ma5", ("chfq",), 0, "close/MA5-1")
def _(b):
    c = _g(b, "chfq")
    ma = _sma(c, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / ma - 1


@register("tech_close_ma60", ("chfq",), 0, "close/MA60-1")
def _(b):
    c = _g(b, "chfq")
    ma = _sma(c, 60)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / ma - 1


@register("tech_bbi_dev", ("chfq",), 0, "close/BBI-1, BBI=(MA3+MA6+MA12+MA24)/4")
def _(b):
    c = _g(b, "chfq")
    bbi = (_sma(c, 3) + _sma(c, 6) + _sma(c, 12) + _sma(c, 24)) / 4
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / bbi - 1


# ---------- 价格形态 ----------
@register("tech_gap_ret", ("ohfq", "chfq"), 0, "跳空 open/prev_close-1")
def _(b):
    o, c = _g(b, "ohfq"), _g(b, "chfq")
    out = np.full_like(o, np.nan)
    out[1:] = o[1:] / c[:-1] - 1
    return out


@register("tech_upper_shadow", ("raw_high", "raw_close", "ohfq"), -1, "上影线 (H-max(O,C))/C")
def _(b):
    h, c, o = _g(b, "raw_high"), _g(b, "raw_close"), _g(b, "ohfq")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (h - np.maximum(o, c)) / c


@register("tech_lower_shadow", ("raw_high", "raw_low", "raw_close", "ohfq"), 1, "下影线 (min(O,C)-L)/C")
def _(b):
    l, c, o = _g(b, "raw_low"), _g(b, "raw_close"), _g(b, "ohfq")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.minimum(o, c) - l) / c


@register("tech_body_ratio", ("raw_high", "raw_low", "raw_close", "ohfq"), 0, "K 线实体占比 |C-O|/(H-L)")
def _(b):
    h, l, c, o = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close"), _g(b, "ohfq")
    rng = h - l
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(c - o) / np.where(rng > 0, rng, np.nan)


@register("tech_new_high20", ("chfq",), 0, "距 20 日新高 close/max(close,20)-1")
def _(b):
    c = _g(b, "chfq")
    m = _roll_max(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / m - 1


@register("tech_new_low20", ("chfq",), 0, "距 20 日新低 close/min(close,20)-1")
def _(b):
    c = _g(b, "chfq")
    m = _roll_min(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / m - 1


# ---------- 趋势强度 ----------
@register("tech_dmi_plus", ("raw_high", "raw_low", "raw_close"), 1, "+DI(14)-(-DI(14))")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    pc = np.vstack([c[:1], c[:-1]])
    ph = np.vstack([h[:1], h[:-1]])
    pl = np.vstack([l[:1], l[:-1]])
    up = h - ph
    dn = pl - l
    plus_dm = np.where((up > dn) & (up > 0), up, 0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = _sma(tr, 14)
    pdm_s = _sma(plus_dm, 14)
    mdm_s = _sma(minus_dm, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi = 100 * pdm_s / np.where(atr > 0, atr, np.nan)
        mdi = 100 * mdm_s / np.where(atr > 0, atr, np.nan)
    return pdi - mdi


@register("tech_adx14", ("raw_high", "raw_low", "raw_close"), 0, "ADX(14)/100")
def _(b):
    h, l, c = _g(b, "raw_high"), _g(b, "raw_low"), _g(b, "raw_close")
    pc = np.vstack([c[:1], c[:-1]])
    ph = np.vstack([h[:1], h[:-1]])
    pl = np.vstack([l[:1], l[:-1]])
    up = h - ph
    dn = pl - l
    plus_dm = np.where((up > dn) & (up > 0), up, 0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = _sma(tr, 14)
    pdm_s = _sma(plus_dm, 14)
    mdm_s = _sma(minus_dm, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi = 100 * pdm_s / np.where(atr > 0, atr, np.nan)
        mdi = 100 * mdm_s / np.where(atr > 0, atr, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    adx = _sma(dx, 14)
    return adx / 100


@register("tech_bb_pos", ("chfq",), 0, "布林位置 (C-Mid)/σ")
def _(b):
    c = _g(b, "chfq")
    mid = _sma(c, 20)
    sd = _std(c, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c - mid) / np.where(sd > 0, sd, np.nan)


@register("tech_sar_dist", ("raw_high", "raw_low", "raw_close"), 1, "距 SAR / close（简化版）")
def _(b):
    c = _g(b, "raw_close")
    # 简化 SAR：用 20 日 parabolic 近似（完整 SAR 太复杂，用 trend 方向 × ATR 距离代理）
    ma = _sma(c, 20)
    sd = _std(c, 20)
    trend = np.sign(c - ma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return trend * (c - ma) / np.where(sd > 0, sd, np.nan)
