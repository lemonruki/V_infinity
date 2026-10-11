# -*- coding: utf-8 -*-
"""gpt279 factor_daily 的 22 个因子复算（legacy22）。

定义来源：gpt286b_runner.py L50-114（带行号全文存档
logs/20261004_030652_gpt286b_runner_numbered.txt）。逐条按其代码复刻以便对数；
其中 macd_dif 的初始化以"当日收盘"为种子回扫最近 40 根（等价核卷积实现），
pdist10=(close%10)/10 为其特有定义；amount20=mean(vol,20)*close（非 mean(amount)）。
全部只用 ≤t 数据。
"""
import numpy as np
import pandas as pd
from . import gridops as G
from . import register

FAMILY = "legacy22"


def F(name, formula, window, fields, notes=""):
    def deco(fn):
        fn.__name__ = name
        fn.formula = formula
        fn.window = window
        fn.fields = fields
        fn.notes = notes
        fn.status = "implemented(按 runner 复刻)"
        register(FAMILY)(fn)
        return fn
    return deco


def _raw_close(p):
    """runner 用未复权收盘。"""
    return p["close"] / p["adj"]


@F("ret5", "close/delay(close,5)-1", 5, "close(bfq)")
def ret5(p):
    c = _raw_close(p)
    return G.safe_div(c, G.delay(c, 5)) - 1


@F("ret21", "close/delay(close,21)-1", 21, "close(bfq)")
def ret21(p):
    c = _raw_close(p)
    return G.safe_div(c, G.delay(c, 21)) - 1


@F("ret63", "close/delay(close,63)-1", 63, "close(bfq)")
def ret63(p):
    c = _raw_close(p)
    return G.safe_div(c, G.delay(c, 63)) - 1


@F("macd_dif", "EMA12-EMA26；种子=当日收盘，回扫最近 40 根（runner L71-75 等价核卷积）", 40,
  "close(bfq)", "runner 的初始化含未来项（种子取当日），此处仅复刻其对数口径")
def macd_dif(p):
    c = _raw_close(p)
    n = 40
    out = np.full(c.shape, np.nan)
    for a, tag in ((2.0 / 13.0, 12), (2.0 / 27.0, 26)):
        r = 1 - a
        k = np.array([a * r ** (n - 1 - k) for k in range(n)])
        ema = G._roll_dot(c, k) + r ** n * c
        if tag == 12:
            e12 = ema
        else:
            e26 = ema
    out = e12 - e26
    return out


@F("alpha63", "ret63 - 指数 ret63（指数=999002，来自 gpt244/market.db 只读；缺则用 000300.SH）", 63,
  "close(bfq), index", "指数源差异是主要对数差异来源")
def alpha63(p):
    c = _raw_close(p)
    own = G.safe_div(c, G.delay(c, 63)) - 1
    ir = np.tile(p["idx_ret"][:, None], (1, c.shape[1]))
    logret = np.log(1 + ir)
    s = pd.DataFrame(logret).rolling(63, min_periods=63).sum().to_numpy()
    idx63 = np.exp(s) - 1
    return own - idx63


@F("rstd63", "std(63 个日收益, ddof=1)", 64, "close(bfq)")
def rstd63(p):
    c = _raw_close(p)
    r = c / G.delay(c, 1) - 1
    return G.ts_std(r, 63, ddof=1)


@F("beta250", "cov(ret[-63:], idx[-63:])/var(idx[-63:])（runner L79-85，63 窗口）", 64,
  "close(bfq), index", "名称 250 但实为 63 窗口（runner 事实）")
def beta250(p):
    c = _raw_close(p)
    r = c / G.delay(c, 1) - 1
    ir = p["idx_ret"]
    cov = G.covariance(r, ir, 63)
    var = G.covariance(ir, ir, 63)
    return G.safe_div(cov, var)


@F("amp21", "(max(high,21)-min(low,21))/close", 21, "high,low,close(bfq)")
def amp21(p):
    a = p["adj"]
    h, l = p["high"] / a, p["low"] / a
    c = _raw_close(p)
    return G.safe_div(G.ts_max(h, 21) - G.ts_min(l, 21), c)


@F("rsi14", "100*Σ涨/(Σ涨+Σ跌)，14 日简单和（runner L89-94）", 15, "close(bfq)")
def rsi14(p):
    c = _raw_close(p)
    d = c - G.delay(c, 1)
    up = G.ts_sum(np.maximum(d, 0), 14)
    dn = G.ts_sum(np.maximum(-d, 0), 14)
    return G.safe_div(100 * up, up + dn)


@F("pdist10", "(close % 10)/10（runner L95）", 1, "close(bfq)")
def pdist10(p):
    c = _raw_close(p)
    return (c % 10) / 10


@F("a101_101", "(close-open)/(high-low)（runner L96；h<=l → NaN）", 1, "ohlc(bfq)")
def a101_101(p):
    a = p["adj"]
    o, h, l, c = p["open"] / a, p["high"] / a, p["low"] / a, _raw_close(p)
    rng = h - l
    return np.where(rng > 0, (c - o) / np.where(rng > 0, rng, np.nan), np.nan)


@F("a101_6", "-pearson(open, vol, 10)（runner L97-103）", 10, "open(bfq), vol")
def a101_6(p):
    a = p["adj"]
    o = p["open"] / a
    return -1 * G.correlation(o, p["vol"], 10)


@F("a101_1", "mean(近 10 日负收益)（runner L104-105）", 11, "close(bfq)")
def a101_1(p):
    c = _raw_close(p)
    r = G.safe_div(c - G.delay(c, 1), G.delay(c, 1))
    s_ = G.ts_sum(np.where(r < 0, r, 0.0), 10)
    cnt = G.ts_sum(np.where(np.isnan(r), np.nan, (r < 0).astype(float)), 10)
    return np.where(cnt > 0, G.safe_div(s_, cnt), np.nan)


@F("turn5", "mean(turnover_rate,5)", 5, "daily_basic")
def turn5(p):
    return G.ts_mean(p["turnover_rate"], 5)


@F("ep", "1/pe（静态市盈率）", 1, "daily_basic")
def ep(p):
    pe = p.f.get("pe", p["pe_ttm"])
    return np.where(np.isnan(pe) | (pe <= 0), np.nan, 1.0 / pe)


@F("bp", "1/pb", 1, "daily_basic")
def bp(p):
    pb = p["pb"]
    return np.where(np.isnan(pb) | (pb <= 0), np.nan, 1.0 / pb)


@F("sp", "1/ps（静态市销率）", 1, "daily_basic")
def sp(p):
    ps = p.f.get("ps", p["ps_ttm"])
    return np.where(np.isnan(ps) | (ps <= 0), np.nan, 1.0 / ps)


@F("dp", "dv_ttm/100", 1, "daily_basic")
def dp(p):
    dv = p["dv_ttm"]
    return np.where(np.isnan(dv) | (dv <= 0), np.nan, dv / 100.0)


@F("size", "total_mv（万元）", 1, "daily_basic")
def size(p):
    return p["cap"]


@F("fsize", "float_mv/circ_mv（对数时另行判定）", 1, "daily_basic", "runner 未给公式，对数时判定用哪列")
def fsize(p):
    return p.get("float_mv", p["circ_mv"])


@F("vol20", "mean(vol,20)", 20, "vol")
def vol20(p):
    return G.ts_mean(p["vol"], 20)


@F("amount20", "mean(vol,20)*close（runner L106-107，非 mean(amount)）", 20, "vol, close(bfq)")
def amount20(p):
    return G.ts_mean(p["vol"], 20) * _raw_close(p)
