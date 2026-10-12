# -*- coding: utf-8 -*-
"""Alpha101（Kakushadze 2016, "101 Formulaic Alphas"）。

口径（与 ops 一致）：rank = 横截面百分位；ts_rank = 窗口内百分位（0..1）；ts_argmax / ts_argmin = 1..d 的位置；
decay_linear 权重 d..1；窗口长度非整数时向下取整；adv{d} = ts_mean(volume, d)。
IndNeutralize 需要 PIT 行业网格：sw_l1 只有当前截面、不进 ALLOWED_INPUTS（D-C8-5），这类公式记“数据缺”。
"""
import functools as _ft
import warnings as _wn

import numpy as np

from . import lib, missing, duplicate  # noqa: F401
from . import ops as O

A = "alpha101"
IND = "IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5）"


def adv(F, d):
    return O.ts_mean(F.volume, d)


@lib("a101_001", A, "rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5",
     ("returns", "close"), 26)
def a101_001(F):
    x = O.where(F.returns < 0, O.ts_std(F.returns, 20), F.close)
    return O.rank(O.ts_argmax(O.signed_power(x, 2.0), 5)) - 0.5


@lib("a101_002", A, "-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6)",
     ("volume", "close", "open"), 9)
def a101_002(F):
    return -1 * O.correlation(O.rank(O.delta(O.log(F.volume), 2)), O.rank((F.close - F.open) / F.open), 6)


@lib("a101_003", A, "-1 * correlation(rank(open), rank(volume), 10)", ("open", "volume"), 10)
def a101_003(F):
    return -1 * O.correlation(O.rank(F.open), O.rank(F.volume), 10)


@lib("a101_004", A, "-1 * Ts_Rank(rank(low), 9)", ("low",), 9)
def a101_004(F):
    return -1 * O.ts_rank(O.rank(F.low), 9)


@lib("a101_005", A, "rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap))))",
     ("open", "vwap", "close"), 10)
def a101_005(F):
    return O.rank(F.open - O.ts_sum(F.vwap, 10) / 10) * (-1 * O.abs_(O.rank(F.close - F.vwap)))


# ---------- a101_006 … a101_101 ----------
# 逐元素比较 / 逻辑运算：任一侧为 NaN 时结果为 NaN（与 O.where 的口径一致），否则 1.0 / 0.0。
# 两个参数的 max / min（非 ts_ 版本）为逐元素 np.fmax / np.fmin。


def _quiet(fn):
    @_ft.wraps(fn)
    def run(F):
        with np.errstate(all="ignore"), _wn.catch_warnings():
            _wn.simplefilter("ignore", RuntimeWarning)
            return fn(F)
    return run


def L(name, formula, fields, lookback, note=""):
    deco = lib(name, A, formula, fields, lookback, note=note)
    return lambda fn: deco(_quiet(fn))


def _nan_any(*xs):
    m = None
    for x in xs:
        k = np.isnan(np.asarray(x, dtype=float))
        m = k if m is None else (m | k)
    return m


def _lt(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(_nan_any(a, b), np.nan, (a < b).astype(float))


def _le(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(_nan_any(a, b), np.nan, (a <= b).astype(float))


def _gt(a, b):
    return _lt(b, a)


def _ge(a, b):
    return _le(b, a)


@L("a101_006", "-1 * correlation(open, volume, 10)", ("open", "volume"), 10)
def a101_006(F):
    return -1 * O.correlation(F.open, F.volume, 10)


@L("a101_007", "((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))",
   ("volume", "close"), 67)
def a101_007(F):
    d7 = O.delta(F.close, 7)
    return O.where(_lt(adv(F, 20), F.volume), -1 * O.ts_rank(O.abs_(d7), 60) * O.sign(d7), -1.0)


@L("a101_008", "-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10)))",
   ("open", "returns"), 16)
def a101_008(F):
    x = O.ts_sum(F.open, 5) * O.ts_sum(F.returns, 5)
    return -1 * O.rank(x - O.delay(x, 10))


def _a9(F, d):
    dc = O.delta(F.close, 1)
    return O.where(_lt(0, O.ts_min(dc, d)), dc, O.where(_lt(O.ts_max(dc, d), 0), dc, -1 * dc))


@L("a101_009", "((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? "
   "delta(close, 1) : (-1 * delta(close, 1))))", ("close",), 6)
def a101_009(F):
    return _a9(F, 5)


@L("a101_010", "rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? "
   "delta(close, 1) : (-1 * delta(close, 1)))))", ("close",), 5)
def a101_010(F):
    return O.rank(_a9(F, 4))


@L("a101_011", "((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))",
   ("vwap", "close", "volume"), 4)
def a101_011(F):
    x = F.vwap - F.close
    return (O.rank(O.ts_max(x, 3)) + O.rank(O.ts_min(x, 3))) * O.rank(O.delta(F.volume, 3))


@L("a101_012", "sign(delta(volume, 1)) * (-1 * delta(close, 1))", ("volume", "close"), 2)
def a101_012(F):
    return O.sign(O.delta(F.volume, 1)) * (-1 * O.delta(F.close, 1))


@L("a101_013", "-1 * rank(covariance(rank(close), rank(volume), 5))", ("close", "volume"), 5)
def a101_013(F):
    return -1 * O.rank(O.covariance(O.rank(F.close), O.rank(F.volume), 5))


@L("a101_014", "(-1 * rank(delta(returns, 3))) * correlation(open, volume, 10)", ("returns", "open", "volume"), 10)
def a101_014(F):
    return (-1 * O.rank(O.delta(F.returns, 3))) * O.correlation(F.open, F.volume, 10)


@L("a101_015", "-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3)", ("high", "volume"), 6)
def a101_015(F):
    return -1 * O.ts_sum(O.rank(O.correlation(O.rank(F.high), O.rank(F.volume), 3)), 3)


@L("a101_016", "-1 * rank(covariance(rank(high), rank(volume), 5))", ("high", "volume"), 5)
def a101_016(F):
    return -1 * O.rank(O.covariance(O.rank(F.high), O.rank(F.volume), 5))


@L("a101_017", "(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * "
   "rank(ts_rank((volume / adv20), 5)))", ("close", "volume"), 25)
def a101_017(F):
    return ((-1 * O.rank(O.ts_rank(F.close, 10))) * O.rank(O.delta(O.delta(F.close, 1), 1))
            * O.rank(O.ts_rank(F.volume / adv(F, 20), 5)))


@L("a101_018", "-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10)))",
   ("close", "open"), 10)
def a101_018(F):
    co = F.close - F.open
    return -1 * O.rank(O.ts_std(O.abs_(co), 5) + co + O.correlation(F.close, F.open, 10))


@L("a101_019", "((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))",
   ("close", "returns"), 251)
def a101_019(F):
    return (-1 * O.sign((F.close - O.delay(F.close, 7)) + O.delta(F.close, 7))) * (1 + O.rank(1 + O.ts_sum(F.returns, 250)))


@L("a101_020", "(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * "
   "rank((open - delay(low, 1))))", ("open", "high", "close", "low"), 1)
def a101_020(F):
    return ((-1 * O.rank(F.open - O.delay(F.high, 1))) * O.rank(F.open - O.delay(F.close, 1))
            * O.rank(F.open - O.delay(F.low, 1)))


@L("a101_021", "((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : "
   "(((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < (volume / adv20)) || "
   "((volume / adv20) == 1)) ? 1 : (-1 * 1))))", ("close", "volume"), 20)
def a101_021(F):
    m8, s8, m2 = O.ts_sum(F.close, 8) / 8, O.ts_std(F.close, 8), O.ts_sum(F.close, 2) / 2
    r = F.volume / adv(F, 20)
    return O.where(_lt(m8 + s8, m2), -1.0, O.where(_lt(m2, m8 - s8), 1.0, O.where(_ge(r, 1.0), 1.0, -1.0)))


@L("a101_022", "-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20)))",
   ("high", "volume", "close"), 20)
def a101_022(F):
    return -1 * (O.delta(O.correlation(F.high, F.volume, 5), 5) * O.rank(O.ts_std(F.close, 20)))


@L("a101_023", "(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)", ("high",), 20)
def a101_023(F):
    return O.where(_lt(O.ts_sum(F.high, 20) / 20, F.high), -1 * O.delta(F.high, 2), 0.0)


@L("a101_024", "((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) || "
   "((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ? (-1 * (close - ts_min(close, 100))) : "
   "(-1 * delta(close, 3)))", ("close",), 200)
def a101_024(F):
    x = O.delta(O.ts_sum(F.close, 100) / 100, 100) / O.delay(F.close, 100)
    return O.where(_le(x, 0.05), -1 * (F.close - O.ts_min(F.close, 100)), -1 * O.delta(F.close, 3))


@L("a101_025", "rank(((((-1 * returns) * adv20) * vwap) * (high - close)))",
   ("returns", "volume", "vwap", "high", "close"), 20)
def a101_025(F):
    return O.rank((-1 * F.returns) * adv(F, 20) * F.vwap * (F.high - F.close))


@L("a101_026", "-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)", ("volume", "high"), 13)
def a101_026(F):
    return -1 * O.ts_max(O.correlation(O.ts_rank(F.volume, 5), O.ts_rank(F.high, 5), 5), 3)


@L("a101_027", "((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1)",
   ("volume", "vwap"), 8)
def a101_027(F):
    x = O.rank(O.ts_sum(O.correlation(O.rank(F.volume), O.rank(F.vwap), 6), 2) / 2.0)
    return O.where(_lt(0.5, x), -1.0, 1.0)


@L("a101_028", "scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))",
   ("volume", "low", "high", "close"), 25)
def a101_028(F):
    return O.scale(O.correlation(adv(F, 20), F.low, 5) + (F.high + F.low) / 2 - F.close)


@L("a101_029", "(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5))))), 2), "
   "1))))), 1), 5) + ts_rank(delay((-1 * returns), 6), 5))", ("close", "returns"), 12,
   note="外层 min(x, 5) 按原文约定为 ts_min(x, 5)；product(·, 1)、sum(·, 1) 为恒等")
def a101_029(F):
    x = O.rank(O.rank(-1 * O.rank(O.delta(F.close - 1, 5))))
    x = O.ts_sum(O.ts_min(x, 2), 1)
    x = O.ts_product(O.rank(O.rank(O.scale(O.log(x)))), 1)
    return O.ts_min(x, 5) + O.ts_rank(O.delay(-1 * F.returns, 6), 5)


@L("a101_030", "(((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1) - delay(close, 2)))) + "
   "sign((delay(close, 2) - delay(close, 3)))))) * sum(volume, 5)) / sum(volume, 20))", ("close", "volume"), 20)
def a101_030(F):
    c = F.close
    s = (O.sign(c - O.delay(c, 1)) + O.sign(O.delay(c, 1) - O.delay(c, 2)) + O.sign(O.delay(c, 2) - O.delay(c, 3)))
    return (1.0 - O.rank(s)) * O.ts_sum(F.volume, 5) / O.ts_sum(F.volume, 20)


@L("a101_031", "((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) + "
   "rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))", ("close", "volume", "low"), 32)
def a101_031(F):
    a = O.rank(O.rank(O.rank(O.decay_linear(-1 * O.rank(O.rank(O.delta(F.close, 10))), 10))))
    return a + O.rank(-1 * O.delta(F.close, 3)) + O.sign(O.scale(O.correlation(adv(F, 20), F.low, 12)))


@L("a101_032", "(scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230))))",
   ("close", "vwap"), 235)
def a101_032(F):
    return O.scale(O.ts_sum(F.close, 7) / 7 - F.close) + 20 * O.scale(O.correlation(F.vwap, O.delay(F.close, 5), 230))


@L("a101_033", "rank((-1 * ((1 - (open / close))^1)))", ("open", "close"), 1)
def a101_033(F):
    return O.rank(-1 * (1 - F.open / F.close))


@L("a101_034", "rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))",
   ("returns", "close"), 6)
def a101_034(F):
    return O.rank((1 - O.rank(O.ts_std(F.returns, 2) / O.ts_std(F.returns, 5))) + (1 - O.rank(O.delta(F.close, 1))))


@L("a101_035", "((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))",
   ("volume", "close", "high", "low", "returns"), 33)
def a101_035(F):
    return (O.ts_rank(F.volume, 32) * (1 - O.ts_rank(F.close + F.high - F.low, 16))
            * (1 - O.ts_rank(F.returns, 32)))


@L("a101_036", "(((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) + (0.7 * rank((open - close)))) + "
   "(0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + "
   "(0.6 * rank((((sum(close, 200) / 200) - open) * (close - open)))))",
   ("close", "open", "volume", "returns", "vwap"), 200)
def a101_036(F):
    c, o = F.close, F.open
    return (2.21 * O.rank(O.correlation(c - o, O.delay(F.volume, 1), 15)) + 0.7 * O.rank(o - c)
            + 0.73 * O.rank(O.ts_rank(O.delay(-1 * F.returns, 6), 5))
            + O.rank(O.abs_(O.correlation(F.vwap, adv(F, 20), 6)))
            + 0.6 * O.rank((O.ts_sum(c, 200) / 200 - o) * (c - o)))


@L("a101_037", "(rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close)))",
   ("open", "close"), 201)
def a101_037(F):
    return O.rank(O.correlation(O.delay(F.open - F.close, 1), F.close, 200)) + O.rank(F.open - F.close)


@L("a101_038", "((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))", ("close", "open"), 10)
def a101_038(F):
    return (-1 * O.rank(O.ts_rank(F.close, 10))) * O.rank(F.close / F.open)


@L("a101_039", "((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * "
   "(1 + rank(sum(returns, 250))))", ("close", "volume", "returns"), 251)
def a101_039(F):
    x = O.delta(F.close, 7) * (1 - O.rank(O.decay_linear(F.volume / adv(F, 20), 9)))
    return (-1 * O.rank(x)) * (1 + O.rank(O.ts_sum(F.returns, 250)))


@L("a101_040", "((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))", ("high", "volume"), 10)
def a101_040(F):
    return (-1 * O.rank(O.ts_std(F.high, 10))) * O.correlation(F.high, F.volume, 10)


@L("a101_041", "(((high * low)^0.5) - vwap)", ("high", "low", "vwap"), 1)
def a101_041(F):
    return (F.high * F.low) ** 0.5 - F.vwap


@L("a101_042", "(rank((vwap - close)) / rank((vwap + close)))", ("vwap", "close"), 1)
def a101_042(F):
    return O.rank(F.vwap - F.close) / O.rank(F.vwap + F.close)


@L("a101_043", "(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))", ("volume", "close"), 40)
def a101_043(F):
    return O.ts_rank(F.volume / adv(F, 20), 20) * O.ts_rank(-1 * O.delta(F.close, 7), 8)


@L("a101_044", "(-1 * correlation(high, rank(volume), 5))", ("high", "volume"), 5)
def a101_044(F):
    return -1 * O.correlation(F.high, O.rank(F.volume), 5)


@L("a101_045", "(-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2)) * "
   "rank(correlation(sum(close, 5), sum(close, 20), 2))))", ("close", "volume"), 25)
def a101_045(F):
    c = F.close
    return -1 * (O.rank(O.ts_sum(O.delay(c, 5), 20) / 20) * O.correlation(c, F.volume, 2)
                 * O.rank(O.correlation(O.ts_sum(c, 5), O.ts_sum(c, 20), 2)))


def _slope_diff(F):
    c = F.close
    return (O.delay(c, 20) - O.delay(c, 10)) / 10 - (O.delay(c, 10) - c) / 10


@L("a101_046", "((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10))) ? "
   "(-1 * 1) : (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : "
   "((-1 * 1) * (close - delay(close, 1)))))", ("close",), 21)
def a101_046(F):
    x = _slope_diff(F)
    return O.where(_lt(0.25, x), -1.0, O.where(_lt(x, 0), 1.0, -1 * (F.close - O.delay(F.close, 1))))


@L("a101_047", "((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - "
   "rank((vwap - delay(vwap, 5))))", ("close", "volume", "high", "vwap"), 20)
def a101_047(F):
    a = O.rank(1 / F.close) * F.volume / adv(F, 20)
    b = F.high * O.rank(F.high - F.close) / (O.ts_sum(F.high, 5) / 5)
    return a * b - O.rank(F.vwap - O.delay(F.vwap, 5))


missing("a101_048", A, "(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1), 1), 250) * "
        "delta(close, 1)) / close), IndClass.subindustry) / sum(((delta(close, 1) / delay(close, 1))^2), 250))", IND)


@L("a101_049", "(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.1)) ? "
   "1 : ((-1 * 1) * (close - delay(close, 1))))", ("close",), 21)
def a101_049(F):
    return O.where(_lt(_slope_diff(F), -0.1), 1.0, -1 * (F.close - O.delay(F.close, 1)))


@L("a101_050", "(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))", ("volume", "vwap"), 10)
def a101_050(F):
    return -1 * O.ts_max(O.rank(O.correlation(O.rank(F.volume), O.rank(F.vwap), 5)), 5)


@L("a101_051", "(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.05)) ? "
   "1 : ((-1 * 1) * (close - delay(close, 1))))", ("close",), 21)
def a101_051(F):
    return O.where(_lt(_slope_diff(F), -0.05), 1.0, -1 * (F.close - O.delay(F.close, 1)))


@L("a101_052", "((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - "
   "sum(returns, 20)) / 220))) * ts_rank(volume, 5))", ("low", "returns", "volume"), 241)
def a101_052(F):
    m = O.ts_min(F.low, 5)
    return ((-1 * m + O.delay(m, 5)) * O.rank((O.ts_sum(F.returns, 240) - O.ts_sum(F.returns, 20)) / 220)
            * O.ts_rank(F.volume, 5))


@L("a101_053", "(-1 * delta((((close - low) - (high - close)) / (close - low)), 9))", ("close", "low", "high"), 10)
def a101_053(F):
    c, lo, hi = F.close, F.low, F.high
    return -1 * O.delta(((c - lo) - (hi - c)) / (c - lo), 9)


@L("a101_054", "((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))", ("low", "close", "open", "high"), 1)
def a101_054(F):
    return (-1 * ((F.low - F.close) * F.open ** 5)) / ((F.low - F.high) * F.close ** 5)


@L("a101_055", "(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))), "
   "rank(volume), 6))", ("close", "low", "high", "volume"), 18)
def a101_055(F):
    mn = O.ts_min(F.low, 12)
    return -1 * O.correlation(O.rank((F.close - mn) / (O.ts_max(F.high, 12) - mn)), O.rank(F.volume), 6)


@L("a101_056", "(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))",
   ("returns", "cap"), 11, note="cap = total_mv（万元）；只进横截面 rank，单位不影响")
def a101_056(F):
    r = F.returns
    return 0 - (O.rank(O.ts_sum(r, 10) / O.ts_sum(O.ts_sum(r, 2), 3)) * O.rank(r * F.cap))


@L("a101_057", "(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))",
   ("close", "vwap"), 31)
def a101_057(F):
    return 0 - (F.close - F.vwap) / O.decay_linear(O.rank(O.ts_argmax(F.close, 30)), 2)


missing("a101_058", A, "(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, "
        "3.92795), 7.89291), 5.50322))", IND)
missing("a101_059", A, "(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * "
        "(1 - 0.728317))), IndClass.industry), volume, 4.25197), 16.2289), 8.19648))", IND)


@L("a101_060", "(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - "
   "scale(rank(ts_argmax(close, 10))))))", ("close", "low", "high", "volume"), 10)
def a101_060(F):
    c, lo, hi = F.close, F.low, F.high
    x = ((c - lo) - (hi - c)) / (hi - lo) * F.volume
    return 0 - (2 * O.scale(O.rank(x)) - O.scale(O.rank(O.ts_argmax(c, 10))))


@L("a101_061", "(rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180, 17.9282)))",
   ("vwap", "volume"), 198)
def a101_061(F):
    return _lt(O.rank(F.vwap - O.ts_min(F.vwap, 16.1219)), O.rank(O.correlation(F.vwap, adv(F, 180), 17.9282)))


@L("a101_062", "((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) < rank(((rank(open) + rank(open)) < "
   "(rank(((high + low) / 2)) + rank(high))))) * -1)", ("vwap", "volume", "open", "high", "low"), 51)
def a101_062(F):
    a = O.rank(O.correlation(F.vwap, O.ts_sum(adv(F, 20), 22.4101), 9.91009))
    b = O.rank(_lt(O.rank(F.open) + O.rank(F.open), O.rank((F.high + F.low) / 2) + O.rank(F.high)))
    return _lt(a, b) * -1


missing("a101_063", A, "((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2.25164), 8.22237)) - "
        "rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37.2467), "
        "13.557), 12.2883))) * -1)", IND)


@L("a101_064", "((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12.7054), sum(adv120, 12.7054), "
   "16.6208)) < rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)",
   ("open", "low", "volume", "high", "vwap"), 148)
def a101_064(F):
    w = 0.178404
    a = O.rank(O.correlation(O.ts_sum(F.open * w + F.low * (1 - w), 12.7054), O.ts_sum(adv(F, 120), 12.7054),
                             16.6208))
    b = O.rank(O.delta((F.high + F.low) / 2 * w + F.vwap * (1 - w), 3.69741))
    return _lt(a, b) * -1


@L("a101_065", "((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8.6911), 6.40374)) < "
   "rank((open - ts_min(open, 13.635)))) * -1)", ("open", "vwap", "volume"), 74)
def a101_065(F):
    w = 0.00817205
    a = O.rank(O.correlation(F.open * w + F.vwap * (1 - w), O.ts_sum(adv(F, 60), 8.6911), 6.40374))
    b = O.rank(F.open - O.ts_min(F.open, 13.635))
    return _lt(a, b) * -1


@L("a101_066", "((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) + Ts_Rank(decay_linear(((((low * 0.96633) + "
   "(low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)",
   ("vwap", "low", "open", "high"), 17)
def a101_066(F):
    w = 0.96633
    a = O.rank(O.decay_linear(O.delta(F.vwap, 3.51013), 7.23052))
    x = ((F.low * w + F.low * (1 - w)) - F.vwap) / (F.open - (F.high + F.low) / 2)
    return (a + O.ts_rank(O.decay_linear(x, 11.4157), 6.72611)) * -1


missing("a101_067", A, "((rank((high - ts_min(high, 2.14593)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), "
        "IndNeutralize(adv20, IndClass.subindustry), 6.02936))) * -1)", IND)


@L("a101_068", "((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) < rank(delta(((close * 0.518371) + "
   "(low * (1 - 0.518371))), 1.06157))) * -1)", ("high", "volume", "close", "low"), 36)
def a101_068(F):
    w = 0.518371
    a = O.ts_rank(O.correlation(O.rank(F.high), O.rank(adv(F, 15)), 8.91644), 13.9333)
    b = O.rank(O.delta(F.close * w + F.low * (1 - w), 1.06157))
    return _lt(a, b) * -1


missing("a101_069", A, "((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344))^"
        "Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4.92416), 9.0615)) * -1)", IND)
missing("a101_070", A, "((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), "
        "adv50, 17.8256), 17.9171)) * -1)", IND)


@L("a101_071", "max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976), Ts_Rank(adv180, 12.0647), 18.0175), "
   "4.20501), 15.6948), Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662), 4.4388))",
   ("close", "volume", "low", "open", "vwap"), 229)
def a101_071(F):
    a = O.ts_rank(O.decay_linear(O.correlation(O.ts_rank(F.close, 3.43976), O.ts_rank(adv(F, 180), 12.0647),
                                               18.0175), 4.20501), 15.6948)
    b = O.ts_rank(O.decay_linear(O.rank((F.low + F.open) - (F.vwap + F.vwap)) ** 2, 16.4662), 4.4388)
    return np.fmax(a, b)


@L("a101_072", "(rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345), 10.1519)) / "
   "rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469), Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))",
   ("high", "low", "volume", "vwap"), 58)
def a101_072(F):
    a = O.rank(O.decay_linear(O.correlation((F.high + F.low) / 2, adv(F, 40), 8.93345), 10.1519))
    b = O.rank(O.decay_linear(O.correlation(O.ts_rank(F.vwap, 3.72469), O.ts_rank(F.volume, 18.5188), 6.86671),
                              2.95011))
    return a / b


@L("a101_073", "(max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)), Ts_Rank(decay_linear(((delta(((open * "
   "0.147155) + (low * (1 - 0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) * -1), 3.33829), "
   "16.7411)) * -1)", ("vwap", "open", "low"), 23)
def a101_073(F):
    w = 0.147155
    p = F.open * w + F.low * (1 - w)
    a = O.rank(O.decay_linear(O.delta(F.vwap, 4.72775), 2.91864))
    b = O.ts_rank(O.decay_linear(O.delta(p, 2.03608) / p * -1, 3.33829), 16.7411)
    return np.fmax(a, b) * -1


@L("a101_074", "((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) < rank(correlation(rank(((high * 0.0261661) + "
   "(vwap * (1 - 0.0261661)))), rank(volume), 11.4791))) * -1)", ("close", "volume", "high", "vwap"), 82)
def a101_074(F):
    w = 0.0261661
    a = O.rank(O.correlation(F.close, O.ts_sum(adv(F, 30), 37.4843), 15.1365))
    b = O.rank(O.correlation(O.rank(F.high * w + F.vwap * (1 - w)), O.rank(F.volume), 11.4791))
    return _lt(a, b) * -1


@L("a101_075", "(rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low), rank(adv50), 12.4413)))",
   ("vwap", "volume", "low"), 62)
def a101_075(F):
    return _lt(O.rank(O.correlation(F.vwap, F.volume, 4.24304)),
               O.rank(O.correlation(O.rank(F.low), O.rank(adv(F, 50)), 12.4413)))


missing("a101_076", A, "(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)), Ts_Rank(decay_linear(Ts_Rank("
        "correlation(IndNeutralize(low, IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)", IND)


@L("a101_077", "min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)), 20.0451)), "
   "rank(decay_linear(correlation(((high + low) / 2), adv40, 3.1614), 5.64125)))",
   ("high", "low", "vwap", "volume"), 48)
def a101_077(F):
    mid = (F.high + F.low) / 2
    a = O.rank(O.decay_linear((mid + F.high) - (F.vwap + F.high), 20.0451))
    b = O.rank(O.decay_linear(O.correlation(mid, adv(F, 40), 3.1614), 5.64125))
    return np.fmin(a, b)


@L("a101_078", "(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19.7428), sum(adv40, 19.7428), "
   "6.83313))^rank(correlation(rank(vwap), rank(volume), 5.77492)))", ("low", "vwap", "volume"), 65)
def a101_078(F):
    w = 0.352233
    a = O.rank(O.correlation(O.ts_sum(F.low * w + F.vwap * (1 - w), 19.7428), O.ts_sum(adv(F, 40), 19.7428),
                             6.83313))
    return a ** O.rank(O.correlation(O.rank(F.vwap), O.rank(F.volume), 5.77492))


missing("a101_079", A, "(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), "
        "1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973), Ts_Rank(adv150, 9.18637), 14.6644)))", IND)
missing("a101_080", A, "((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), "
        "IndClass.industry), 4.04545)))^Ts_Rank(correlation(high, adv10, 5.11456), 5.53756)) * -1)", IND)


@L("a101_081", "((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054), 8.47743))^4)), 14.9655))) < "
   "rank(correlation(rank(vwap), rank(volume), 5.07914))) * -1)", ("vwap", "volume"), 81)
def a101_081(F):
    x = O.rank(O.rank(O.correlation(F.vwap, O.ts_sum(adv(F, 10), 49.6054), 8.47743)) ** 4)
    a = O.rank(O.log(O.ts_product(x, 14.9655)))
    b = O.rank(O.correlation(O.rank(F.vwap), O.rank(F.volume), 5.07914))
    return _lt(a, b) * -1


missing("a101_082", A, "(min(rank(decay_linear(delta(open, 1.46063), 14.8717)), Ts_Rank(decay_linear(correlation("
        "IndNeutralize(volume, IndClass.sector), ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), "
        "6.92131), 13.4283)) * -1)", IND)


@L("a101_083", "((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) / (((high - low) / "
   "(sum(close, 5) / 5)) / (vwap - close)))", ("high", "low", "close", "volume", "vwap"), 7)
def a101_083(F):
    x = (F.high - F.low) / (O.ts_sum(F.close, 5) / 5)
    return O.rank(O.delay(x, 2)) * O.rank(O.rank(F.volume)) / (x / (F.vwap - F.close))


@L("a101_084", "SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127), delta(close, 4.96796))",
   ("vwap", "close"), 36)
def a101_084(F):
    x = O.ts_rank(F.vwap - O.ts_max(F.vwap, 15.3217), 20.7127)
    return np.sign(x) * np.abs(x) ** O.delta(F.close, 4.96796)


@L("a101_085", "(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9.61331))^"
   "rank(correlation(Ts_Rank(((high + low) / 2), 3.70596), Ts_Rank(volume, 10.1595), 7.11408)))",
   ("high", "close", "volume", "low"), 39)
def a101_085(F):
    w = 0.876703
    a = O.rank(O.correlation(F.high * w + F.close * (1 - w), adv(F, 30), 9.61331))
    b = O.rank(O.correlation(O.ts_rank((F.high + F.low) / 2, 3.70596), O.ts_rank(F.volume, 10.1595), 7.11408))
    return a ** b


@L("a101_086", "((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) < rank(((open + close) - "
   "(vwap + open)))) * -1)", ("close", "volume", "open", "vwap"), 60)
def a101_086(F):
    a = O.ts_rank(O.correlation(F.close, O.ts_sum(adv(F, 20), 14.7444), 6.00049), 20.4195)
    b = O.rank((F.open + F.close) - (F.vwap + F.open))
    return _lt(a, b) * -1


missing("a101_087", A, "(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1.91233), "
        "2.65461)), Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13.4132)), "
        "4.89768), 14.4535)) * -1)", IND)


@L("a101_088", "min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8.06882)), "
   "Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))",
   ("open", "low", "high", "close", "volume"), 96)
def a101_088(F):
    a = O.rank(O.decay_linear((O.rank(F.open) + O.rank(F.low)) - (O.rank(F.high) + O.rank(F.close)), 8.06882))
    b = O.ts_rank(O.decay_linear(O.correlation(O.ts_rank(F.close, 8.44728), O.ts_rank(adv(F, 60), 20.6966),
                                               8.01266), 6.65053), 2.61957)
    return np.fmin(a, b)


missing("a101_089", A, "(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, "
        "6.94279), 5.51607), 3.79744) - Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), "
        "3.48158), 10.1466), 15.3012))", IND)
missing("a101_090", A, "((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(IndNeutralize(adv40, "
        "IndClass.subindustry), low, 5.38375), 3.21856)) * -1)", IND)
missing("a101_091", A, "((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), "
        "volume, 9.74928), 16.398), 3.83219), 4.8667) - rank(decay_linear(correlation(vwap, adv30, 4.01303), "
        "2.6809))) * -1)", IND)


@L("a101_092", "min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14.7221), 18.8683), "
   "Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7.58555), 6.94024), 6.80584))",
   ("high", "low", "close", "open", "volume"), 49)
def a101_092(F):
    a = O.ts_rank(O.decay_linear(_lt((F.high + F.low) / 2 + F.close, F.low + F.open), 14.7221), 18.8683)
    b = O.ts_rank(O.decay_linear(O.correlation(O.rank(F.low), O.rank(adv(F, 30)), 7.58555), 6.94024), 6.80584)
    return np.fmin(a, b)


missing("a101_093", A, "(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193), "
        "19.848), 7.54455) / rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2.77377), "
        "16.2664)))", IND)


@L("a101_094", "((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(Ts_Rank(vwap, 19.6462), "
   "Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) * -1)", ("vwap", "volume"), 84)
def a101_094(F):
    a = O.rank(F.vwap - O.ts_min(F.vwap, 11.5783))
    b = O.ts_rank(O.correlation(O.ts_rank(F.vwap, 19.6462), O.ts_rank(adv(F, 60), 4.02992), 18.0926), 2.70756)
    return a ** b * -1


@L("a101_095", "(rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19.1351), "
   "sum(adv40, 19.1351), 12.8742))^5), 11.7584))", ("open", "high", "low", "volume"), 82)
def a101_095(F):
    a = O.rank(F.open - O.ts_min(F.open, 12.4105))
    c = O.rank(O.correlation(O.ts_sum((F.high + F.low) / 2, 19.1351), O.ts_sum(adv(F, 40), 19.1351), 12.8742))
    return _lt(a, O.ts_rank(c ** 5, 11.7584))


@L("a101_096", "(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3.83878), 4.16783), 8.38151), "
   "Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404), Ts_Rank(adv60, 4.13242), 3.65459), "
   "12.6556), 14.0365), 13.4143)) * -1)", ("vwap", "volume", "close"), 106)
def a101_096(F):
    a = O.ts_rank(O.decay_linear(O.correlation(O.rank(F.vwap), O.rank(F.volume), 3.83878), 4.16783), 8.38151)
    c = O.correlation(O.ts_rank(F.close, 7.45404), O.ts_rank(adv(F, 60), 4.13242), 3.65459)
    b = O.ts_rank(O.decay_linear(O.ts_argmax(c, 12.6556), 14.0365), 13.4143)
    return np.fmax(a, b) * -1


missing("a101_097", A, "((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), "
        "IndClass.industry), 3.3705), 20.4523)) - Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871), "
        "Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)", IND)


@L("a101_098", "(rank(decay_linear(correlation(vwap, sum(adv5, 26.4719), 4.58418), 7.18088)) - "
   "rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))",
   ("vwap", "volume", "open"), 57)
def a101_098(F):
    a = O.rank(O.decay_linear(O.correlation(F.vwap, O.ts_sum(adv(F, 5), 26.4719), 4.58418), 7.18088))
    c = O.correlation(O.rank(F.open), O.rank(adv(F, 15)), 20.8187)
    b = O.rank(O.decay_linear(O.ts_rank(O.ts_argmin(c, 8.62571), 6.95668), 8.07206))
    return a - b


@L("a101_099", "((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60, 19.8975), 8.8136)) < "
   "rank(correlation(low, volume, 6.28259))) * -1)", ("high", "low", "volume"), 87)
def a101_099(F):
    a = O.rank(O.correlation(O.ts_sum((F.high + F.low) / 2, 19.8975), O.ts_sum(adv(F, 60), 19.8975), 8.8136))
    b = O.rank(O.correlation(F.low, F.volume, 6.28259))
    return _lt(a, b) * -1


missing("a101_100", A, "(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) / "
        "(high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) - scale(indneutralize(("
        "correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) * "
        "(volume / adv20))))", IND)


@L("a101_101", "((close - open) / ((high - low) + .001))", ("close", "open", "high", "low"), 1,
   note="+.001 按原文保留（原文针对美股价格量级；这里价格为后复权价）")
def a101_101(F):
    return (F.close - F.open) / ((F.high - F.low) + .001)
