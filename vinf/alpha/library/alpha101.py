# -*- coding: utf-8 -*-
"""Alpha101（Kakushadze 2016, "101 Formulaic Alphas"）。

口径（与 ops 一致）：rank = 横截面百分位；ts_rank = 窗口内百分位（0..1）；ts_argmax / ts_argmin = 1..d 的位置；
decay_linear 权重 d..1；窗口长度非整数时向下取整；adv{d} = ts_mean(volume, d)。
IndNeutralize 需要 PIT 行业网格：sw_l1 只有当前截面、不进 ALLOWED_INPUTS（D-C8-5），这类公式记“数据缺”。
"""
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
