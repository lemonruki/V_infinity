# -*- coding: utf-8 -*-
"""Alpha191（国泰君安《基于短周期价量特征的多因子选股体系》，2017）。

算子对照（与 ops 一致）：SMA(A,n,m) = sma_cn；MEAN = ts_mean；SUM = ts_sum；STD = ts_std；TSMAX / TSMIN = ts_max / ts_min；
COUNT(cond,n) = ts_count；SUMIF(A,n,cond) = ts_sum(where(cond, A, 0), n)；RANK = 横截面百分位；TSRANK = ts_rank；
DECAYLINEAR = decay_linear；WMA = wma；CORR = correlation；COVIANCE = covariance；REGBETA(A,SEQUENCE(n),n) = regbeta(A,n)；
HIGHDAY / LOWDAY = highday / lowday；PROD = ts_product；RET = close / delay(close) − 1；DELAY(A) 缺省 1 天。
MAX / MIN 两个参数时是逐元素（np.fmax / np.fmin；与常数比较时 NaN 照常传递）。原文里从 Alpha101 抄来的
MAX(A, n) / MIN(A, n)（n 是窗口长度）按 TSMAX / TSMIN 理解，逐条在 note 里写明。
比较（>、<、== 等）在任一边是 NaN 时结果为 NaN（where / ts_count 据此不取值），不当作“假”。
DTM = (OPEN<=DELAY(OPEN,1)?0:MAX((HIGH-OPEN),(OPEN-DELAY(OPEN,1))))；DBM = (OPEN>=DELAY(OPEN,1)?0:MAX((OPEN-LOW),(OPEN-DELAY(OPEN,1))))；
TR = MAX(MAX(HIGH-LOW,ABS(HIGH-DELAY(CLOSE,1))),ABS(LOW-DELAY(CLOSE,1)))；HD = HIGH-DELAY(HIGH,1)；LD = DELAY(LOW,1)-LOW。
基准指数（BANCHMARKINDEXOPEN / CLOSE）、MKT / SMB / HML 因子收益不在快照里，这类公式记“数据缺”。
lookback：嵌套窗口之和；递推 SMA 取 3×n；合成数据只有 320 行，超过 300 的按 300 记并在 note 里写明。
"""
import warnings

import numpy as np

from . import lib, missing, duplicate, mark_duplicate  # noqa: F401
from . import ops as O

A = "alpha191"
BENCH = "需要基准指数日行情（BANCHMARKINDEXOPEN / BANCHMARKINDEXCLOSE），快照里没有"
FF3 = "需要 MKT / SMB / HML 三因子日收益序列，快照里没有"
TSN = "原文 {0} 按 Alpha101 原意理解为 {1}（第二个参数是窗口长度，不是逐元素比较）"


def _a(num, formula, fields, lookback, note=""):
    """登记 a191_{num:03d}；计算时屏蔽 0/0、log(0) 等的 RuntimeWarning（非有限值由 Feature.compute 改成 NaN）。"""
    name = f"a191_{num:03d}"

    def deco(fn):
        def run(F, _fn=fn):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return _fn(F)
        run.__name__ = name
        lib(name, A, formula, fields, lookback, note=note)(run)
        return fn
    return deco


def _miss(num, formula, why):
    missing(f"a191_{num:03d}", A, formula, why)


def _dup(num, formula, dup_of, why):
    duplicate(f"a191_{num:03d}", A, formula, dup_of, why)


# ---------------- 小工具（全部逐元素或只回看） ----------------

def _f(x):
    return np.asarray(x, dtype=float)


def _nan_of(*xs):
    m = False
    for x in xs:
        if not np.isscalar(x):
            m = m | np.isnan(_f(x))
    return m


def _cmp(a, b, op):
    out = op(_f(a), _f(b)).astype(float)
    return np.where(_nan_of(a, b), np.nan, out)


def GT(a, b):
    return _cmp(a, b, np.greater)


def GE(a, b):
    return _cmp(a, b, np.greater_equal)


def LT(a, b):
    return _cmp(a, b, np.less)


def LE(a, b):
    return _cmp(a, b, np.less_equal)


def EQ(a, b):
    return _cmp(a, b, np.equal)


def AND(a, b):
    return np.where(np.isnan(a) | np.isnan(b), np.nan, ((a > 0) & (b > 0)).astype(float))


def OR(a, b):
    return np.where(np.isnan(a) | np.isnan(b), np.nan, ((a > 0) | (b > 0)).astype(float))


def MAX(a, b):
    """逐元素 MAX：两个序列用 np.fmax；与常数比较时序列的 NaN 照常传递。"""
    if np.isscalar(a) or np.isscalar(b):
        return np.where(_nan_of(a, b), np.nan, np.fmax(_f(a), _f(b)))
    return np.fmax(_f(a), _f(b))


def MIN(a, b):
    if np.isscalar(a) or np.isscalar(b):
        return np.where(_nan_of(a, b), np.nan, np.fmin(_f(a), _f(b)))
    return np.fmin(_f(a), _f(b))


def SUMIF(x, n, cond):
    return O.ts_sum(O.where(cond, x, 0.0), n)


def D(x, d=1):
    return O.delay(x, d)


def SMA(x, n, m):
    return O.sma_cn(x, n, m)


def DTM(F):
    o, po = F.open, D(F.open)
    return O.where(LE(o, po), 0.0, MAX(F.high - o, o - po))


def DBM(F):
    o, po = F.open, D(F.open)
    return O.where(GE(o, po), 0.0, MAX(o - F.low, o - po))


def TR(F):
    pc = D(F.close)
    return MAX(MAX(F.high - F.low, np.abs(F.high - pc)), np.abs(F.low - pc))


def HD(F):
    return F.high - D(F.high)


def LD(F):
    return D(F.low) - F.low


def _rsv9(F):
    return (F.close - O.ts_min(F.low, 9)) / (O.ts_max(F.high, 9) - O.ts_min(F.low, 9)) * 100


def _sign3(F):
    c = F.close
    return O.sign(c - D(c, 1)) + O.sign(D(c, 1) - D(c, 2)) + O.sign(D(c, 2) - D(c, 3))


def _rs(x, n):
    """SUMAC 的 R/S：窗口内（最早一天起）对 x − MEAN(x,n)_t 累加，取累加和的极差 / STD(x,n)。窗口内有缺失则 NaN。"""
    x = _f(x)
    m = O.ts_mean(x, n)
    s = np.zeros_like(x)
    hi = np.full_like(x, -np.inf)
    lo = np.full_like(x, np.inf)
    for k in range(n - 1, -1, -1):                     # 最早一天（滞后 n-1）先加
        s = s + ((x if k == 0 else O.delay(x, k)) - m)
        hi = np.fmax(hi, s)
        lo = np.fmin(lo, s)
    return (hi - lo) / O.ts_std(x, n)


def _cum_up(F):
    """SELF 递推：上涨日乘 (1 + 当日收益)，否则不变；从数据第一行起、初值 1。只用到当天及以前。"""
    r = F.returns
    g = np.where(np.isnan(r), 1.0, np.where(r > 0, 1.0 + r, 1.0))
    out = np.exp(np.cumsum(np.log(g), axis=0))
    return np.where(np.isnan(F.close), np.nan, out)


def _a055_day(F):
    c, o, h, l = F.close, F.open, F.high, F.low
    pc, po, pl = D(c), D(o), D(l)
    A1, B1, C1, D1 = np.abs(h - pc), np.abs(l - pc), np.abs(h - pl), np.abs(pc - po)
    den = O.where(AND(GT(A1, B1), GT(A1, C1)), A1 + B1 / 2 + D1 / 4,
                  O.where(AND(GT(B1, C1), GT(B1, A1)), B1 + A1 / 2 + D1 / 4, C1 + D1 / 4))
    return 16 * (c - pc + (c - o) / 2 + pc - po) / den * MAX(A1, B1)


def _dmi(F):
    hd, ld, tr = HD(F), LD(F), TR(F)
    s_tr = O.ts_sum(tr, 14)
    x = O.ts_sum(O.where(AND(GT(ld, 0), GT(ld, hd)), ld, 0.0), 14) * 100 / s_tr
    y = O.ts_sum(O.where(AND(GT(hd, 0), GT(hd, ld)), hd, 0.0), 14) * 100 / s_tr
    return O.ts_mean(np.abs(x - y) / (x + y) * 100, 6)


def _hl_parts(F):
    hl, phl = F.high + F.low, D(F.high) + D(F.low)
    m = MAX(np.abs(F.high - D(F.high)), np.abs(F.low - D(F.low)))
    dn = O.ts_sum(O.where(GE(hl, phl), 0.0, m), 12)          # (HIGH+LOW)>=前一日 ? 0 : …
    up = O.ts_sum(O.where(LE(hl, phl), 0.0, m), 12)          # (HIGH+LOW)<=前一日 ? 0 : …
    return up, dn


def _rsi(x, n):
    dx = x - D(x)
    return SMA(MAX(dx, 0), n, 1) / SMA(np.abs(dx), n, 1) * 100


# ---------------- 001–050 ----------------

@_a(1, "(-1 * CORR(RANK(DELTA(LOG(VOLUME), 1)), RANK(((CLOSE - OPEN) / OPEN)), 6))",
    ("volume", "close", "open"), 7, note="与 a101_002 相近（那里是 DELTA(LOG(VOLUME), 2)），不等价")
def a191_001(F):
    return -1 * O.correlation(O.rank(O.delta(O.log(F.volume), 1)), O.rank((F.close - F.open) / F.open), 6)


@_a(2, "(-1 * DELTA((((CLOSE - LOW) - (HIGH - CLOSE)) / (HIGH - LOW)), 1))", ("close", "low", "high"), 1)
def a191_002(F):
    return -1 * O.delta(((F.close - F.low) - (F.high - F.close)) / (F.high - F.low), 1)


def _a003(F, n):
    c, pc = F.close, D(F.close)
    x = O.where(EQ(c, pc), 0.0, c - O.where(GT(c, pc), MIN(F.low, pc), MAX(F.high, pc)))
    return O.ts_sum(x, n)


@_a(3, "SUM((CLOSE=DELAY(CLOSE,1)?0:CLOSE-(CLOSE>DELAY(CLOSE,1)?MIN(LOW,DELAY(CLOSE,1)):MAX(HIGH,DELAY(CLOSE,1)))),6)",
    ("close", "low", "high"), 7)
def a191_003(F):
    return _a003(F, 6)


@_a(4, "((((SUM(CLOSE, 8) / 8) + STD(CLOSE, 8)) < (SUM(CLOSE, 2) / 2)) ? (-1 * 1) : (((SUM(CLOSE, 2) / 2) < "
       "((SUM(CLOSE, 8) / 8) - STD(CLOSE, 8))) ? 1 : (((1 < (VOLUME / MEAN(VOLUME,20))) || ((VOLUME / "
       "MEAN(VOLUME,20)) == 1)) ? 1 : (-1 * 1))))", ("close", "volume"), 20)
def a191_004(F):
    c = F.close
    m8, s8, m2 = O.ts_sum(c, 8) / 8, O.ts_std(c, 8), O.ts_sum(c, 2) / 2
    vr = F.volume / O.ts_mean(F.volume, 20)
    return O.where(LT(m8 + s8, m2), -1.0, O.where(LT(m2, m8 - s8), 1.0, O.where(GE(vr, 1.0), 1.0, -1.0)))


@_a(5, "(-1 * TSMAX(CORR(TSRANK(VOLUME, 5), TSRANK(HIGH, 5), 5), 3))", ("volume", "high"), 13)
def a191_005(F):
    return -1 * O.ts_max(O.correlation(O.ts_rank(F.volume, 5), O.ts_rank(F.high, 5), 5), 3)


@_a(6, "(RANK(SIGN(DELTA((((OPEN * 0.85) + (HIGH * 0.15))), 4)))* -1)", ("open", "high"), 4)
def a191_006(F):
    return O.rank(O.sign(O.delta(F.open * 0.85 + F.high * 0.15, 4))) * -1


@_a(7, "((RANK(MAX((VWAP - CLOSE), 3)) + RANK(MIN((VWAP - CLOSE), 3))) * RANK(DELTA(VOLUME, 3)))",
    ("vwap", "close", "volume"), 3, note=TSN.format("MAX/MIN(x, 3)", "TSMAX/TSMIN"))
def a191_007(F):
    x = F.vwap - F.close
    return (O.rank(O.ts_max(x, 3)) + O.rank(O.ts_min(x, 3))) * O.rank(O.delta(F.volume, 3))


@_a(8, "RANK(DELTA(((((HIGH + LOW) / 2) * 0.2) + (VWAP * 0.8)), 4) * -1)", ("high", "low", "vwap"), 4)
def a191_008(F):
    return O.rank(O.delta((F.high + F.low) / 2 * 0.2 + F.vwap * 0.8, 4) * -1)


def _a009(F, n):
    h, l = F.high, F.low
    return SMA(((h + l) / 2 - (D(h) + D(l)) / 2) * (h - l) / F.volume, n, 2)


@_a(9, "SMA(((HIGH+LOW)/2-(DELAY(HIGH,1)+DELAY(LOW,1))/2)*(HIGH-LOW)/VOLUME,7,2)", ("high", "low", "volume"), 22)
def a191_009(F):
    return _a009(F, 7)


@_a(10, "(RANK(MAX(((RET < 0) ? STD(RET, 20) : CLOSE)^2),5))", ("returns", "close"), 25,
    note="原文括号不配；按 RANK(TSMAX(((RET<0)?STD(RET,20):CLOSE)^2, 5)) 理解（MAX(x,5) 取 TSMAX）")
def a191_010(F):
    x = O.where(LT(F.returns, 0), O.ts_std(F.returns, 20), F.close)
    return O.rank(O.ts_max(x ** 2, 5))


@_a(11, "SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,6)", ("close", "low", "high", "volume"), 6)
def a191_011(F):
    return O.ts_sum(((F.close - F.low) - (F.high - F.close)) / (F.high - F.low) * F.volume, 6)


@_a(12, "(RANK((OPEN - (SUM(VWAP, 10) / 10)))) * (-1 * (RANK(ABS((CLOSE - VWAP)))))", ("open", "vwap", "close"), 10,
    note="与 a101_005 接近（那里是 ABS(RANK(CLOSE-VWAP))，这里是 RANK(ABS(CLOSE-VWAP))），不等价")
def a191_012(F):
    return O.rank(F.open - O.ts_sum(F.vwap, 10) / 10) * (-1 * O.rank(np.abs(F.close - F.vwap)))


@_a(13, "(((HIGH * LOW)^0.5) - VWAP)", ("high", "low", "vwap"), 0)
def a191_013(F):
    return (F.high * F.low) ** 0.5 - F.vwap


@_a(14, "CLOSE-DELAY(CLOSE,5)", ("close",), 5)
def a191_014(F):
    return F.close - D(F.close, 5)


@_a(15, "OPEN/DELAY(CLOSE,1)-1", ("open", "close"), 1)
def a191_015(F):
    return F.open / D(F.close) - 1


@_a(16, "(-1 * TSMAX(RANK(CORR(RANK(VOLUME), RANK(VWAP), 5)), 5))", ("volume", "vwap"), 10)
def a191_016(F):
    return -1 * O.ts_max(O.rank(O.correlation(O.rank(F.volume), O.rank(F.vwap), 5)), 5)


@_a(17, "RANK((VWAP - MAX(VWAP, 15)))^DELTA(CLOSE, 5)", ("vwap", "close"), 15,
    note=TSN.format("MAX(VWAP, 15)", "TSMAX(VWAP, 15)"))
def a191_017(F):
    return O.rank(F.vwap - O.ts_max(F.vwap, 15)) ** O.delta(F.close, 5)


_dup(18, "CLOSE/DELAY(CLOSE,5)", "mom_5", "CLOSE/DELAY(CLOSE,5) = mom_5 + 1（后复权收盘价），截面排序完全相同")


@_a(19, "(CLOSE<DELAY(CLOSE,5)?(CLOSE-DELAY(CLOSE,5))/DELAY(CLOSE,5):(CLOSE=DELAY(CLOSE,5)?0:(CLOSE-DELAY(CLOSE,5))/CLOSE))",
    ("close",), 5)
def a191_019(F):
    c, p = F.close, D(F.close, 5)
    return O.where(LT(c, p), (c - p) / p, O.where(EQ(c, p), 0.0, (c - p) / c))


@_a(20, "(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*100", ("close",), 6)
def a191_020(F):
    p = D(F.close, 6)
    return (F.close - p) / p * 100


@_a(21, "REGBETA(MEAN(CLOSE,6),SEQUENCE(6))", ("close",), 11)
def a191_021(F):
    return O.regbeta(O.ts_mean(F.close, 6), 6)


@_a(22, "SMA(((CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6)-DELAY((CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6),3)),12,1)", ("close",), 45)
def a191_022(F):
    m = O.ts_mean(F.close, 6)
    x = (F.close - m) / m
    return SMA(x - D(x, 3), 12, 1)


def _std_up(F):
    c = F.close
    s = O.ts_std(c, 20)
    up = SMA(O.where(GT(c, D(c)), s, 0.0), 20, 1)
    dn = SMA(O.where(LE(c, D(c)), s, 0.0), 20, 1)
    return up, dn


@_a(23, "SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)/(SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)"
        "+SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1))*100", ("close",), 80)
def a191_023(F):
    up, dn = _std_up(F)
    return up / (up + dn) * 100


@_a(24, "SMA(CLOSE-DELAY(CLOSE,5),5,1)", ("close",), 20)
def a191_024(F):
    return SMA(F.close - D(F.close, 5), 5, 1)


@_a(25, "((-1 * RANK((DELTA(CLOSE, 7) * (1 - RANK(DECAYLINEAR((VOLUME / MEAN(VOLUME,20)), 9)))))) * "
        "(1 + RANK(SUM(RET, 250))))", ("close", "volume", "returns"), 251)
def a191_025(F):
    a = -1 * O.rank(O.delta(F.close, 7) * (1 - O.rank(O.decay_linear(F.volume / O.ts_mean(F.volume, 20), 9))))
    return a * (1 + O.rank(O.ts_sum(F.returns, 250)))


@_a(26, "((((SUM(CLOSE, 7) / 7) - CLOSE)) + ((CORR(VWAP, DELAY(CLOSE, 5), 230))))", ("close", "vwap"), 235)
def a191_026(F):
    return (O.ts_sum(F.close, 7) / 7 - F.close) + O.correlation(F.vwap, D(F.close, 5), 230)


@_a(27, "WMA((CLOSE-DELAY(CLOSE,3))/DELAY(CLOSE,3)*100+(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*100,12)", ("close",), 18)
def a191_027(F):
    c = F.close
    return O.wma((c - D(c, 3)) / D(c, 3) * 100 + (c - D(c, 6)) / D(c, 6) * 100, 12)


@_a(28, "3*SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1)-2*SMA(SMA((CLOSE-TSMIN(LOW,9))/"
        "(MAX(HIGH,9)-TSMAX(LOW,9))*100,3,1),3,1)", ("close", "low", "high"), 27,
    note="笔误修正：第二项分母 MAX(HIGH,9)-TSMAX(LOW,9) 按 KDJ 的 J 线改为 TSMAX(HIGH,9)-TSMIN(LOW,9)")
def a191_028(F):
    k = SMA(_rsv9(F), 3, 1)
    return 3 * k - 2 * SMA(k, 3, 1)


@_a(29, "(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*VOLUME", ("close", "volume"), 6)
def a191_029(F):
    p = D(F.close, 6)
    return (F.close - p) / p * F.volume


_miss(30, "WMA((REGRESI(CLOSE/DELAY(CLOSE)-1,MKT,SMB,HML,60))^2,20)", FF3)


@_a(31, "(CLOSE-MEAN(CLOSE,12))/MEAN(CLOSE,12)*100", ("close",), 12)
def a191_031(F):
    m = O.ts_mean(F.close, 12)
    return (F.close - m) / m * 100


@_a(32, "(-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))", ("high", "volume"), 6)
def a191_032(F):
    return -1 * O.ts_sum(O.rank(O.correlation(O.rank(F.high), O.rank(F.volume), 3)), 3)


@_a(33, "((((-1 * TSMIN(LOW, 5)) + DELAY(TSMIN(LOW, 5), 5)) * RANK(((SUM(RET, 240) - SUM(RET, 20)) / 220))) * "
        "TSRANK(VOLUME, 5))", ("low", "returns", "volume"), 241)
def a191_033(F):
    m = O.ts_min(F.low, 5)
    return ((-1 * m + D(m, 5)) * O.rank((O.ts_sum(F.returns, 240) - O.ts_sum(F.returns, 20)) / 220)) \
        * O.ts_rank(F.volume, 5)


_dup(34, "MEAN(CLOSE,12)/CLOSE", "a191_031",
     "a191_031 = 100 × (CLOSE/MEAN(CLOSE,12) − 1) = 100 × (1/本式 − 1)，本式为正，截面排序完全相反")


@_a(35, "(MIN(RANK(DECAYLINEAR(DELTA(OPEN, 1), 15)), RANK(DECAYLINEAR(CORR((VOLUME), ((OPEN * 0.65) + "
        "(OPEN *0.35)), 17),7))) * -1)", ("open", "volume"), 24,
    note="(OPEN*0.65)+(OPEN*0.35) 照原文就是 OPEN")
def a191_035(F):
    a = O.rank(O.decay_linear(O.delta(F.open, 1), 15))
    b = O.rank(O.decay_linear(O.correlation(F.volume, F.open * 0.65 + F.open * 0.35, 17), 7))
    return MIN(a, b) * -1


@_a(36, "RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP)), 6), 2)", ("volume", "vwap"), 8,
    note="笔误修正：括号错位，按 RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2)) 实现")
def a191_036(F):
    return O.rank(O.ts_sum(O.correlation(O.rank(F.volume), O.rank(F.vwap), 6), 2))


@_a(37, "(-1 * RANK(((SUM(OPEN, 5) * SUM(RET, 5)) - DELAY((SUM(OPEN, 5) * SUM(RET, 5)), 10))))",
    ("open", "returns"), 15)
def a191_037(F):
    x = O.ts_sum(F.open, 5) * O.ts_sum(F.returns, 5)
    return -1 * O.rank(x - D(x, 10))


@_a(38, "(((SUM(HIGH, 20) / 20) < HIGH) ? (-1 * DELTA(HIGH, 2)) : 0)", ("high",), 20)
def a191_038(F):
    return O.where(LT(O.ts_sum(F.high, 20) / 20, F.high), -1 * O.delta(F.high, 2), 0.0)


@_a(39, "((RANK(DECAYLINEAR(DELTA((CLOSE), 2),8)) - RANK(DECAYLINEAR(CORR(((VWAP * 0.3) + (OPEN * 0.7)), "
        "SUM(MEAN(VOLUME,180), 37), 14), 12))) * -1)", ("close", "vwap", "open", "volume"), 243)
def a191_039(F):
    a = O.rank(O.decay_linear(O.delta(F.close, 2), 8))
    b = O.rank(O.decay_linear(O.correlation(F.vwap * 0.3 + F.open * 0.7,
                                            O.ts_sum(O.ts_mean(F.volume, 180), 37), 14), 12))
    return (a - b) * -1


@_a(40, "SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:0),26)/SUM((CLOSE<=DELAY(CLOSE,1)?VOLUME:0),26)*100", ("close", "volume"), 27)
def a191_040(F):
    c, pc, v = F.close, D(F.close), F.volume
    return O.ts_sum(O.where(GT(c, pc), v, 0.0), 26) / O.ts_sum(O.where(LE(c, pc), v, 0.0), 26) * 100


@_a(41, "(RANK(MAX(DELTA((VWAP), 3), 5))* -1)", ("vwap",), 8, note=TSN.format("MAX(x, 5)", "TSMAX(x, 5)"))
def a191_041(F):
    return O.rank(O.ts_max(O.delta(F.vwap, 3), 5)) * -1


@_a(42, "((-1 * RANK(STD(HIGH, 10))) * CORR(HIGH, VOLUME, 10))", ("high", "volume"), 10)
def a191_042(F):
    return (-1 * O.rank(O.ts_std(F.high, 10))) * O.correlation(F.high, F.volume, 10)


def _obv(F, n):
    c, pc, v = F.close, D(F.close), F.volume
    return O.ts_sum(O.where(GT(c, pc), v, O.where(LT(c, pc), -v, 0.0)), n)


@_a(43, "SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),6)", ("close", "volume"), 7)
def a191_043(F):
    return _obv(F, 6)


@_a(44, "(TSRANK(DECAYLINEAR(CORR(((LOW )), MEAN(VOLUME,10), 7), 6),4) + TSRANK(DECAYLINEAR(DELTA((VWAP), 3), 10), 15))",
    ("low", "volume", "vwap"), 28)
def a191_044(F):
    a = O.ts_rank(O.decay_linear(O.correlation(F.low, O.ts_mean(F.volume, 10), 7), 6), 4)
    b = O.ts_rank(O.decay_linear(O.delta(F.vwap, 3), 10), 15)
    return a + b


@_a(45, "(RANK(DELTA((((CLOSE * 0.6) + (OPEN *0.4))), 1)) * RANK(CORR(VWAP, MEAN(VOLUME,150), 15)))",
    ("close", "open", "vwap", "volume"), 165)
def a191_045(F):
    return O.rank(O.delta(F.close * 0.6 + F.open * 0.4, 1)) * O.rank(O.correlation(F.vwap, O.ts_mean(F.volume, 150), 15))


def _bbi(c):
    return O.ts_mean(c, 3) + O.ts_mean(c, 6) + O.ts_mean(c, 12) + O.ts_mean(c, 24)


@_a(46, "(MEAN(CLOSE,3)+MEAN(CLOSE,6)+MEAN(CLOSE,12)+MEAN(CLOSE,24))/(4*CLOSE)", ("close",), 24)
def a191_046(F):
    return _bbi(F.close) / (4 * F.close)


def _wr(F, n):
    hh, ll = O.ts_max(F.high, 6), O.ts_min(F.low, 6)
    return SMA((hh - F.close) / (hh - ll) * 100, n, 1)


@_a(47, "SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,9,1)", ("high", "close", "low"), 33)
def a191_047(F):
    return _wr(F, 9)


@_a(48, "(-1*((RANK(((SIGN((CLOSE - DELAY(CLOSE, 1))) + SIGN((DELAY(CLOSE, 1) - DELAY(CLOSE, 2)))) + "
        "SIGN((DELAY(CLOSE, 2) - DELAY(CLOSE, 3)))))) * SUM(VOLUME, 5)) / SUM(VOLUME, 20))", ("close", "volume"), 20)
def a191_048(F):
    return -1 * ((O.rank(_sign3(F)) * O.ts_sum(F.volume, 5)) / O.ts_sum(F.volume, 20))


@_a(49, "SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/"
        "(SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+"
        "SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))",
    ("high", "low"), 13)
def a191_049(F):
    up, dn = _hl_parts(F)
    return dn / (dn + up)


_dup(50, "SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/"
         "(SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+"
         "SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))-"
         "SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/"
         "(SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+"
         "SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))",
     "a191_049", "记 a191_049 = dn/(dn+up)，本式 = up/(up+dn) − dn/(dn+up) = 1 − 2 × a191_049，截面排序完全相反")


_dup(51, "SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/"
         "(SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+"
         "SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))",
     "a191_049", "本式 = up/(up+dn) = 1 − a191_049（分母相同），截面排序完全相反")


@_a(52, "SUM(MAX(0,HIGH-DELAY((HIGH+LOW+CLOSE)/3,1)),26)/SUM(MAX(0,DELAY((HIGH+LOW+CLOSE)/3,1)-LOW),26)*100",
    ("high", "low", "close"), 27)
def a191_052(F):
    tp = D((F.high + F.low + F.close) / 3)
    return O.ts_sum(MAX(0, F.high - tp), 26) / O.ts_sum(MAX(0, tp - F.low), 26) * 100


@_a(53, "COUNT(CLOSE>DELAY(CLOSE,1),12)/12*100", ("close",), 13)
def a191_053(F):
    return O.ts_count(GT(F.close, D(F.close)), 12) / 12 * 100


@_a(54, "(-1 * RANK((STD(ABS(CLOSE - OPEN)) + (CLOSE - OPEN)) + CORR(CLOSE, OPEN,10)))", ("close", "open"), 10,
    note="原文 STD 缺窗口，取 10（与同式 CORR 窗口一致）；Alpha101 #18 同式用 stddev(abs(close-open), 5)")
def a191_054(F):
    return -1 * O.rank((O.ts_std(np.abs(F.close - F.open), 10) + (F.close - F.open))
                       + O.correlation(F.close, F.open, 10))


# ---------------- 051–100 ----------------

_A055 = ("16*(CLOSE-DELAY(CLOSE,1)+(CLOSE-OPEN)/2+DELAY(CLOSE,1)-DELAY(OPEN,1))/((ABS(HIGH-DELAY(CLOSE,1))>ABS(LOW-DELAY(CLOSE,1)) "
         "& ABS(HIGH-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1))?ABS(HIGH-DELAY(CLOSE,1))+ABS(LOW-DELAY(CLOSE,1))/2+"
         "ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:(ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1)) & "
         "ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(CLOSE,1))?ABS(LOW-DELAY(CLOSE,1))+ABS(HIGH-DELAY(CLOSE,1))/2+"
         "ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:ABS(HIGH-DELAY(LOW,1))+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4)))*"
         "MAX(ABS(HIGH-DELAY(CLOSE,1)),ABS(LOW-DELAY(CLOSE,1)))")


@_a(55, f"SUM({_A055},20)", ("close", "open", "high", "low"), 21)
def a191_055(F):
    return O.ts_sum(_a055_day(F), 20)


@_a(56, "(RANK((OPEN - TSMIN(OPEN, 12))) < RANK((RANK(CORR(SUM(((HIGH + LOW) / 2), 19), SUM(MEAN(VOLUME,40), 19), 13))^5)))",
    ("open", "high", "low", "volume"), 72)
def a191_056(F):
    a = O.rank(F.open - O.ts_min(F.open, 12))
    b = O.rank(O.rank(O.correlation(O.ts_sum((F.high + F.low) / 2, 19),
                                    O.ts_sum(O.ts_mean(F.volume, 40), 19), 13)) ** 5)
    return LT(a, b)


@_a(57, "SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1)", ("close", "low", "high"), 18)
def a191_057(F):
    return SMA(_rsv9(F), 3, 1)


@_a(58, "COUNT(CLOSE>DELAY(CLOSE,1),20)/20*100", ("close",), 21)
def a191_058(F):
    return O.ts_count(GT(F.close, D(F.close)), 20) / 20 * 100


@_a(59, "SUM((CLOSE=DELAY(CLOSE,1)?0:CLOSE-(CLOSE>DELAY(CLOSE,1)?MIN(LOW,DELAY(CLOSE,1)):MAX(HIGH,DELAY(CLOSE,1)))),20)",
    ("close", "low", "high"), 21)
def a191_059(F):
    return _a003(F, 20)


@_a(60, "SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,20)", ("close", "low", "high", "volume"), 20)
def a191_060(F):
    return O.ts_sum(((F.close - F.low) - (F.high - F.close)) / (F.high - F.low) * F.volume, 20)


@_a(61, "(MAX(RANK(DECAYLINEAR(DELTA(VWAP, 1), 12)), RANK(DECAYLINEAR(RANK(CORR((LOW),MEAN(VOLUME,80), 8)), 17))) * -1)",
    ("vwap", "low", "volume"), 105)
def a191_061(F):
    a = O.rank(O.decay_linear(O.delta(F.vwap, 1), 12))
    b = O.rank(O.decay_linear(O.rank(O.correlation(F.low, O.ts_mean(F.volume, 80), 8)), 17))
    return MAX(a, b) * -1


@_a(62, "(-1 * CORR(HIGH, RANK(VOLUME), 5))", ("high", "volume"), 5)
def a191_062(F):
    return -1 * O.correlation(F.high, O.rank(F.volume), 5)


@_a(63, "SMA(MAX(CLOSE-DELAY(CLOSE,1),0),6,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),6,1)*100", ("close",), 19)
def a191_063(F):
    return _rsi(F.close, 6)


@_a(64, "(MAX(RANK(DECAYLINEAR(CORR(RANK(VWAP), RANK(VOLUME), 4), 4)), RANK(DECAYLINEAR(MAX(CORR(RANK(CLOSE), "
        "RANK(MEAN(VOLUME,60)), 4), 13), 14))) * -1)", ("vwap", "volume", "close"), 91,
    note=TSN.format("内层 MAX(CORR(...), 13)", "TSMAX(CORR(...), 13)") + "；外层 MAX 是两项逐元素")
def a191_064(F):
    a = O.rank(O.decay_linear(O.correlation(O.rank(F.vwap), O.rank(F.volume), 4), 4))
    b = O.rank(O.decay_linear(O.ts_max(O.correlation(O.rank(F.close), O.rank(O.ts_mean(F.volume, 60)), 4), 13), 14))
    return MAX(a, b) * -1


@_a(65, "MEAN(CLOSE,6)/CLOSE", ("close",), 6)
def a191_065(F):
    return O.ts_mean(F.close, 6) / F.close


_dup(66, "(CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6)*100", "a191_065",
     "本式 = 100 × (1/a191_065 − 1)，a191_065 为正，截面排序完全相反")


@_a(67, "SMA(MAX(CLOSE-DELAY(CLOSE,1),0),24,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),24,1)*100", ("close",), 73)
def a191_067(F):
    return _rsi(F.close, 24)


@_a(68, "SMA(((HIGH+LOW)/2-(DELAY(HIGH,1)+DELAY(LOW,1))/2)*(HIGH-LOW)/VOLUME,15,2)", ("high", "low", "volume"), 46)
def a191_068(F):
    return _a009(F, 15)


@_a(69, "(SUM(DTM,20)>SUM(DBM,20)?(SUM(DTM,20)-SUM(DBM,20))/SUM(DTM,20):(SUM(DTM,20)=SUM(DBM,20)?0:"
        "(SUM(DTM,20)-SUM(DBM,20))/SUM(DBM,20)))", ("open", "high", "low"), 21)
def a191_069(F):
    t, b = O.ts_sum(DTM(F), 20), O.ts_sum(DBM(F), 20)
    return O.where(GT(t, b), (t - b) / t, O.where(EQ(t, b), 0.0, (t - b) / b))


@_a(70, "STD(AMOUNT,6)", ("amount",), 6)
def a191_070(F):
    return O.ts_std(F.amount, 6)


@_a(71, "(CLOSE-MEAN(CLOSE,24))/MEAN(CLOSE,24)*100", ("close",), 24)
def a191_071(F):
    m = O.ts_mean(F.close, 24)
    return (F.close - m) / m * 100


@_a(72, "SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,15,1)", ("high", "close", "low"), 51)
def a191_072(F):
    return _wr(F, 15)


@_a(73, "((TSRANK(DECAYLINEAR(DECAYLINEAR(CORR((CLOSE), VOLUME, 10), 16), 4), 5) - RANK(DECAYLINEAR(CORR(VWAP, "
        "MEAN(VOLUME,30), 4),3))) * -1)", ("close", "volume", "vwap"), 35)
def a191_073(F):
    a = O.ts_rank(O.decay_linear(O.decay_linear(O.correlation(F.close, F.volume, 10), 16), 4), 5)
    b = O.rank(O.decay_linear(O.correlation(F.vwap, O.ts_mean(F.volume, 30), 4), 3))
    return (a - b) * -1


@_a(74, "(RANK(CORR(SUM(((LOW * 0.35) + (VWAP * 0.65)), 20), SUM(MEAN(VOLUME,40), 20), 7)) + "
        "RANK(CORR(RANK(VWAP), RANK(VOLUME), 6)))", ("low", "vwap", "volume"), 67)
def a191_074(F):
    a = O.rank(O.correlation(O.ts_sum(F.low * 0.35 + F.vwap * 0.65, 20), O.ts_sum(O.ts_mean(F.volume, 40), 20), 7))
    return a + O.rank(O.correlation(O.rank(F.vwap), O.rank(F.volume), 6))


_miss(75, "COUNT(CLOSE>OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50)/COUNT(BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50)",
      BENCH)


@_a(76, "STD(ABS((CLOSE/DELAY(CLOSE,1)-1))/VOLUME,20)/MEAN(ABS((CLOSE/DELAY(CLOSE,1)-1))/VOLUME,20)",
    ("close", "volume"), 21)
def a191_076(F):
    x = np.abs(F.close / D(F.close) - 1) / F.volume
    return O.ts_std(x, 20) / O.ts_mean(x, 20)


@_a(77, "MIN(RANK(DECAYLINEAR(((((HIGH + LOW) / 2) + HIGH) - (VWAP + HIGH)), 20)), RANK(DECAYLINEAR(CORR(((HIGH + "
        "LOW) / 2), MEAN(VOLUME,40), 3), 6)))", ("high", "low", "vwap", "volume"), 49)
def a191_077(F):
    mid = (F.high + F.low) / 2
    a = O.rank(O.decay_linear((mid + F.high) - (F.vwap + F.high), 20))
    b = O.rank(O.decay_linear(O.correlation(mid, O.ts_mean(F.volume, 40), 3), 6))
    return MIN(a, b)


@_a(78, "((HIGH+LOW+CLOSE)/3-MA((HIGH+LOW+CLOSE)/3,12))/(0.015*MEAN(ABS(CLOSE-MEAN((HIGH+LOW+CLOSE)/3,12)),12))",
    ("high", "low", "close"), 23, note="分母照原文用 ABS(CLOSE − MEAN(TP,12))（标准 CCI 用 TP），未改")
def a191_078(F):
    tp = (F.high + F.low + F.close) / 3
    m = O.ts_mean(tp, 12)
    return (tp - m) / (0.015 * O.ts_mean(np.abs(F.close - m), 12))


@_a(79, "SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100", ("close",), 37)
def a191_079(F):
    return _rsi(F.close, 12)


@_a(80, "(VOLUME-DELAY(VOLUME,5))/DELAY(VOLUME,5)*100", ("volume",), 5)
def a191_080(F):
    p = D(F.volume, 5)
    return (F.volume - p) / p * 100


@_a(81, "SMA(VOLUME,21,2)", ("volume",), 63)
def a191_081(F):
    return SMA(F.volume, 21, 2)


@_a(82, "SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,20,1)", ("high", "close", "low"), 66)
def a191_082(F):
    return _wr(F, 20)


@_a(83, "(-1 * RANK(COVIANCE(RANK(HIGH), RANK(VOLUME), 5)))", ("high", "volume"), 5)
def a191_083(F):
    return -1 * O.rank(O.covariance(O.rank(F.high), O.rank(F.volume), 5))


@_a(84, "SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),20)", ("close", "volume"), 21)
def a191_084(F):
    return _obv(F, 20)


@_a(85, "(TSRANK((VOLUME / MEAN(VOLUME,20)), 20) * TSRANK((-1 * DELTA(CLOSE, 7)), 8))", ("volume", "close"), 39)
def a191_085(F):
    return O.ts_rank(F.volume / O.ts_mean(F.volume, 20), 20) * O.ts_rank(-1 * O.delta(F.close, 7), 8)


@_a(86, "((0.25 < (((DELAY(CLOSE, 20) - DELAY(CLOSE, 10)) / 10) - ((DELAY(CLOSE, 10) - CLOSE) / 10))) ? (-1 * 1) : "
        "(((((DELAY(CLOSE, 20) - DELAY(CLOSE, 10)) / 10) - ((DELAY(CLOSE, 10) - CLOSE) / 10)) < 0) ? 1 : "
        "((-1 * 1) * (CLOSE - DELAY(CLOSE, 1)))))", ("close",), 20)
def a191_086(F):
    c = F.close
    x = (D(c, 20) - D(c, 10)) / 10 - (D(c, 10) - c) / 10
    return O.where(LT(0.25, x), -1.0, O.where(LT(x, 0), 1.0, -1 * (c - D(c))))


@_a(87, "((RANK(DECAYLINEAR(DELTA(VWAP, 4), 7)) + TSRANK(DECAYLINEAR(((((LOW * 0.9) + (LOW * 0.1)) - VWAP) / "
        "(OPEN - ((HIGH + LOW) / 2))), 11), 7)) * -1)", ("vwap", "low", "open", "high"), 18,
    note="(LOW*0.9)+(LOW*0.1) 照原文就是 LOW")
def a191_087(F):
    a = O.rank(O.decay_linear(O.delta(F.vwap, 4), 7))
    b = O.ts_rank(O.decay_linear(((F.low * 0.9 + F.low * 0.1) - F.vwap) / (F.open - (F.high + F.low) / 2), 11), 7)
    return (a + b) * -1


_dup(88, "(CLOSE-DELAY(CLOSE,20))/DELAY(CLOSE,20)*100", "mom_20",
     "本式 = 100 × mom_20（后复权收盘价 20 日收益），截面排序完全相同")


def _macd(x):
    dif = SMA(x, 13, 2) - SMA(x, 27, 2)
    return dif - SMA(dif, 10, 2)


@_a(89, "2*(SMA(CLOSE,13,2)-SMA(CLOSE,27,2)-SMA(SMA(CLOSE,13,2)-SMA(CLOSE,27,2),10,2))", ("close",), 111)
def a191_089(F):
    return 2 * _macd(F.close)


@_a(90, "(RANK(CORR(RANK(VWAP), RANK(VOLUME), 5)) * -1)", ("vwap", "volume"), 5)
def a191_090(F):
    return O.rank(O.correlation(O.rank(F.vwap), O.rank(F.volume), 5)) * -1


@_a(91, "((RANK((CLOSE - MAX(CLOSE, 5)))*RANK(CORR((MEAN(VOLUME,40)), LOW, 5))) * -1)", ("close", "volume", "low"), 45,
    note=TSN.format("MAX(CLOSE, 5)", "TSMAX(CLOSE, 5)"))
def a191_091(F):
    return (O.rank(F.close - O.ts_max(F.close, 5)) * O.rank(O.correlation(O.ts_mean(F.volume, 40), F.low, 5))) * -1


@_a(92, "(MAX(RANK(DECAYLINEAR(DELTA(((CLOSE * 0.35) + (VWAP *0.65)), 2), 3)), TSRANK(DECAYLINEAR(ABS(CORR((MEAN(VOLUME,180)), "
        "CLOSE, 13)), 5), 15)) * -1)", ("close", "vwap", "volume"), 213)
def a191_092(F):
    a = O.rank(O.decay_linear(O.delta(F.close * 0.35 + F.vwap * 0.65, 2), 3))
    b = O.ts_rank(O.decay_linear(np.abs(O.correlation(O.ts_mean(F.volume, 180), F.close, 13)), 5), 15)
    return MAX(a, b) * -1


@_a(93, "SUM((OPEN>=DELAY(OPEN,1)?0:MAX((OPEN-LOW),(OPEN-DELAY(OPEN,1)))),20)", ("open", "low"), 21)
def a191_093(F):
    return O.ts_sum(DBM(F), 20)


@_a(94, "SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),30)", ("close", "volume"), 31)
def a191_094(F):
    return _obv(F, 30)


@_a(95, "STD(AMOUNT,20)", ("amount",), 20)
def a191_095(F):
    return O.ts_std(F.amount, 20)


@_a(96, "SMA(SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1),3,1)", ("close", "low", "high"), 27)
def a191_096(F):
    return SMA(SMA(_rsv9(F), 3, 1), 3, 1)


@_a(97, "STD(VOLUME,10)", ("volume",), 10)
def a191_097(F):
    return O.ts_std(F.volume, 10)


@_a(98, "((((DELTA((SUM(CLOSE, 100) / 100), 100) / DELAY(CLOSE, 100)) < 0.05) || ((DELTA((SUM(CLOSE, 100) / 100), 100) / "
        "DELAY(CLOSE, 100)) == 0.05)) ? (-1 * (CLOSE - TSMIN(CLOSE, 100))) : (-1 * DELTA(CLOSE, 3)))", ("close",), 200)
def a191_098(F):
    c = F.close
    x = O.delta(O.ts_sum(c, 100) / 100, 100) / D(c, 100)
    return O.where(LE(x, 0.05), -1 * (c - O.ts_min(c, 100)), -1 * O.delta(c, 3))


@_a(99, "(-1 * RANK(COVIANCE(RANK(CLOSE), RANK(VOLUME), 5)))", ("close", "volume"), 5)
def a191_099(F):
    return -1 * O.rank(O.covariance(O.rank(F.close), O.rank(F.volume), 5))


@_a(100, "STD(VOLUME,20)", ("volume",), 20)
def a191_100(F):
    return O.ts_std(F.volume, 20)


# ---------------- 101–150 ----------------

@_a(101, "((RANK(CORR(CLOSE, SUM(MEAN(VOLUME,30), 37), 15)) < RANK(CORR(RANK(((HIGH * 0.1) + (VWAP * 0.9))), "
         "RANK(VOLUME), 11))) * -1)", ("close", "volume", "high", "vwap"), 82)
def a191_101(F):
    a = O.rank(O.correlation(F.close, O.ts_sum(O.ts_mean(F.volume, 30), 37), 15))
    b = O.rank(O.correlation(O.rank(F.high * 0.1 + F.vwap * 0.9), O.rank(F.volume), 11))
    return LT(a, b) * -1


@_a(102, "SMA(MAX(VOLUME-DELAY(VOLUME,1),0),6,1)/SMA(ABS(VOLUME-DELAY(VOLUME,1)),6,1)*100", ("volume",), 19)
def a191_102(F):
    return _rsi(F.volume, 6)


@_a(103, "((20-LOWDAY(LOW,20))/20)*100", ("low",), 20)
def a191_103(F):
    return (20 - O.lowday(F.low, 20)) / 20 * 100


@_a(104, "(-1 * (DELTA(CORR(HIGH, VOLUME, 5), 5) * RANK(STD(CLOSE, 20))))", ("high", "volume", "close"), 20)
def a191_104(F):
    return -1 * (O.delta(O.correlation(F.high, F.volume, 5), 5) * O.rank(O.ts_std(F.close, 20)))


_dup(105, "(-1 * CORR(RANK(OPEN), RANK(VOLUME), 10))", "a101_003",
     "与 a101_003（-1 * correlation(rank(open), rank(volume), 10)）逐字相同")


@_a(106, "CLOSE-DELAY(CLOSE,20)", ("close",), 20)
def a191_106(F):
    return F.close - D(F.close, 20)


@_a(107, "(((-1 * RANK((OPEN - DELAY(HIGH, 1)))) * RANK((OPEN - DELAY(CLOSE, 1)))) * RANK((OPEN - DELAY(LOW, 1))))",
    ("open", "high", "close", "low"), 1)
def a191_107(F):
    o = F.open
    return ((-1 * O.rank(o - D(F.high))) * O.rank(o - D(F.close))) * O.rank(o - D(F.low))


@_a(108, "((RANK((HIGH - MIN(HIGH, 2)))^RANK(CORR((VWAP), (MEAN(VOLUME,120)), 6))) * -1)", ("high", "vwap", "volume"), 126,
    note=TSN.format("MIN(HIGH, 2)", "TSMIN(HIGH, 2)"))
def a191_108(F):
    return (O.rank(F.high - O.ts_min(F.high, 2)) ** O.rank(O.correlation(F.vwap, O.ts_mean(F.volume, 120), 6))) * -1


@_a(109, "SMA(HIGH-LOW,10,2)/SMA(SMA(HIGH-LOW,10,2),10,2)", ("high", "low"), 60)
def a191_109(F):
    s = SMA(F.high - F.low, 10, 2)
    return s / SMA(s, 10, 2)


@_a(110, "SUM(MAX(0,HIGH-DELAY(CLOSE,1)),20)/SUM(MAX(0,DELAY(CLOSE,1)-LOW),20)*100", ("high", "close", "low"), 21)
def a191_110(F):
    pc = D(F.close)
    return O.ts_sum(MAX(0, F.high - pc), 20) / O.ts_sum(MAX(0, pc - F.low), 20) * 100


@_a(111, "SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),11,2)-SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),4,2)",
    ("volume", "close", "low", "high"), 33, note="VOL 即 VOLUME")
def a191_111(F):
    x = F.volume * ((F.close - F.low) - (F.high - F.close)) / (F.high - F.low)
    return SMA(x, 11, 2) - SMA(x, 4, 2)


@_a(112, "(SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)-SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12))/"
         "(SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)+SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12))*100",
    ("close",), 13)
def a191_112(F):
    d = F.close - D(F.close)
    u = O.ts_sum(O.where(GT(d, 0), d, 0.0), 12)
    w = O.ts_sum(O.where(LT(d, 0), np.abs(d), 0.0), 12)
    return (u - w) / (u + w) * 100


@_a(113, "(-1 * ((RANK((SUM(DELAY(CLOSE, 5), 20) / 20)) * CORR(CLOSE, VOLUME, 2)) * RANK(CORR(SUM(CLOSE, 5), SUM(CLOSE, 20), 2))))",
    ("close", "volume"), 25)
def a191_113(F):
    c = F.close
    return -1 * ((O.rank(O.ts_sum(D(c, 5), 20) / 20) * O.correlation(c, F.volume, 2))
                 * O.rank(O.correlation(O.ts_sum(c, 5), O.ts_sum(c, 20), 2)))


@_a(114, "((RANK(DELAY(((HIGH - LOW) / (SUM(CLOSE, 5) / 5)), 2)) * RANK(RANK(VOLUME))) / (((HIGH - LOW) / "
         "(SUM(CLOSE, 5) / 5)) / (VWAP - CLOSE)))", ("high", "low", "close", "volume", "vwap"), 7)
def a191_114(F):
    x = (F.high - F.low) / (O.ts_sum(F.close, 5) / 5)
    return (O.rank(D(x, 2)) * O.rank(O.rank(F.volume))) / (x / (F.vwap - F.close))


@_a(115, "(RANK(CORR(((HIGH * 0.9) + (CLOSE * 0.1)), MEAN(VOLUME,30), 10))^RANK(CORR(TSRANK(((HIGH + LOW) / 2), 4), "
         "TSRANK(VOLUME, 10), 7)))", ("high", "close", "volume", "low"), 40)
def a191_115(F):
    a = O.rank(O.correlation(F.high * 0.9 + F.close * 0.1, O.ts_mean(F.volume, 30), 10))
    b = O.rank(O.correlation(O.ts_rank((F.high + F.low) / 2, 4), O.ts_rank(F.volume, 10), 7))
    return a ** b


@_a(116, "REGBETA(CLOSE,SEQUENCE,20)", ("close",), 20)
def a191_116(F):
    return O.regbeta(F.close, 20)


@_a(117, "((TSRANK(VOLUME, 32) * (1 - TSRANK(((CLOSE + HIGH) - LOW), 16))) * (1 - TSRANK(RET, 32)))",
    ("volume", "close", "high", "low", "returns"), 33)
def a191_117(F):
    return (O.ts_rank(F.volume, 32) * (1 - O.ts_rank((F.close + F.high) - F.low, 16))) * (1 - O.ts_rank(F.returns, 32))


@_a(118, "SUM(HIGH-OPEN,20)/SUM(OPEN-LOW,20)*100", ("high", "open", "low"), 20)
def a191_118(F):
    return O.ts_sum(F.high - F.open, 20) / O.ts_sum(F.open - F.low, 20) * 100


@_a(119, "(RANK(DECAYLINEAR(CORR(VWAP, SUM(MEAN(VOLUME,5), 26), 5), 7)) - RANK(DECAYLINEAR(TSRANK(MIN(CORR(RANK(OPEN), "
         "RANK(MEAN(VOLUME,15)), 21), 9), 7), 8)))", ("vwap", "volume", "open"), 60,
    note=TSN.format("MIN(CORR(...), 9)", "TSMIN(CORR(...), 9)"))
def a191_119(F):
    a = O.rank(O.decay_linear(O.correlation(F.vwap, O.ts_sum(O.ts_mean(F.volume, 5), 26), 5), 7))
    b = O.rank(O.decay_linear(O.ts_rank(O.ts_min(O.correlation(O.rank(F.open), O.rank(O.ts_mean(F.volume, 15)), 21),
                                                 9), 7), 8))
    return a - b


@_a(120, "(RANK((VWAP - CLOSE)) / RANK((VWAP + CLOSE)))", ("vwap", "close"), 0)
def a191_120(F):
    return O.rank(F.vwap - F.close) / O.rank(F.vwap + F.close)


@_a(121, "((RANK((VWAP - MIN(VWAP, 12)))^TSRANK(CORR(TSRANK(VWAP, 20), TSRANK(MEAN(VOLUME,60), 2), 18), 3)) * -1)",
    ("vwap", "volume"), 83, note=TSN.format("MIN(VWAP, 12)", "TSMIN(VWAP, 12)"))
def a191_121(F):
    a = O.rank(F.vwap - O.ts_min(F.vwap, 12))
    b = O.ts_rank(O.correlation(O.ts_rank(F.vwap, 20), O.ts_rank(O.ts_mean(F.volume, 60), 2), 18), 3)
    return (a ** b) * -1


def _trix(c):
    return SMA(SMA(SMA(O.log(c), 13, 2), 13, 2), 13, 2)


@_a(122, "(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2)-DELAY(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2),1))/"
         "DELAY(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2),1)", ("close",), 118)
def a191_122(F):
    s = _trix(F.close)
    return (s - D(s)) / D(s)


@_a(123, "((RANK(CORR(SUM(((HIGH + LOW) / 2), 20), SUM(MEAN(VOLUME,60), 20), 9)) < RANK(CORR(LOW, VOLUME, 6))) * -1)",
    ("high", "low", "volume"), 89)
def a191_123(F):
    a = O.rank(O.correlation(O.ts_sum((F.high + F.low) / 2, 20), O.ts_sum(O.ts_mean(F.volume, 60), 20), 9))
    b = O.rank(O.correlation(F.low, F.volume, 6))
    return LT(a, b) * -1


@_a(124, "(CLOSE - VWAP) / DECAYLINEAR(RANK(TSMAX(CLOSE, 30)),2)", ("close", "vwap"), 31)
def a191_124(F):
    return (F.close - F.vwap) / O.decay_linear(O.rank(O.ts_max(F.close, 30)), 2)


@_a(125, "(RANK(DECAYLINEAR(CORR((VWAP), MEAN(VOLUME,80),17), 20)) / RANK(DECAYLINEAR(DELTA(((CLOSE * 0.5) + "
         "(VWAP * 0.5)), 3), 16)))", ("vwap", "volume", "close"), 117)
def a191_125(F):
    a = O.rank(O.decay_linear(O.correlation(F.vwap, O.ts_mean(F.volume, 80), 17), 20))
    b = O.rank(O.decay_linear(O.delta(F.close * 0.5 + F.vwap * 0.5, 3), 16))
    return a / b


@_a(126, "(CLOSE+HIGH+LOW)/3", ("close", "high", "low"), 0)
def a191_126(F):
    return (F.close + F.high + F.low) / 3


@_a(127, "(MEAN((100*(CLOSE-MAX(CLOSE,12))/(MAX(CLOSE,12)))^2))^(1/2)", ("close",), 23,
    note="笔误修正：外层 MEAN 缺窗口，取 12；MAX(CLOSE,12) 按 TSMAX(CLOSE,12) 理解（溃疡指数）")
def a191_127(F):
    m = O.ts_max(F.close, 12)
    return O.ts_mean((100 * (F.close - m) / m) ** 2, 12) ** 0.5


@_a(128, "100-(100/(1+SUM(((HIGH+LOW+CLOSE)/3>DELAY((HIGH+LOW+CLOSE)/3,1)?(HIGH+LOW+CLOSE)/3*VOLUME:0),14)/"
         "SUM(((HIGH+LOW+CLOSE)/3<DELAY((HIGH+LOW+CLOSE)/3,1)?(HIGH+LOW+CLOSE)/3*VOLUME:0),14)))",
    ("high", "low", "close", "volume"), 15)
def a191_128(F):
    tp = (F.high + F.low + F.close) / 3
    u = O.ts_sum(O.where(GT(tp, D(tp)), tp * F.volume, 0.0), 14)
    w = O.ts_sum(O.where(LT(tp, D(tp)), tp * F.volume, 0.0), 14)
    return 100 - 100 / (1 + u / w)


@_a(129, "SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12)", ("close",), 13)
def a191_129(F):
    d = F.close - D(F.close)
    return O.ts_sum(O.where(LT(d, 0), np.abs(d), 0.0), 12)


@_a(130, "(RANK(DECAYLINEAR(CORR(((HIGH + LOW) / 2), MEAN(VOLUME,40), 9), 10)) / RANK(DECAYLINEAR(CORR(RANK(VWAP), "
         "RANK(VOLUME), 7),3)))", ("high", "low", "volume", "vwap"), 59)
def a191_130(F):
    a = O.rank(O.decay_linear(O.correlation((F.high + F.low) / 2, O.ts_mean(F.volume, 40), 9), 10))
    b = O.rank(O.decay_linear(O.correlation(O.rank(F.vwap), O.rank(F.volume), 7), 3))
    return a / b


@_a(131, "(RANK(DELAT(VWAP, 1))^TSRANK(CORR(CLOSE,MEAN(VOLUME,50), 18), 18))", ("vwap", "close", "volume"), 86,
    note="笔误修正：DELAT → DELTA")
def a191_131(F):
    return O.rank(O.delta(F.vwap, 1)) ** O.ts_rank(O.correlation(F.close, O.ts_mean(F.volume, 50), 18), 18)


@_a(132, "MEAN(AMOUNT,20)", ("amount",), 20)
def a191_132(F):
    return O.ts_mean(F.amount, 20)


@_a(133, "((20-HIGHDAY(HIGH,20))/20)*100-((20-LOWDAY(LOW,20))/20)*100", ("high", "low"), 20)
def a191_133(F):
    return (20 - O.highday(F.high, 20)) / 20 * 100 - (20 - O.lowday(F.low, 20)) / 20 * 100


@_a(134, "(CLOSE-DELAY(CLOSE,12))/DELAY(CLOSE,12)*VOLUME", ("close", "volume"), 12)
def a191_134(F):
    p = D(F.close, 12)
    return (F.close - p) / p * F.volume


@_a(135, "SMA(DELAY(CLOSE/DELAY(CLOSE,20),1),20,1)", ("close",), 81)
def a191_135(F):
    return SMA(D(F.close / D(F.close, 20), 1), 20, 1)


@_a(136, "((-1 * RANK(DELTA(RET, 3))) * CORR(OPEN, VOLUME, 10))", ("returns", "open", "volume"), 11)
def a191_136(F):
    return (-1 * O.rank(O.delta(F.returns, 3))) * O.correlation(F.open, F.volume, 10)


@_a(137, _A055, ("close", "open", "high", "low"), 1)
def a191_137(F):
    return _a055_day(F)


@_a(138, "((RANK(DECAYLINEAR(DELTA((((LOW * 0.7) + (VWAP *0.3))), 3), 20)) - TSRANK(DECAYLINEAR(TSRANK(CORR(TSRANK(LOW, 8), "
         "TSRANK(MEAN(VOLUME,60), 17), 5), 19), 16), 7)) * -1)", ("low", "vwap", "volume"), 124)
def a191_138(F):
    a = O.rank(O.decay_linear(O.delta(F.low * 0.7 + F.vwap * 0.3, 3), 20))
    b = O.ts_rank(O.decay_linear(O.ts_rank(O.correlation(O.ts_rank(F.low, 8), O.ts_rank(O.ts_mean(F.volume, 60), 17), 5),
                                           19), 16), 7)
    return (a - b) * -1


@_a(139, "(-1 * CORR(OPEN, VOLUME, 10))", ("open", "volume"), 10)
def a191_139(F):
    return -1 * O.correlation(F.open, F.volume, 10)


@_a(140, "MIN(RANK(DECAYLINEAR(((RANK(OPEN) + RANK(LOW)) - (RANK(HIGH) + RANK(CLOSE))), 8)), TSRANK(DECAYLINEAR(CORR(TSRANK(CLOSE, 8), "
         "TSRANK(MEAN(VOLUME,60), 20), 8), 7), 3))", ("open", "low", "high", "close", "volume"), 98)
def a191_140(F):
    a = O.rank(O.decay_linear((O.rank(F.open) + O.rank(F.low)) - (O.rank(F.high) + O.rank(F.close)), 8))
    b = O.ts_rank(O.decay_linear(O.correlation(O.ts_rank(F.close, 8), O.ts_rank(O.ts_mean(F.volume, 60), 20), 8), 7), 3)
    return MIN(a, b)


@_a(141, "(RANK(CORR(RANK(HIGH), RANK(MEAN(VOLUME,15)), 9))* -1)", ("high", "volume"), 24)
def a191_141(F):
    return O.rank(O.correlation(O.rank(F.high), O.rank(O.ts_mean(F.volume, 15)), 9)) * -1


@_a(142, "(((-1 * RANK(TSRANK(CLOSE, 10))) * RANK(DELTA(DELTA(CLOSE, 1), 1))) * RANK(TSRANK((VOLUME /MEAN(VOLUME,20)), 5)))",
    ("close", "volume"), 25)
def a191_142(F):
    return ((-1 * O.rank(O.ts_rank(F.close, 10))) * O.rank(O.delta(O.delta(F.close, 1), 1))) \
        * O.rank(O.ts_rank(F.volume / O.ts_mean(F.volume, 20), 5))


@_a(143, "CLOSE>DELAY(CLOSE,1)?(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*SELF:SELF", ("returns", "close"), 1,
    note="原文 SELF 递归没有初值；按“上涨日乘 (1 + 当日收益)、否则不变、数据第一行起初值 1”的累乘实现"
         "（字面上乘收益本身会很快下溢为 0）。取值依赖样本起点（上市早的股票累乘期更长），解读需谨慎")
def a191_143(F):
    return _cum_up(F)


@_a(144, "SUMIF(ABS(CLOSE/DELAY(CLOSE,1)-1)/AMOUNT,20,CLOSE<DELAY(CLOSE,1))/COUNT(CLOSE<DELAY(CLOSE,1),20)",
    ("close", "amount"), 21)
def a191_144(F):
    c, pc = F.close, D(F.close)
    amt = np.where(F.amount > 0, F.amount, np.nan)
    cond = LT(c, pc)
    return SUMIF(np.abs(c / pc - 1) / amt, 20, cond) / O.ts_count(cond, 20)


@_a(145, "(MEAN(VOLUME,9)-MEAN(VOLUME,26))/MEAN(VOLUME,12)*100", ("volume",), 26)
def a191_145(F):
    v = F.volume
    return (O.ts_mean(v, 9) - O.ts_mean(v, 26)) / O.ts_mean(v, 12) * 100


@_a(146, "MEAN((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2),20)*"
         "((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2))/"
         "SMA(((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-"
         "SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2)))^2,60)", ("returns",), 300,
    note="笔误修正：分母 SMA(…,60) 缺第三个参数，按 SMA(…,61,2) 实现；lookback 按 3×n 应为 386，合成数据只有 320 行，记 300")
def a191_146(F):
    r = F.returns
    s = SMA(r, 61, 2)
    d = r - s
    return O.ts_mean(d, 20) * d / SMA((r - d) ** 2, 61, 2)


@_a(147, "REGBETA(MEAN(CLOSE,12),SEQUENCE(12))", ("close",), 23)
def a191_147(F):
    return O.regbeta(O.ts_mean(F.close, 12), 12)


@_a(148, "((RANK(CORR((OPEN), SUM(MEAN(VOLUME,60), 9), 6)) < RANK((OPEN - TSMIN(OPEN, 14)))) * -1)",
    ("open", "volume"), 75)
def a191_148(F):
    a = O.rank(O.correlation(F.open, O.ts_sum(O.ts_mean(F.volume, 60), 9), 6))
    b = O.rank(F.open - O.ts_min(F.open, 14))
    return LT(a, b) * -1


_miss(149, "REGBETA(FILTER(CLOSE/DELAY(CLOSE,1)-1,BANCHMARKINDEXCLOSE<DELAY(BANCHMARKINDEXCLOSE,1)),FILTER(BANCHMARKINDEXCLOSE/"
           "DELAY(BANCHMARKINDEXCLOSE,1)-1,BANCHMARKINDEXCLOSE<DELAY(BANCHMARKINDEXCLOSE,1)),252)", BENCH)


@_a(150, "(CLOSE+HIGH+LOW)/3*VOLUME", ("close", "high", "low", "volume"), 0)
def a191_150(F):
    return (F.close + F.high + F.low) / 3 * F.volume


# ---------------- 151–191 ----------------

@_a(151, "SMA(CLOSE-DELAY(CLOSE,20),20,1)", ("close",), 80)
def a191_151(F):
    return SMA(F.close - D(F.close, 20), 20, 1)


@_a(152, "SMA(MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),12)-MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),26),9,1)",
    ("close",), 91)
def a191_152(F):
    x = D(SMA(D(F.close / D(F.close, 9), 1), 9, 1), 1)
    return SMA(O.ts_mean(x, 12) - O.ts_mean(x, 26), 9, 1)


@_a(153, "(MEAN(CLOSE,3)+MEAN(CLOSE,6)+MEAN(CLOSE,12)+MEAN(CLOSE,24))/4", ("close",), 24)
def a191_153(F):
    return _bbi(F.close) / 4


@_a(154, "(((VWAP - MIN(VWAP, 16))) < (CORR(VWAP, MEAN(VOLUME,180), 18)))", ("vwap", "volume"), 198,
    note=TSN.format("MIN(VWAP, 16)", "TSMIN(VWAP, 16)"))
def a191_154(F):
    return LT(F.vwap - O.ts_min(F.vwap, 16), O.correlation(F.vwap, O.ts_mean(F.volume, 180), 18))


@_a(155, "SMA(VOLUME,13,2)-SMA(VOLUME,27,2)-SMA(SMA(VOLUME,13,2)-SMA(VOLUME,27,2),10,2)", ("volume",), 111)
def a191_155(F):
    return _macd(F.volume)


@_a(156, "(MAX(RANK(DECAYLINEAR(DELTA(VWAP, 5), 3)), RANK(DECAYLINEAR(((DELTA(((OPEN * 0.15) + (LOW *0.85)), 2) / "
         "((OPEN * 0.15) + (LOW * 0.85))) * -1), 3))) * -1)", ("vwap", "open", "low"), 8)
def a191_156(F):
    x = F.open * 0.15 + F.low * 0.85
    a = O.rank(O.decay_linear(O.delta(F.vwap, 5), 3))
    b = O.rank(O.decay_linear((O.delta(x, 2) / x) * -1, 3))
    return MAX(a, b) * -1


@_a(157, "(MIN(PROD(RANK(RANK(LOG(SUM(TSMIN(RANK(RANK((-1 * RANK(DELTA((CLOSE - 1), 5))))), 2), 1)))), 1), 5) + "
         "TSRANK(DELAY((-1 * RET), 6), 5))", ("close", "returns"), 12,
    note=TSN.format("MIN(PROD(...), 5)", "TSMIN(PROD(...), 5)") + "；PROD(x,1) = x、SUM(x,1) = x")
def a191_157(F):
    x = O.ts_min(O.rank(O.rank(-1 * O.rank(O.delta(F.close - 1, 5)))), 2)
    x = O.rank(O.rank(O.log(O.ts_sum(x, 1))))
    return O.ts_min(O.ts_product(x, 1), 5) + O.ts_rank(D(-1 * F.returns, 6), 5)


@_a(158, "((HIGH-SMA(CLOSE,15,2))-(LOW-SMA(CLOSE,15,2)))/CLOSE", ("high", "low", "close"), 45,
    note="代数上等于 (HIGH − LOW)/CLOSE；照原式计算")
def a191_158(F):
    s = SMA(F.close, 15, 2)
    return ((F.high - s) - (F.low - s)) / F.close


@_a(159, "((CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),6))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),6)*12*24+"
         "(CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),12))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),12)*6*24+"
         "(CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),24))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),24)*6*24)*100/"
         "(6*12+6*24+12*24)", ("close", "low", "high"), 25,
    note="笔误修正：HGIH → HIGH；其余照原文（CLOSE 减的是 SUM(MIN(LOW,前收))，与标准终极指标不同，未改）")
def a191_159(F):
    pc = D(F.close)
    lo, hi = MIN(F.low, pc), MAX(F.high, pc)
    c = F.close

    def part(n):
        return (c - O.ts_sum(lo, n)) / O.ts_sum(hi - lo, n)
    return (part(6) * 12 * 24 + part(12) * 6 * 24 + part(24) * 6 * 24) * 100 / (6 * 12 + 6 * 24 + 12 * 24)


@_a(160, "SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)", ("close",), 80)
def a191_160(F):
    return _std_up(F)[1]


@_a(161, "MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),12)", ("high", "low", "close"), 13)
def a191_161(F):
    return O.ts_mean(TR(F), 12)


@_a(162, "(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100-MIN(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/"
         "SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100,12))/(MAX(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)"
         "*100,12)-MIN(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100,12))", ("close",), 49,
    note=TSN.format("MAX/MIN(RSI, 12)", "TSMAX/TSMIN(RSI, 12)"))
def a191_162(F):
    r = _rsi(F.close, 12)
    lo, hi = O.ts_min(r, 12), O.ts_max(r, 12)
    return (r - lo) / (hi - lo)


@_a(163, "RANK(((((-1 * RET) * MEAN(VOLUME,20)) * VWAP) * (HIGH - CLOSE)))", ("returns", "volume", "vwap", "high", "close"), 20)
def a191_163(F):
    return O.rank((((-1 * F.returns) * O.ts_mean(F.volume, 20)) * F.vwap) * (F.high - F.close))


@_a(164, "SMA((((CLOSE>DELAY(CLOSE,1))?1/(CLOSE-DELAY(CLOSE,1)):1)-MIN(((CLOSE>DELAY(CLOSE,1))?1/(CLOSE-DELAY(CLOSE,1)):1),12))/"
         "(HIGH-LOW)*100,13,2)", ("close", "high", "low"), 52, note=TSN.format("MIN(x, 12)", "TSMIN(x, 12)"))
def a191_164(F):
    c, pc = F.close, D(F.close)
    x = O.where(GT(c, pc), 1 / (c - pc), 1.0)
    return SMA((x - O.ts_min(x, 12)) / (F.high - F.low) * 100, 13, 2)


@_a(165, "MAX(SUMAC(CLOSE-MEAN(CLOSE,48)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,48)))/STD(CLOSE,48)", ("close",), 48,
    note="原文 SUMAC / 单参数 MAX、MIN 没有窗口；按 48 日窗口内的 R/S 实现：窗口内从最早一天起累加 CLOSE − MEAN(CLOSE,48)_t，"
         "取累加和的 (最大 − 最小) / STD(CLOSE,48)（原文运算优先级看似只除 MIN 项，按 R/S 原意整体相除）；窗口内有缺失则 NaN")
def a191_165(F):
    return _rs(F.close, 48)


@_a(166, "-20*(20-1)^1.5*SUM(CLOSE/DELAY(CLOSE,1)-1-MEAN(CLOSE/DELAY(CLOSE,1)-1,20),20)/((20-1)*(20-2)"
         "(SUM((CLOSE/DELAY(CLOSE,1),20)^2,20))^1.5)", ("close",), 40,
    note="笔误修正：分母缺乘号、括号错位，按 ((20-1)*(20-2)*(SUM((CLOSE/DELAY(CLOSE,1))^2,20))^1.5) 实现；"
         "分子照原文为一次方之和（原意疑为偏度，但未改成三次方）")
def a191_166(F):
    r = F.close / D(F.close) - 1
    num = -20 * (20 - 1) ** 1.5 * O.ts_sum(r - O.ts_mean(r, 20), 20)
    return num / ((20 - 1) * (20 - 2) * O.ts_sum((F.close / D(F.close)) ** 2, 20) ** 1.5)


@_a(167, "SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)", ("close",), 13)
def a191_167(F):
    d = F.close - D(F.close)
    return O.ts_sum(O.where(GT(d, 0), d, 0.0), 12)


@_a(168, "(-1*VOLUME/MEAN(VOLUME,20))", ("volume",), 20)
def a191_168(F):
    return -1 * F.volume / O.ts_mean(F.volume, 20)


@_a(169, "SMA(MEAN(DELAY(SMA(CLOSE-DELAY(CLOSE,1),9,1),1),12)-MEAN(DELAY(SMA(CLOSE-DELAY(CLOSE,1),9,1),1),26),10,1)",
    ("close",), 85)
def a191_169(F):
    x = D(SMA(F.close - D(F.close), 9, 1), 1)
    return SMA(O.ts_mean(x, 12) - O.ts_mean(x, 26), 10, 1)


@_a(170, "((((RANK((1 / CLOSE)) * VOLUME) / MEAN(VOLUME,20)) * ((HIGH * RANK((HIGH - CLOSE))) / (SUM(HIGH, 5) / 5))) - "
         "RANK((VWAP - DELAY(VWAP, 5))))", ("close", "volume", "high", "vwap"), 20)
def a191_170(F):
    a = (O.rank(1 / F.close) * F.volume) / O.ts_mean(F.volume, 20)
    b = (F.high * O.rank(F.high - F.close)) / (O.ts_sum(F.high, 5) / 5)
    return a * b - O.rank(F.vwap - D(F.vwap, 5))


@_a(171, "((-1 * ((LOW - CLOSE) * (OPEN^5))) / ((CLOSE - HIGH) * (CLOSE^5)))", ("low", "close", "open", "high"), 0,
    note="与 Alpha101 #54 相近（那里分母是 (LOW − HIGH)），不等价")
def a191_171(F):
    return (-1 * ((F.low - F.close) * F.open ** 5)) / ((F.close - F.high) * F.close ** 5)


_DMI = ("MEAN(ABS(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))/"
        "(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)")


@_a(172, _DMI, ("high", "low", "close"), 20)
def a191_172(F):
    return _dmi(F)


@_a(173, "3*SMA(CLOSE,13,2)-2*SMA(SMA(CLOSE,13,2),13,2)+SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2)", ("close",), 117,
    note="照原文：前两项是价格、第三项是对数价格")
def a191_173(F):
    s = SMA(F.close, 13, 2)
    return 3 * s - 2 * SMA(s, 13, 2) + _trix(F.close)


@_a(174, "SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)", ("close",), 80)
def a191_174(F):
    return _std_up(F)[0]


@_a(175, "MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),6)", ("high", "low", "close"), 7)
def a191_175(F):
    return O.ts_mean(TR(F), 6)


@_a(176, "CORR(RANK(((CLOSE - TSMIN(LOW, 12)) / (TSMAX(HIGH, 12) - TSMIN(LOW,12)))), RANK(VOLUME), 6)",
    ("close", "low", "high", "volume"), 18)
def a191_176(F):
    ll = O.ts_min(F.low, 12)
    return O.correlation(O.rank((F.close - ll) / (O.ts_max(F.high, 12) - ll)), O.rank(F.volume), 6)


@_a(177, "((20-HIGHDAY(HIGH,20))/20)*100", ("high",), 20)
def a191_177(F):
    return (20 - O.highday(F.high, 20)) / 20 * 100


@_a(178, "(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*VOLUME", ("close", "volume"), 1)
def a191_178(F):
    pc = D(F.close)
    return (F.close - pc) / pc * F.volume


@_a(179, "(RANK(CORR(VWAP, VOLUME, 4)) *RANK(CORR(RANK(LOW), RANK(MEAN(VOLUME,50)), 12)))", ("vwap", "volume", "low"), 62)
def a191_179(F):
    return O.rank(O.correlation(F.vwap, F.volume, 4)) * O.rank(O.correlation(O.rank(F.low), O.rank(O.ts_mean(F.volume, 50)), 12))


@_a(180, "((MEAN(VOLUME,20) < VOLUME) ? ((-1 * TSRANK(ABS(DELTA(CLOSE, 7)), 60)) * SIGN(DELTA(CLOSE, 7)) : (-1 * VOLUME)))",
    ("volume", "close"), 67, note="与 Alpha101 #7 相近（那里否则分支是 −1），不等价")
def a191_180(F):
    d7 = O.delta(F.close, 7)
    return O.where(LT(O.ts_mean(F.volume, 20), F.volume), (-1 * O.ts_rank(np.abs(d7), 60)) * O.sign(d7), -1 * F.volume)


_miss(181, "SUM(((CLOSE/DELAY(CLOSE,1)-1)-MEAN((CLOSE/DELAY(CLOSE,1)-1),20))-(BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20))^2,20)/"
           "SUM((BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20))^3)", BENCH)
_miss(182, "COUNT((CLOSE>OPEN & BANCHMARKINDEXCLOSE>BANCHMARKINDEXOPEN)OR(CLOSE<OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN),20)/20",
      BENCH)


@_a(183, "MAX(SUMAC(CLOSE-MEAN(CLOSE,24)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,24)))/STD(CLOSE,24)", ("close",), 24,
    note="同 a191_165 的 R/S 口径，窗口 24")
def a191_183(F):
    return _rs(F.close, 24)


@_a(184, "(RANK(CORR(DELAY((OPEN - CLOSE), 1), CLOSE, 200)) + RANK((OPEN - CLOSE)))", ("open", "close"), 201)
def a191_184(F):
    return O.rank(O.correlation(D(F.open - F.close, 1), F.close, 200)) + O.rank(F.open - F.close)


@_a(185, "RANK((-1 * ((1 - (OPEN / CLOSE))^2)))", ("open", "close"), 0)
def a191_185(F):
    return O.rank(-1 * (1 - F.open / F.close) ** 2)


@_a(186, f"({_DMI}+DELAY({_DMI},6))/2", ("high", "low", "close"), 26)
def a191_186(F):
    x = _dmi(F)
    return (x + D(x, 6)) / 2


@_a(187, "SUM((OPEN<=DELAY(OPEN,1)?0:MAX((HIGH-OPEN),(OPEN-DELAY(OPEN,1)))),20)", ("open", "high"), 21)
def a191_187(F):
    return O.ts_sum(DTM(F), 20)


@_a(188, "((HIGH-LOW–SMA(HIGH-LOW,11,2))/SMA(HIGH-LOW,11,2))*100", ("high", "low"), 33, note="原文的“–”即减号")
def a191_188(F):
    hl = F.high - F.low
    s = SMA(hl, 11, 2)
    return (hl - s) / s * 100


@_a(189, "MEAN(ABS(CLOSE-MEAN(CLOSE,6)),6)", ("close",), 11)
def a191_189(F):
    return O.ts_mean(np.abs(F.close - O.ts_mean(F.close, 6)), 6)


@_a(190, "LOG((COUNT(CLOSE/DELAY(CLOSE)-1>((CLOSE/DELAY(CLOSE,19))^(1/20)-1),20)-1)*(SUMIF(((CLOSE/DELAY(CLOSE)-1-"
         "(CLOSE/DELAY(CLOSE,19))^(1/20)-1))^2,20,CLOSE/DELAY(CLOSE)-1<(CLOSE/DELAY(CLOSE,19))^(1/20)-1))/((COUNT((CLOSE/"
         "DELAY(CLOSE)-1<(CLOSE/DELAY(CLOSE,19))^(1/20)-1),20))*(SUMIF((CLOSE/DELAY(CLOSE)-1-((CLOSE/DELAY(CLOSE,19))^(1/20)-1))^2,"
         "20,CLOSE/DELAY(CLOSE)-1>(CLOSE/DELAY(CLOSE,19))^(1/20)-1))))", ("close",), 40,
    note="笔误修正：第一个 SUMIF 里括号漏写，按 (RET − ((CLOSE/DELAY(CLOSE,19))^(1/20) − 1))^2 实现（与第二个 SUMIF 一致）")
def a191_190(F):
    r = F.close / D(F.close) - 1
    g = (F.close / D(F.close, 19)) ** (1 / 20) - 1
    up, dn = GT(r, g), LT(r, g)
    sq = (r - g) ** 2
    return O.log((O.ts_count(up, 20) - 1) * SUMIF(sq, 20, dn) / (O.ts_count(dn, 20) * SUMIF(sq, 20, up)))


@_a(191, "((CORR(MEAN(VOLUME,20), LOW, 5) + ((HIGH + LOW) / 2)) - CLOSE)", ("volume", "low", "high", "close"), 25)
def a191_191(F):
    return (O.correlation(O.ts_mean(F.volume, 20), F.low, 5) + (F.high + F.low) / 2) - F.close


# ---------- 整合时裁定的重复（与 Alpha101 每个截面排序完全相同或相反；合成数据上逐日 rank 相关 ±1.0000，公式逐条核对） ----------
_A101_DUPS = {
    4: 21, 5: 26, 7: 11, 13: 41, 16: 50, 25: 39, 32: 15, 33: 52,
    37: 8, 38: 23, 42: 40, 62: 44, 83: 16, 85: 43, 86: 46, 98: 24,
    99: 13, 104: 22, 107: 20, 113: 45, 114: 83, 117: 35, 120: 42, 136: 14,
    139: 6, 142: 17, 157: 29, 163: 25, 170: 47, 176: 55, 184: 37, 191: 28,
}
for _a, _c in _A101_DUPS.items():
    mark_duplicate(f"a191_{_a:03d}", f"a101_{_c:03d}",
                   f"与 a101_{_c:03d} 等价（每个截面排序" + ("完全相反" if _a == 176 else "完全相同") + "；"
                   "Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致）")
# #19：C < D 时 (C−D)/D，否则 (C−D)/C（D = DELAY(CLOSE,5)）——两段都是 C/D 的严格递增函数，排序与 mom_5 完全相同
mark_duplicate("a191_019", "mom_5", "两段都是 CLOSE/DELAY(CLOSE,5) 的严格递增函数，每个截面排序与 mom_5 完全相同")
