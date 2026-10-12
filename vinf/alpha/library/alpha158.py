# -*- coding: utf-8 -*-
"""Alpha158（Qlib，qlib/contrib/data/loader.py 的 Alpha158DL 默认配置）。

默认配置 = kbar 9 个 + price 4 个（windows = [0]：OPEN0 / HIGH0 / LOW0 / VWAP0）+ rolling 29 种 × 窗口 (5, 10, 20, 30, 60)
= 158 个；顺序与 Qlib 一致（rolling 按算子在外、窗口在内）。formula 写 Qlib 原表达式。

与 Qlib 的口径差异（统一说明，逐条不再重复）：
- 滚动窗口的最少有效样本数用 ops.minp(d) = max(2, ceil(0.8 d))；Qlib 的 Rolling 用 min_periods = 1；
- Rank($close, d) 用 ops.ts_rank：(小于今天的天数 + 0.5 × 并列天数 + 0.5) / 有效天数；Qlib 是
  percentileofscore(kind='rank') / 100，即平均名次 / 有效天数，比本实现大 0.5 / 有效天数（窗口满时是常数平移）；
- IdxMax / IdxMin 用 ops.ts_argmax / ts_argmin（1..d，从最早一天数起）；并列时本实现取最近一天，Qlib（np.argmax）取最早一天；
- $close > Ref($close, 1) 之类比较：任一边为 NaN 时记 NaN（不计入有效样本）；Qlib 里 NaN 比较得 False（计 0）；
- $volume = daily.vol × 100（股，未复权）；Qlib 的 $volume 是除以复权因子后的成交量。VMA / VSTD / VSUM* / CORR / CORD /
  WVMA 只在除权除息日附近受影响；
- 价格字段：close = chfq、open = ohfq（后复权），high / low / vwap 按 chfq / raw_close 复权；Qlib 用前复权，
  本库的价格特征都是同一股票内的比值，尺度不影响。
"""
import numpy as np

from . import lib, missing, duplicate, mark_duplicate  # noqa: F401
from . import ops as O

A = "alpha158"
EPS = 1e-12
WINDOWS = (5, 10, 20, 30, 60)


def _greater(a, b):
    """Qlib Greater：逐元素最大，NaN 传播。"""
    return np.maximum(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def _less(a, b):
    return np.minimum(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def _cmp(a, b, op):
    """比较结果记 1 / 0，任一边为 NaN 时记 NaN。"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        r = (a > b) if op == ">" else (a < b)
    return np.where(np.isnan(a) | np.isnan(b), np.nan, r.astype(float))


# ---------------- kbar（9 个） ----------------

_KBAR = (
    ("KMID", "($close-$open)/$open", ("close", "open"),
     lambda F: (F.close - F.open) / F.open),
    ("KLEN", "($high-$low)/$open", ("high", "low", "open"),
     lambda F: (F.high - F.low) / F.open),
    ("KMID2", "($close-$open)/($high-$low+1e-12)", ("close", "open", "high", "low"),
     lambda F: (F.close - F.open) / (F.high - F.low + EPS)),
    ("KUP", "($high-Greater($open, $close))/$open", ("high", "open", "close"),
     lambda F: (F.high - _greater(F.open, F.close)) / F.open),
    ("KUP2", "($high-Greater($open, $close))/($high-$low+1e-12)", ("high", "open", "close", "low"),
     lambda F: (F.high - _greater(F.open, F.close)) / (F.high - F.low + EPS)),
    ("KLOW", "(Less($open, $close)-$low)/$open", ("open", "close", "low"),
     lambda F: (_less(F.open, F.close) - F.low) / F.open),
    ("KLOW2", "(Less($open, $close)-$low)/($high-$low+1e-12)", ("open", "close", "low", "high"),
     lambda F: (_less(F.open, F.close) - F.low) / (F.high - F.low + EPS)),
    ("KSFT", "(2*$close-$high-$low)/$open", ("close", "high", "low", "open"),
     lambda F: (2 * F.close - F.high - F.low) / F.open),
    ("KSFT2", "(2*$close-$high-$low)/($high-$low+1e-12)", ("close", "high", "low"),
     lambda F: (2 * F.close - F.high - F.low) / (F.high - F.low + EPS)),
)

for _n, _f, _fields, _fn in _KBAR:
    lib(f"a158_{_n}", A, _f, _fields, 0)(lambda F, _fn=_fn: _fn(F))

# ---------------- price（windows = [0]，4 个） ----------------

for _n in ("OPEN", "HIGH", "LOW", "VWAP"):
    _fld = _n.lower()
    lib(f"a158_{_n}0", A, f"${_fld}/$close", (_fld, "close"), 0)(
        lambda F, _fld=_fld: getattr(F, _fld) / F.close)


# ---------------- rolling（29 种 × 5 个窗口 = 145 个） ----------------

def _dc(F):
    return F.close - O.delay(F.close, 1)


def _dv(F):
    return F.volume - O.delay(F.volume, 1)


def _sum_pos(x, d):
    return O.ts_sum(_greater(x, 0.0), d)


def _sum_abs(x, d):
    return O.ts_sum(np.abs(x), d)


def _wv(F):
    return np.abs(F.close / O.delay(F.close, 1) - 1) * F.volume


# (名字, Qlib 表达式模板（%d 处填窗口，用 {d}）, 字段, 额外回看, 计算函数, 备注)
_ROLL = (
    ("ROC", "Ref($close, {d})/$close", ("close",), 0,
     lambda F, d: O.delay(F.close, d) / F.close, ""),
    ("MA", "Mean($close, {d})/$close", ("close",), 0,
     lambda F, d: O.ts_mean(F.close, d) / F.close, ""),
    ("STD", "Std($close, {d})/$close", ("close",), 0,
     lambda F, d: O.ts_std(F.close, d) / F.close, "价格水平的标准差 / 收盘价，不是收益率波动率"),
    ("BETA", "Slope($close, {d})/$close", ("close",), 0,
     lambda F, d: O.ts_slope(F.close, d) / F.close, ""),
    ("RSQR", "Rsquare($close, {d})", ("close",), 0,
     lambda F, d: O.ts_rsquare(F.close, d), ""),
    ("RESI", "Resi($close, {d})/$close", ("close",), 0,
     lambda F, d: O.ts_resi(F.close, d) / F.close, ""),
    ("MAX", "Max($high, {d})/$close", ("high", "close"), 0,
     lambda F, d: O.ts_max(F.high, d) / F.close, ""),
    ("MIN", "Min($low, {d})/$close", ("low", "close"), 0,
     lambda F, d: O.ts_min(F.low, d) / F.close, ""),
    ("QTLU", "Quantile($close, {d}, 0.8)/$close", ("close",), 0,
     lambda F, d: O.ts_quantile(F.close, d, 0.8) / F.close, ""),
    ("QTLD", "Quantile($close, {d}, 0.2)/$close", ("close",), 0,
     lambda F, d: O.ts_quantile(F.close, d, 0.2) / F.close, ""),
    ("RANK", "Rank($close, {d})", ("close",), 0,
     lambda F, d: O.ts_rank(F.close, d), "ts_rank 口径比 Qlib 小 0.5/有效天数"),
    ("RSV", "($close-Min($low, {d}))/(Max($high, {d})-Min($low, {d})+1e-12)", ("close", "low", "high"), 0,
     lambda F, d: (F.close - O.ts_min(F.low, d)) / (O.ts_max(F.high, d) - O.ts_min(F.low, d) + EPS),
     "用 high / low，与主登记表 price_pos_60（只用 close）不同"),
    ("IMAX", "IdxMax($high, {d})/{d}", ("high",), 0,
     lambda F, d: O.ts_argmax(F.high, d) / d, "并列取最近一天（Qlib 取最早一天）"),
    ("IMIN", "IdxMin($low, {d})/{d}", ("low",), 0,
     lambda F, d: O.ts_argmin(F.low, d) / d, "并列取最近一天（Qlib 取最早一天）"),
    ("IMXD", "(IdxMax($high, {d})-IdxMin($low, {d}))/{d}", ("high", "low"), 0,
     lambda F, d: (O.ts_argmax(F.high, d) - O.ts_argmin(F.low, d)) / d, "并列取最近一天（Qlib 取最早一天）"),
    ("CORR", "Corr($close, Log($volume+1), {d})", ("close", "volume"), 0,
     lambda F, d: O.correlation(F.close, O.log(F.volume + 1), d), "volume 为未复权股数"),
    ("CORD", "Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), {d})", ("close", "volume"), 1,
     lambda F, d: O.correlation(F.close / O.delay(F.close, 1), O.log(F.volume / O.delay(F.volume, 1) + 1), d),
     "volume 为未复权股数"),
    ("CNTP", "Mean($close>Ref($close, 1), {d})", ("close",), 1,
     lambda F, d: O.ts_mean(_cmp(F.close, O.delay(F.close, 1), ">"), d), "NaN 比较记 NaN（Qlib 记 0）"),
    ("CNTN", "Mean($close<Ref($close, 1), {d})", ("close",), 1,
     lambda F, d: O.ts_mean(_cmp(F.close, O.delay(F.close, 1), "<"), d), "NaN 比较记 NaN（Qlib 记 0）"),
    ("CNTD", "Mean($close>Ref($close, 1), {d})-Mean($close<Ref($close, 1), {d})", ("close",), 1,
     lambda F, d: (O.ts_mean(_cmp(F.close, O.delay(F.close, 1), ">"), d)
                   - O.ts_mean(_cmp(F.close, O.delay(F.close, 1), "<"), d)), "NaN 比较记 NaN（Qlib 记 0）"),
    ("SUMP", "Sum(Greater($close-Ref($close, 1), 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
     ("close",), 1,
     lambda F, d: _sum_pos(_dc(F), d) / (_sum_abs(_dc(F), d) + EPS), ""),
    ("SUMN", "Sum(Greater(Ref($close, 1)-$close, 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
     ("close",), 1,
     lambda F, d: _sum_pos(-_dc(F), d) / (_sum_abs(_dc(F), d) + EPS),
     "疑似与 a158_SUMP{d} 互补：SUMN = 1 − SUMP − 1e-12/(Σ|Δclose|+1e-12)，只差 1e-12 级（不是严格的单调变换，记 ok）"),
    ("SUMD", "(Sum(Greater($close-Ref($close, 1), 0), {d})-Sum(Greater(Ref($close, 1)-$close, 0), {d}))"
             "/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)", ("close",), 1,
     lambda F, d: (_sum_pos(_dc(F), d) - _sum_pos(-_dc(F), d)) / (_sum_abs(_dc(F), d) + EPS),
     "疑似与 a158_SUMP{d} 近似单调：SUMD = 2·SUMP − Σ|Δ|/(Σ|Δ|+1e-12)，只差 1e-12 级（记 ok）"),
    ("VMA", "Mean($volume, {d})/($volume+1e-12)", ("volume",), 0,
     lambda F, d: O.ts_mean(F.volume, d) / (F.volume + EPS), "volume 为未复权股数"),
    ("VSTD", "Std($volume, {d})/($volume+1e-12)", ("volume",), 0,
     lambda F, d: O.ts_std(F.volume, d) / (F.volume + EPS), "volume 为未复权股数"),
    ("WVMA", "Std(Abs($close/Ref($close, 1)-1)*$volume, {d})/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {d})+1e-12)",
     ("close", "volume"), 1,
     lambda F, d: O.ts_std(_wv(F), d) / (O.ts_mean(_wv(F), d) + EPS), "volume 为未复权股数"),
    ("VSUMP", "Sum(Greater($volume-Ref($volume, 1), 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
     ("volume",), 1,
     lambda F, d: _sum_pos(_dv(F), d) / (_sum_abs(_dv(F), d) + EPS), "volume 为未复权股数"),
    ("VSUMN", "Sum(Greater(Ref($volume, 1)-$volume, 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
     ("volume",), 1,
     lambda F, d: _sum_pos(-_dv(F), d) / (_sum_abs(_dv(F), d) + EPS),
     "疑似与 a158_VSUMP{d} 互补（只差 1e-12 级，记 ok）；volume 为未复权股数"),
    ("VSUMD", "(Sum(Greater($volume-Ref($volume, 1), 0), {d})-Sum(Greater(Ref($volume, 1)-$volume, 0), {d}))"
              "/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)", ("volume",), 1,
     lambda F, d: (_sum_pos(_dv(F), d) - _sum_pos(-_dv(F), d)) / (_sum_abs(_dv(F), d) + EPS),
     "疑似与 a158_VSUMP{d} 近似单调（只差 1e-12 级，记 ok）；volume 为未复权股数"),
)

# 与主登记表重复：Qlib ROC_d = Ref(close, d)/close = 1 / (1 + mom_d)，mom_d = close/close.shift(d) − 1（features_basic），
# 价格为正时是 mom_d 的严格递减变换 → 每个截面排序完全相反；两者都只用 shift，没有 min_periods，NaN 位置相同。
_DUPS = {
    ("ROC", 5): "mom_5",
    ("ROC", 20): "mom_20",
    ("ROC", 60): "mom_60",
}

# 库内重复（整合时裁定）：SUMN = Σ|Δ|/(Σ|Δ|+ε) − SUMP、SUMD = 2·SUMP − Σ|Δ|/(Σ|Δ|+ε)，与 SUMP 只差 ε = 1e-12 级
# （实测最大差 4.7e-12），每个截面的排序与 SUMP 相同或相反（只有 1e-12 级的并列处理不同）；各算 1 次试验只会重复计数，
# 记重复，VSUMN / VSUMD 对 VSUMP 同理。
_LIB_DUPS = {"SUMN": "SUMP", "SUMD": "SUMP", "VSUMN": "VSUMP", "VSUMD": "VSUMP"}

for _n, _tmpl, _fields, _extra, _fn, _note in _ROLL:
    for _d in WINDOWS:
        _name = f"a158_{_n}{_d}"
        _formula = _tmpl.format(d=_d)
        if _n in _LIB_DUPS:
            _m = f"a158_{_LIB_DUPS[_n]}{_d}"
            duplicate(_name, A, _formula, _m,
                      f"与 {_m} 只差 ε = 1e-12 级（{_n} 由 {_LIB_DUPS[_n]} 与 Σ|Δ|/(Σ|Δ|+ε) 线性组合得到），"
                      f"每个截面排序与 {_m} 相同或相反")
            continue
        if (_n, _d) in _DUPS:
            _m = _DUPS[(_n, _d)]
            duplicate(_name, A, _formula, _m,
                      f"Ref($close,{_d})/$close = 1/(1+{_m})，{_m} = close/close.shift({_d})−1；价格为正时是严格递减变换，"
                      f"每个截面排序与 {_m} 完全相反（都只用 shift，NaN 位置相同）")
            continue
        lib(_name, A, _formula, _fields, _d + _extra, note=_note.format(d=_d))(
            lambda F, _fn=_fn, _d=_d: _fn(F, _d))


# ---------- 整合时裁定的重复（与更早登记的库公式每个截面排序完全相同；合成数据上逐日排序逐格相同，公式核对） ----------
for _n, _m, _why in (("a158_KMID", "a101_033", "($close−$open)/$open = close/open − 1 与 rank(open/close − 1) 排序完全相反"),
                     ("a158_OPEN0", "a101_033", "$open/$close 与 rank(−(1 − open/close)) 同序"),
                     ("a158_IMAX20", "a191_177", "IdxMax($high,20)/20 与 HIGHDAY 口径的 Alpha191 #177 同序"),
                     ("a158_IMIN20", "a191_103", "IdxMin($low,20)/20 与 LOWDAY 口径的 Alpha191 #103 同序"),
                     ("a158_VMA20", "a191_168", "Mean($volume,20)/$volume 与 Alpha191 #168（−VOLUME/MEAN(VOLUME,20)）同序")):
    mark_duplicate(_n, _m, _why)
