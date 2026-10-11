# -*- coding: utf-8 -*-
"""qlib Alpha158（按微软 qlib 开源 qlib/contrib/data/loader.py 的 Alpha158DL 默认配置复刻）。

源文件存档：logs/_ref_loader.py（gitee 镜像取自 microsoft/qlib main 分支）。
构成：9 个 K 线形态 + 4 个价格比(OPEN0/HIGH0/LOW0/VWAP0) + 29 个滚动算子 × 5 窗口(5/10/20/30/60) = 158。

口径选择（与 qlib 差异均在 FACTORS.md 标注）：
- Std 用样本标准差(ddof=1)；Quantile 线性插值；Rank(X,d)=当前值在窗口内 ≤自身的比例；
  IdxMax/IdxMin 并列取最近；$volume 用成交量(手)；价格为后复权(hfq)。
- 所有特征只用 ≤t 数据（无未来函数）。
"""
import numpy as np
from . import gridops as G
from . import register

FAMILY = "alpha158"
WINDOWS = [5, 10, 20, 30, 60]
EPS = 1e-12


def _gt0(x):
    return np.maximum(x, 0.0)


def _f(name, formula, window, fields, fn, notes=""):
    fn.__name__ = name
    fn.formula = formula
    fn.window = window
    fn.fields = fields
    fn.notes = notes
    fn.status = "implemented"
    register(FAMILY)(fn)


# ---------------- K 线形态（9） ----------------
def _mk_kbar():
    defs = [
        ("KMID", "($close-$open)/$open"),
        ("KLEN", "($high-$low)/$open"),
        ("KMID2", "($close-$open)/($high-$low+1e-12)"),
        ("KUP", "($high-Greater($open,$close))/$open"),
        ("KUP2", "($high-Greater($open,$close))/($high-$low+1e-12)"),
        ("KLOW", "(Less($open,$close)-$low)/$open"),
        ("KLOW2", "(Less($open,$close)-$low)/($high-$low+1e-12)"),
        ("KSFT", "(2*$close-$high-$low)/$open"),
        ("KSFT2", "(2*$close-$high-$low)/($high-$low+1e-12)"),
    ]
    for name, formula in defs:
        def fn(p, _f=name, _q=formula):
            o = p["open"]; c = p["close"]; h = p["high"]; l = p["low"]
            if _f == "KMID":
                return (c - o) / o
            if _f == "KLEN":
                return (h - l) / o
            if _f == "KMID2":
                return (c - o) / (h - l + EPS)
            if _f == "KUP":
                return (h - np.maximum(o, c)) / o
            if _f == "KUP2":
                return (h - np.maximum(o, c)) / (h - l + EPS)
            if _f == "KLOW":
                return (np.minimum(o, c) - l) / o
            if _f == "KLOW2":
                return (np.minimum(o, c) - l) / (h - l + EPS)
            if _f == "KSFT":
                return (2 * c - h - l) / o
            return (2 * c - h - l) / (h - l + EPS)
        _f(name, formula, 1, "open,high,low,close", fn)


_mk_kbar()


# ---------------- 价格比（4） ----------------
def _mk_price():
    for fld, tag in [("open", "OPEN"), ("high", "HIGH"), ("low", "LOW"), ("vwap", "VWAP")]:
        def fn(p, _f=fld):
            return p[_f] / p["close"]
        _f(tag + "0", f"${fld}/$close", 1, f"{fld},close", fn)


_mk_price()


# ---------------- 滚动算子 × 窗口（29×5） ----------------
def _ret(p):
    return p["ret"]


def _updown(p):
    c = p["close"]
    r = c / G.delay(c, 1) - 1.0
    up = np.where(np.isnan(r), np.nan, (r > 0).astype(float))
    dn = np.where(np.isnan(r), np.nan, (r < 0).astype(float))
    return r, up, dn


def _mk_rolling():
    for d in WINDOWS:
        def roc(p, _d=d):
            return G.delay(p["close"], _d) / p["close"]
        _f(f"ROC{d}", f"Ref($close,{d})/$close", d + 1, "close", roc)

        def ma(p, _d=d):
            return G.ts_mean(p["close"], _d) / p["close"]
        _f(f"MA{d}", f"Mean($close,{d})/$close", d, "close", ma)

        def std(p, _d=d):
            return G.ts_std(p["close"], _d) / p["close"]
        _f(f"STD{d}", f"Std($close,{d})/$close", d, "close", std, "ddof=1")

        def beta(p, _d=d):
            s, _, _ = G.ols_rolling(p["close"], _d)
            return s / p["close"]
        _f(f"BETA{d}", f"Slope($close,{d})/$close", d, "close", beta)

        def rsqr(p, _d=d):
            _, r2, _ = G.ols_rolling(p["close"], _d)
            return r2
        _f(f"RSQR{d}", f"Rsquare($close,{d})", d, "close", rsqr)

        def resi(p, _d=d):
            _, _, e = G.ols_rolling(p["close"], _d)
            return e / p["close"]
        _f(f"RESI{d}", f"Resi($close,{d})/$close", d, "close", resi)

        def mx(p, _d=d):
            return G.ts_max(p["high"], _d) / p["close"]
        _f(f"MAX{d}", f"Max($high,{d})/$close", d, "high,close", mx)

        def mn(p, _d=d):
            return G.ts_min(p["low"], _d) / p["close"]
        _f(f"MIN{d}", f"Min($low,{d})/$close", d, "low,close", mn)

        def qtlu(p, _d=d):
            return G.ts_quantile(p["close"], _d, 0.8) / p["close"]
        _f(f"QTLU{d}", f"Quantile($close,{d},0.8)/$close", d, "close", qtlu)

        def qtld(p, _d=d):
            return G.ts_quantile(p["close"], _d, 0.2) / p["close"]
        _f(f"QTLD{d}", f"Quantile($close,{d},0.2)/$close", d, "close", qtld)

        def rk(p, _d=d):
            return G.ts_rank(p["close"], _d)
        _f(f"RANK{d}", f"Rank($close,{d})", d, "close", rk,
           "Rank=当前值≤自身的窗口比例(qlib 语义按此解释)")

        def rsv(p, _d=d):
            lo = G.ts_min(p["low"], _d); hi = G.ts_max(p["high"], _d)
            return (p["close"] - lo) / (hi - lo + EPS)
        _f(f"RSV{d}", f"($close-Min($low,{d}))/(Max($high,{d})-Min($low,{d})+1e-12)",
           d, "high,low,close", rsv)

        def imx(p, _d=d):
            return G.ts_argmax(p["high"], _d) / _d
        _f(f"IMAX{d}", f"IdxMax($high,{d})/{d}", d, "high", imx, "并列取最近")

        def imn(p, _d=d):
            return G.ts_argmin(p["low"], _d) / _d
        _f(f"IMIN{d}", f"IdxMin($low,{d})/{d}", d, "low", imn, "并列取最近")

        def imd(p, _d=d):
            return (G.ts_argmax(p["high"], _d) - G.ts_argmin(p["low"], _d)) / _d
        _f(f"IMXD{d}", f"(IdxMax($high,{d})-IdxMin($low,{d}))/{d}", d, "high,low", imd)

        def cor(p, _d=d):
            return G.correlation(p["close"], G.log(p["vol"] + 1.0), _d)
        _f(f"CORR{d}", f"Corr($close,Log($volume+1),{d})", d, "close,vol", cor)

        r1 = None

        def cord(p, _d=d):
            c = p["close"]; v = p["vol"]
            pr = c / G.delay(c, 1)
            vr = G.log(v / G.delay(v, 1) + 1.0)
            return G.correlation(pr, vr, _d)
        _f(f"CORD{d}", f"Corr($close/Ref($close,1),Log($volume/Ref($volume,1)+1),{d})",
           d + 1, "close,vol", cord)

        def cntp(p, _d=d):
            _, up, _ = _updown(p)
            return G.ts_mean(up, _d)
        _f(f"CNTP{d}", f"Mean($close>Ref($close,1),{d})", d + 1, "close", cntp)

        def cntn(p, _d=d):
            _, _, dn = _updown(p)
            return G.ts_mean(dn, _d)
        _f(f"CNTN{d}", f"Mean($close<Ref($close,1),{d})", d + 1, "close", cntn)

        def cntd(p, _d=d):
            _, up, dn = _updown(p)
            return G.ts_mean(up, _d) - G.ts_mean(dn, _d)
        _f(f"CNTD{d}", f"CNTP{d}-CNTN{d}", d + 1, "close", cntd)

        def _chg(p):
            return p["close"] - G.delay(p["close"], 1)

        def sump(p, _d=d):
            ch = _chg(p)
            return G.ts_sum(_gt0(ch), _d) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"SUMP{d}", f"Sum(Greater($close-Ref($close,1),0),{d})/(Sum(Abs(...),{d})+1e-12)",
           d + 1, "close", sump)

        def sumn(p, _d=d):
            ch = _chg(p)
            return G.ts_sum(_gt0(-ch), _d) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"SUMN{d}", f"Sum(Greater(Ref($close,1)-$close,0),{d})/(Sum(Abs(...),{d})+1e-12)",
           d + 1, "close", sumn)

        def sumd(p, _d=d):
            ch = _chg(p)
            return (G.ts_sum(_gt0(ch), _d) - G.ts_sum(_gt0(-ch), _d)) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"SUMD{d}", f"(SUMP{d}-SUMN{d})", d + 1, "close", sumd)

        def vma(p, _d=d):
            return G.ts_mean(p["vol"], _d) / (p["vol"] + EPS)
        _f(f"VMA{d}", f"Mean($volume,{d})/($volume+1e-12)", d, "vol", vma)

        def vstd(p, _d=d):
            return G.ts_std(p["vol"], _d) / (p["vol"] + EPS)
        _f(f"VSTD{d}", f"Std($volume,{d})/($volume+1e-12)", d, "vol", vstd, "ddof=1")

        def wvma_num(p, _d=d):
            return np.abs(p["close"] / G.delay(p["close"], 1) - 1.0) * p["vol"]

        def wvma(p, _d=d):
            z = wvma_num(p, _d)
            return G.ts_std(z, _d) / (G.ts_mean(z, _d) + EPS)
        _f(f"WVMA{d}", "Std(Abs($close/Ref($close,1)-1)*$volume,d)/(Mean(...)+1e-12)",
           d + 1, "close,vol", wvma)

        def vchg(p):
            return p["vol"] - G.delay(p["vol"], 1)

        def vsump(p, _d=d):
            ch = vchg(p)
            return G.ts_sum(_gt0(ch), _d) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"VSUMP{d}", f"Sum(Greater($volume-Ref($volume,1),0),{d})/(Sum(Abs(...),{d})+1e-12)",
           d + 1, "vol", vsump)

        def vsumn(p, _d=d):
            ch = vchg(p)
            return G.ts_sum(_gt0(-ch), _d) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"VSUMN{d}", f"Sum(Greater(Ref($volume,1)-$volume,0),{d})/(Sum(Abs(...),{d})+1e-12)",
           d + 1, "vol", vsumn)

        def vsumd(p, _d=d):
            ch = vchg(p)
            return (G.ts_sum(_gt0(ch), _d) - G.ts_sum(_gt0(-ch), _d)) / (G.ts_sum(np.abs(ch), _d) + EPS)
        _f(f"VSUMD{d}", f"(VSUMP{d}-VSUMN{d})", d + 1, "vol", vsumd)


_mk_rolling()
