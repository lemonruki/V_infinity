# -*- coding: utf-8 -*-
"""Barra CNE5 风格因子近似（8 个）。

仅用本地表：daily/daily_basic/adj_factor/index_daily(000300.SH)。
与 CNE5 官方定义的差异（已在 FACTORS.md 逐项标注）：
- size: ln(total_mv)（官方用 ln 流通市值分组调整，这里用总市值）；
- beta: 250 日日频 OLS β vs 沪深300（官方为周频 2 年回归）；
- momentum: 12-1 月动量（close_{t-21}/close_{t-250}-1，官方同口径，日频）；
- residual_vol: β 回归残差的 250 日波动（官方 = DASTD+CMRA 合成，近似）；
- nonlinear_size: size 立方的截面残差（对 size 正交化，官方做行业+规模正交）；
- book_to_price: 1/pb（官方用净资产/总市值，pb 为其倒数代理；pb<=0 → NaN）；
- liquidity: ln(21 日均换手率)（官方 STML = ln(4Q 平均月换手)，近似）；
- earnings_yield: 1/pe_ttm（官方用预测 EP(ETOP+FETOP) 合成；缺分析师数据，
  需要盈利预测表（如 Tushare forecast/express）才能更接近，此处未用）。
全部只用 ≤t 数据。
"""
import numpy as np
from . import gridops as G
from . import register

FAMILY = "style"


def F(name, formula, window, fields, notes=""):
    def deco(fn):
        fn.__name__ = name
        fn.formula = formula
        fn.window = window
        fn.fields = fields
        fn.notes = notes
        fn.status = "approx(CNE5 近似)"
        register(FAMILY)(fn)
        return fn
    return deco


@F("style_size", "ln(total_mv)", 1, "total_mv", "CNE5 SIZE 近似")
def size(p):
    return np.log(p["cap"])


@F("style_beta", "cov(ret, idx_ret, 250)/var(idx_ret, 250)", 250, "close, index_daily",
   "CNE5 BETA 近似：日频 250 日，官方为周频两年")
def beta(p):
    r, ir = p["ret"], p["idx_ret"]
    cov = G.covariance(r, ir, 250)
    var = G.covariance(ir, ir, 250)
    return G.safe_div(cov, var)


@F("style_momentum", "close_{t-21}/close_{t-250}-1", 250, "close", "CNE5 RSTR 近似（12-1 月动量）")
def momentum(p):
    c = p["close"]
    return G.safe_div(G.delay(c, 21), G.delay(c, 250)) - 1


@F("style_residual_vol", "std(ret - beta*idx_ret, 250)", 500, "close, index_daily",
   "CNE5 RESVOL 近似（残差波动）；beta 用同函数递推值")
def residual_vol(p):
    r, ir = p["ret"], p["idx_ret"]
    cov = G.covariance(r, ir, 250)
    var = G.covariance(ir, ir, 250)
    b = G.safe_div(cov, var)
    ir2 = np.tile(ir[:, None], (1, r.shape[1]))
    resid = r - b * ir2
    return G.ts_std(resid, 250)


@F("style_nonlinear_size", "残差( (zscore(size))^3 对 zscore(size) 的截面回归 )", 1, "total_mv",
   "CNE5 NLSIZE 近似：size 立方对 size 正交化")
def nonlinear_size(p):
    s = np.log(p["cap"])
    mu = np.nanmean(s, axis=1, keepdims=True)
    sd = np.nanstd(s, axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, np.nan)
    z = (s - mu) / sd
    z3 = z ** 3
    # 截面回归 z3 = a + b*z 的残差
    zz = np.where(np.isnan(z), np.nan, z)
    mz = np.nanmean(zz, axis=1, keepdims=True)
    mz3 = np.nanmean(np.where(np.isnan(z3), np.nan, z3), axis=1, keepdims=True)
    dz = zz - mz
    dz3 = z3 - mz3
    denom = np.nansum(dz ** 2, axis=1, keepdims=True)
    b = np.where(denom > 0, np.nansum(dz * dz3, axis=1, keepdims=True) / np.where(denom > 0, denom, np.nan), np.nan)
    return dz3 - b * dz


@F("style_btop", "1/pb", 1, "pb", "CNE5 BTOP 近似；pb<=0 → NaN")
def btop(p):
    pb = p["pb"]
    out = np.where(pb > 0, 1.0 / pb, np.nan)
    return out


@F("style_liquidity", "ln(mean(turnover_rate,21))", 21, "turnover_rate", "CNE5 STML 近似")
def liquidity(p):
    t = p["turnover_rate"]
    m = G.ts_mean(t, 21)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m > 0, np.log(m), np.nan)


@F("style_ep", "1/pe_ttm", 1, "pe_ttm",
   "CNE5 ETOP 近似；pe_ttm<=0 → NaN；官方还含预测盈利(FETOP)，需 forecast/express 表")
def ep(p):
    pe = p["pe_ttm"]
    return np.where(pe > 0, 1.0 / pe, np.nan)
