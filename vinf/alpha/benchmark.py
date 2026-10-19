# -*- coding: utf-8 -*-
"""组合候选的基准比较（D-SO2-7 / D-SO2-8）：同期主板等权组合（红线 7 股票池）与候选 Top-K 组合的逐日收益、超额与 Newey-West t。

- 基准：第 t 日收益 = 第 t−1 日在股票池（evaluate.default_universe：主板、非 ST、非 S、当天有成交、价格 ≥ 2、总市值 ≥ 10 亿、
  未退市）里的股票，t−1 收盘到 t 收盘的后复权收益的等权平均；t 日停牌（没有收盘价）的不计；t 日退市的记 −1。每日再平衡、
  不计成本（基准是可比的市场平均，不是可交易组合）。
- 候选：R2 PortfolioEngine（Engine2 默认执行口径与成本，与 combo.default_portfolio 相同）的逐日净值收益（扣费后）。
- 两者都取同一测试窗口的交易日；超额 = 候选逐日收益 − 基准逐日收益；年化超额 = 候选年化 − 基准年化；
  超额的 Newey-West t（evaluate.newey_west_t，滞后 NW_LAGS 天）。
- 封存段（D-SO2-8 定死）：benchmark_daily_open，开盘到开盘、股票池按入场前一交易日判定、持有期内退市记 −1、不扣费。
本模块只做描述与比较，不改 combo.py 的任何计算（combo.py 以 d039eb3 为准）。
"""
import numpy as np

from . import evaluate as E

NW_LAGS = 10
DAYS_PER_YEAR = 243


def window_idx(dates, first, last):
    d = np.asarray(E.norm_dates(dates), dtype=object)
    return int(np.searchsorted(d, first)), int(np.searchsorted(d, last, side="right"))


def benchmark_daily(base, U=None):
    """主板等权基准的逐日收益（长度 T，第 0 行 NaN）。"""
    U = E.default_universe(base) if U is None else U
    c = np.asarray(base["chfq"], float)
    dl = np.asarray(base.get("delist", np.zeros(c.shape, bool)), bool)
    T = c.shape[0]
    out = np.full(T, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c[1:] / c[:-1] - 1.0
    for t in range(1, T):
        m = U[t - 1]
        rr = r[t - 1][m]
        died = (dl[t] & ~dl[t - 1])[m]
        rr = np.where(died, -1.0, rr)
        rr = rr[np.isfinite(rr)]
        if len(rr):
            out[t] = float(rr.mean())
    return out


def benchmark_daily_open(base, U=None):
    """封存段的基准口径（D-SO2-8）：开盘到开盘。第 t 日收益 = 入场前一交易日（t−2）在股票池里的全部股票，t−1 开盘到 t 开盘的
    后复权收益等权平均；t 日退市（持有期内退市）记 −1；t−1 或 t 没有开盘价（停牌）的不计；每日再平衡、不扣费。
    长度 T，前两行 NaN。"""
    U = E.default_universe(base) if U is None else U
    o = np.asarray(base["ohfq"], float)
    dl = np.asarray(base.get("delist", np.zeros(o.shape, bool)), bool)
    T = o.shape[0]
    out = np.full(T, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = o[1:] / o[:-1] - 1.0                      # r[t-1] = o[t] / o[t-1] - 1
    for t in range(2, T):
        m = U[t - 2]
        rr = r[t - 1][m]
        died = (dl[t] & ~dl[t - 1])[m]
        rr = np.where(died, -1.0, rr)
        rr = rr[np.isfinite(rr)]
        if len(rr):
            out[t] = float(rr.mean())
    return out


def stats(ret):
    """逐日收益序列 → 年化收益、年化 Sharpe、最大回撤、天数。"""
    r = np.asarray(ret, float)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return {"ann_return": np.nan, "sharpe": np.nan, "max_dd": np.nan, "days": int(len(r))}
    nav = np.cumprod(1 + r)
    sd = np.std(r, ddof=1)
    return {"ann_return": float(nav[-1] ** (DAYS_PER_YEAR / len(r)) - 1),
            "sharpe": float(np.mean(r) / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else np.nan,
            "max_dd": float(np.min(nav / np.maximum.accumulate(nav) - 1)), "days": int(len(r))}


def portfolio_daily(base, score, H, K, s0, s1):
    """候选 Top-K 组合（PortfolioEngine，默认执行口径与成本，start_offset = s0）的逐日净值收益：长度 T，
    只在 (s0, s1) 内有值（第 s0 天是建仓前的现金日）。另给持仓（代码, 买入日, 卖出日）列表。"""
    from .portfolio_engine import PortfolioEngine, PortfolioConfig
    from vinf.bt.engine2 import ExecConfig
    if K > 10:
        raise ValueError("最多持有 10 只")
    eng = PortfolioEngine(base, ExecConfig(), PortfolioConfig())
    _, nav, trades = eng.run(score, int(H), int(K), "main", start_offset=s0)
    nav = np.asarray(nav, float)
    out = np.full(len(nav), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[s0 + 1:s1] = nav[s0 + 1:s1] / nav[s0:s1 - 1] - 1.0
    return out, nav, trades


def excess(cand, bench, s0, s1, lags=NW_LAGS):
    """同一窗口内的超额：年化超额（候选年化 − 基准年化）、逐日超额均值的年化、Newey-West t。"""
    c = np.asarray(cand, float)[s0 + 1:s1]
    b = np.asarray(bench, float)[s0 + 1:s1]
    ok = np.isfinite(c) & np.isfinite(b)
    c, b = c[ok], b[ok]
    sc, sb = stats(c), stats(b)
    x = c - b
    return {"candidate": sc, "benchmark": sb,
            "ann_excess": sc["ann_return"] - sb["ann_return"] if np.isfinite(sc["ann_return"]) else np.nan,
            "daily_excess_mean_ann": float(np.mean(x) * DAYS_PER_YEAR) if len(x) else np.nan,
            "nw_t": float(E.newey_west_t(x, lags)) if len(x) > lags + 2 else np.nan, "nw_lags": lags,
            "days": int(len(x))}


def excess_by_period(cand, bench, dates, s0, s1, key):
    """按 key（日期 → 分组标签，例如年份或季度）分组的超额（组内年化候选 − 组内年化基准）。"""
    d = E.norm_dates(dates)
    groups = {}
    for t in range(s0 + 1, s1):
        groups.setdefault(key(d[t]), []).append(t)
    out = {}
    for g, ts in groups.items():
        c = np.asarray(cand, float)[ts]
        b = np.asarray(bench, float)[ts]
        ok = np.isfinite(c) & np.isfinite(b)
        if ok.sum() < 3:
            continue
        sc, sb = stats(c[ok]), stats(b[ok])
        out[g] = {"candidate": sc["ann_return"], "benchmark": sb["ann_return"],
                  "excess": sc["ann_return"] - sb["ann_return"],
                  "cum_candidate": float(np.prod(1 + c[ok]) - 1), "cum_benchmark": float(np.prod(1 + b[ok]) - 1),
                  "days": int(ok.sum())}
    return out


def beats_benchmark(cand_stats, bench_stats):
    """扣费后年化 > 基准年化。D-SO2-7 曾把它当作挑选期的机械标准，已由 D-SO2-8 撤回：挑选期只作描述；
    封存段的第 1 条通过条件仍是这个比较（基准口径见 benchmark_daily_open）。"""
    a, b = cand_stats.get("ann_return"), bench_stats.get("ann_return")
    return bool(a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a > b)
