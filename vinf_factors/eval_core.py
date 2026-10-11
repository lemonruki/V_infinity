# -*- coding: utf-8 -*-
"""评估核心：标签构造、IC、Newey-West t、BH、十分组与扣费、中性化（Frisch-Waugh）。

口径见 EVAL_SPEC.md v1.2。全部只用 ≤t 的数据构造信号端；标签端用 t+1 及以后
（这是评估标签的定义，不是因子未来函数）。
"""
import numpy as np
import pandas as pd

# ---------------- 理论涨停价（v1.2 裁定 8） ----------------
CHINEXT_REGROTH_DATE = "20200824"  # 创业板注册制（±20%）开始日


def limit_ratio(ts_code, trade_date, is_st, bar_pos):
    """返回该股当日的涨停幅度；无涨跌幅限制返回 None。"""
    code = str(ts_code)
    d = str(trade_date)
    if code.startswith("688") or code.startswith("689"):          # 科创板
        if bar_pos < 5:
            return None
        return 0.20
    if code.startswith("30"):                                      # 创业板
        if d >= CHINEXT_REGROTH_DATE:
            if bar_pos < 5:
                return None
            return 0.20
        if bar_pos == 0:
            return 0.44
        return 0.10
    # 主板（沪深）
    if bar_pos == 0:
        return 0.44
    return 0.05 if is_st else 0.10


def theo_up_limit_grid(codes, dates, open_g, pre_close_g, bar_pos_g, is_st_vec):
    """(T,N) 理论涨停价网格（无限制日为 NaN）。open/pre_close 为不复权原始价。"""
    T, N = open_g.shape
    # 向量化实现（按板别与日期掩码）：
    codes = np.asarray(codes)
    dates_arr = np.asarray(dates)
    is_kcb = np.char.startswith(codes.astype(str), "688") | np.char.startswith(codes.astype(str), "689")
    is_cyb = np.char.startswith(codes.astype(str), "30")
    is_st_arr = np.asarray(is_st_vec, bool)
    regroth = (dates_arr[:, None] >= CHINEXT_REGROTH_DATE)
    bp = bar_pos_g
    ratio = np.full((T, N), 0.10)
    # 主板 ST
    m_st = (~is_kcb[None, :]) & (~is_cyb[None, :]) & is_st_arr[None, :]
    ratio = np.where(m_st, 0.05, ratio)
    # 创业板
    ratio = np.where(is_cyb[None, :] & regroth, 0.20, ratio)
    # 科创板
    ratio = np.where(is_kcb[None, :], 0.20, ratio)
    # 上市首日 44%（主板与旧规创业板）；创业板/科创板新股前 5 日无限制
    first_day = (bp == 0) & (~((is_cyb[None, :] & regroth) | is_kcb[None, :]))
    ratio = np.where(first_day, 0.44, ratio)
    no_limit = (((is_kcb[None, :]) | (is_cyb[None, :] & regroth)) & (bp < 5))
    out = np.round(pre_close_g * (1.0 + ratio), 2)
    out = np.where(no_limit | np.isnan(pre_close_g), np.nan, out)
    return out


# ---------------- 标签（v1.2：顺延复牌，≤60 日） ----------------
def build_labels(open_hfq, traded, limit_block, max_defer=60):
    """返回 (labels, valid)：labels[t] = open_hfq[sell]/open_hfq[buy]-1，
    buy = t+1（须有行情、未涨停、开盘有效），sell = 自 t+1+h 起第一个有行情日（≤60）。
    traded: (T,N) bool；limit_block: (T,N) bool（该日开盘涨停不可买）。
    实现：对每 h 由调用方传入（见 forward_open）。"""
    raise NotImplementedError


def forward_open_grid(open_hfq, traded, h, max_defer=60):
    """(T,N)：sell_open[t] = 自 t+h 起第一个有行情日的开盘价（≤max_defer；超出 NaN）。"""
    T, N = open_hfq.shape
    out = np.full((T, N), np.nan)
    # 记录每列下一个有行情日的索引：从后往前
    nxt = np.full(T, -1)
    for j in range(N):
        col_valid = np.flatnonzero(traded[:, j])
        if col_valid.size == 0:
            continue
        # 对每个 t：目标 = 第一个 >= t+h 的有效日
        idx = np.searchsorted(col_valid, np.arange(T) + h)
        ok = idx < col_valid.size
        target = np.where(ok, np.take(col_valid, np.clip(idx, 0, col_valid.size - 1)), -1)
        defer = np.where(ok, target - (np.arange(T) + h), 10**9)
        for t in np.flatnonzero(ok & (defer <= max_defer)):
            out[t, j] = open_hfq[target[t], j]
    return out


# ---------------- IC 与 Newey-West ----------------
def daily_spearman(factor_g, label_g, min_n=10):
    """逐日截面 Spearman：先各自截面 rank，再逐日 Pearson。返回 (T,) IC 序列与有效天数。"""
    f = pd.DataFrame(factor_g)
    l = pd.DataFrame(label_g)
    fr = f.rank(axis=1)
    lr = l.rank(axis=1)
    both = fr.notna() & lr.notna()
    n = both.sum(axis=1)
    frv = fr.to_numpy(); lrv = lr.to_numpy()
    with np.errstate(invalid="ignore"):
        mf = np.nanmean(np.where(both, frv, np.nan), axis=1)
        ml = np.nanmean(np.where(both, lrv, np.nan), axis=1)
        vf = np.nanvar(np.where(both, frv, np.nan), axis=1)
        vl = np.nanvar(np.where(both, lrv, np.nan), axis=1)
        cf = np.nanmean((np.where(both, frv - mf[:, None], np.nan)) *
                        (np.where(both, lrv - ml[:, None], np.nan)), axis=1)
        ic = cf / np.sqrt(vf * vl)
    ic = np.where((n >= min_n) & (vf > 1e-18) & (vl > 1e-18), ic, np.nan)
    return ic, n.to_numpy()


def nw_tstat(x, lag):
    """Newey-West HAC t 值（均值≠0），lag 阶。NaN 剔除。"""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < lag + 5:
        return np.nan
    m = x.mean()
    e = x - m
    g0 = np.mean(e * e)
    L = np.zeros(())
    s = g0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        s += 2.0 * w * np.mean(e[l:] * e[:-l])
    if s <= 0:
        return np.nan
    se = np.sqrt(s / T)
    return m / se


def bh_fdr(pvalues, q=0.10):
    """Benjamini-Hochberg：返回 (拒绝布尔, q 值数组)。NaN p 视为 1（不可拒绝），q 记 NaN。"""
    p = np.asarray(pvalues, float)
    n = len(p)
    is_nan = np.isnan(p)
    p_filled = np.where(is_nan, 1.0, p)
    order = np.argsort(p_filled)
    ranked = p_filled[order]
    qv = ranked * n / (np.arange(n) + 1)
    qv = np.minimum.accumulate(qv[::-1])[::-1]
    qvals = np.empty(n)
    qvals[order] = np.clip(qv, 0, 1)
    qvals[is_nan] = np.nan
    return (qvals <= q) & ~is_nan, qvals


# ---------------- 中性化（Frisch-Waugh，v1.2 裁定 6） ----------------
def neutralize_grid(factor_g, lnmv_g, ind_g, min_n=30):
    """残差 = factor − 行业哑变量 − ln(mv)（未知行业=-1 单独一组）。逐日截面。"""
    out = np.full(factor_g.shape, np.nan)
    T, N = factor_g.shape
    ids = np.unique(ind_g[(ind_g >= 0) & ~np.isnan(ind_g)])
    for t in range(T):
        y = factor_g[t]
        x = lnmv_g[t]
        ok = ~np.isnan(y) & ~np.isnan(x)
        if ok.sum() < min_n:
            continue
        g = np.where(ok, ind_g[t], -2)  # -2 保底无效
        # 行业去均值（未知行业 -1 为一组）
        yd = y.copy()
        xd = x.copy()
        for gid in np.concatenate([ids, [-1]]):
            m = ok & (ind_g[t] == gid)
            if m.sum() > 0:
                yd[m] = y[m] - np.nanmean(y[m])
                xd[m] = x[m] - np.nanmean(x[m])
        vx = np.nansum(xd[ok] ** 2)
        if vx < 1e-12:
            out[t, ok] = yd[ok]
            continue
        beta = np.nansum(yd[ok] * xd[ok]) / vx
        out[t, ok] = yd[ok] - beta * xd[ok]
    return out


# ---------------- 十分组与扣费（v1.2 裁定 5） ----------------
COST_BUY = 0.00025 + 0.002   # 佣金+滑点
COST_SELL = 0.00025 + 0.002 + 0.0005  # 加印花税


def decile_series(factor_g, label_g, higher_better=True):
    """每日按因子值等权十分组。返回 bin_g (T,N int 0..9, NaN 处 -1) 与每日组数。"""
    f = pd.DataFrame(factor_g)
    pct = f.rank(axis=1, pct=True)
    pv = pct.to_numpy()
    bins = np.ceil(pv * 10).astype(float) - 1.0  # 最小值 pct=1/N → bin 0
    bins = np.where(np.isnan(pv) | np.isnan(label_g), -1, np.clip(bins, 0, 9)).astype(int)
    if not higher_better:
        # 方向翻转：D10 = 因子方向上较好的一端
        bins = np.where(bins >= 0, 9 - bins, -1)
    return bins


def group_daily_ret(bins, ret_g, g):
    """返回 (T,) 组 g 的等权平均收益（相对全池等权超额由调用方再减）。"""
    m = bins == g
    with np.errstate(invalid="ignore"):
        return np.where(m.any(axis=1), np.nanmean(np.where(m, ret_g, np.nan), axis=1), np.nan)


def universe_ret(ret_g):
    with np.errstate(invalid="ignore"):
        return np.nanmean(ret_g, axis=1)


def turnover_cost(bins_prev, bins_now, ret_g):
    """十分组组合的单边换手率（某组）：进入-离开该组的股票比例/2×2=换手。"""
    # 单边换手 = |本日新进| + |本日移出| 的一半（近似）
    prev = bins_prev >= 0
    now = bins_now >= 0
    same = prev & now
    churn = np.mean(prev != now, axis=1)  # 成员变动比例（双边）
    return churn / 2.0


def perf_stats(ret_series, freq_per_year=243):
    """均值/IR/最大回撤（日序列年化近似：均值×freq，IR×sqrt(freq)）。"""
    x = np.asarray(ret_series, float)
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return dict(mean=np.nan, ir=np.nan, mdd=np.nan, n=len(x))
    mu = x.mean()
    sd = x.std(ddof=1)
    cum = np.cumprod(1 + x)
    peak = np.maximum.accumulate(cum)
    mdd = float((cum / peak - 1).min())
    return dict(mean=mu * freq_per_year, ir=mu / sd * np.sqrt(freq_per_year) if sd > 0 else np.nan,
                mdd=mdd, n=len(x))


def neutralize_cached(factor_g, bins_int, counts, lnmv_g):
    """bincount 加速的行业+市值中性化（Frisch-Waugh）。bins_int: (T,N) int（未知行业=最后一个 id，
    无效=-1 预先置 NaN 权重）。counts: (T, G+1)。与 neutralize_grid 等价。"""
    T, N = factor_g.shape
    out = np.full((T, N), np.nan)
    G = bins_int.max() + 1 if bins_int.size else 1
    for t in range(T):
        y = factor_g[t]
        x = lnmv_g[t]
        b = bins_int[t]
        ok = (~np.isnan(y)) & (~np.isnan(x)) & (b >= 0)
        if ok.sum() < 30:
            continue
        bo = b[ok]
        yo = y[ok]
        xo = x[ok]
        cnt = np.bincount(bo, minlength=G).astype(float)
        sy = np.bincount(bo, weights=yo, minlength=G)
        sx = np.bincount(bo, weights=xo, minlength=G)
        ym = sy / np.where(cnt > 0, cnt, np.nan)
        xm = sx / np.where(cnt > 0, cnt, np.nan)
        yd = yo - ym[bo]
        xd = xo - xm[bo]
        vx = np.nansum(xd * xd)
        if vx < 1e-12:
            out[t, ok] = yd
            continue
        beta = np.nansum(yd * xd) / vx
        out[t, ok] = yd - beta * xd
    return out


def t_to_p(t):
    """双侧 p 值：p = erfc(|t|/sqrt(2))（正态近似）。"""
    import math
    t = np.asarray(t, float)
    out = np.where(np.isnan(t), np.nan, math.erfc(1.0) * 0 + 0.0)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(t), np.nan,
                        np.array([math.erfc(abs(v) / math.sqrt(2.0)) for v in np.atleast_1d(t)]).reshape(t.shape))


def rank_rows(x):
    """行截面百分位排名（与 pandas rank(axis=1, pct=True) 等价，含并列平均）。"""
    return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy()


def spearman_from_ranks(fr, lr, min_n=10):
    """给定两边的行排名矩阵，逐日 Pearson（即截面 Spearman）。"""
    both = ~np.isnan(fr) & ~np.isnan(lr)
    n = both.sum(axis=1)
    with np.errstate(invalid="ignore"):
        frv = np.where(both, fr, np.nan)
        lrv = np.where(both, lr, np.nan)
        mf = np.nanmean(frv, axis=1)
        ml = np.nanmean(lrv, axis=1)
        vf = np.nanvar(frv, axis=1)
        vl = np.nanvar(lrv, axis=1)
        cf = np.nanmean((frv - mf[:, None]) * (lrv - ml[:, None]), axis=1)
        ic = cf / np.sqrt(vf * vl)
    ic = np.where((n >= min_n) & (vf > 1e-18) & (vl > 1e-18), ic, np.nan)
    return ic, n
