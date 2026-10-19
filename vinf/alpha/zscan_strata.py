# -*- coding: utf-8 -*-
"""ZSCAN 批次 2：制度微观结构四地层（预登记 review/outbox/ZSCAN_STRATA2_PREREG.md，2026-10-14 冻结）。

46 个特征，登记进独立的 STRATA_REGISTRY（不碰主登记表与 LIB_REGISTRY）。
全部只用 t 日及以前的数据（后视），截面百分位在池内逐行计算；实现后逐条过
truncation.check_feature（真实数据 2 截断点）才算收益。
"""
import numpy as np
import pandas as pd

from .registry import Feature, check_inputs

STRATA_REGISTRY = {}


def register(name, sources, sign_prior, note):
    def deco(fn):
        check_inputs(name, sources)
        STRATA_REGISTRY[name] = Feature(name=name, category="zscan_strata", rationale=note,
                                        sources=tuple(sources), lookback=25, fn=fn,
                                        sign_prior=sign_prior)
        return fn
    return deco


# ---------- 通用小工具（全部后视） ----------
def _g(base, k):
    return np.asarray(base[k], float)


def cs_pct(x, invert=False):
    """逐行截面百分位（0..1），NaN 保留。invert=True 取负（越小越优先→值越大）。"""
    df = pd.DataFrame(x)
    r = df.rank(axis=1, pct=True).to_numpy()
    return -r if invert else r


def roll_mean(x, n):
    T = x.shape[0]
    out = np.full_like(x, np.nan)
    for t in range(n - 1, T):
        w = x[t - n + 1:t + 1]
        m = np.isfinite(w)
        cnt = m.sum(axis=0)
        s = np.where(m, w, 0.0).sum(axis=0)
        out[t] = np.where(cnt >= n - 2, s / np.maximum(cnt, 1), np.nan)  # 允许 ≤2 个缺失
    return out


def roll_sum(x, n):
    T = x.shape[0]
    out = np.full_like(x, np.nan)
    for t in range(n - 1, T):
        w = x[t - n + 1:t + 1]
        out[t] = np.where(np.isfinite(w), w, 0.0).sum(axis=0)
    return out


def streak_count(flag):
    """连续 True 的长度（NaN 视为 False）。"""
    f = np.where(np.isfinite(flag), flag > 0, False)
    out = np.zeros(flag.shape, float)
    run = np.zeros(flag.shape[1], float)
    for t in range(flag.shape[0]):
        run = np.where(f[t], run + 1.0, 0.0)
        out[t] = run
    return out


def _zha(base):
    touch = np.nan_to_num(_g(base, "touch_lu")) > 0
    close_lu = np.nan_to_num(_g(base, "close_lu")) > 0
    return (touch & ~close_lu).astype(float)


# ---------- S1 涨跌停制度族 ----------
@register("s1_streak", ("close_lu",), 0, "连续收盘涨停天数")
def _(b):
    return streak_count(_g(b, "close_lu"))


@register("s1_first", ("close_lu",), 1, "今日首板")
def _(b):
    lu = np.nan_to_num(_g(b, "close_lu")) > 0
    prev = np.vstack([np.zeros((1, lu.shape[1])), lu[:-1]]) > 0
    return (lu & ~prev).astype(float)


@register("s1_second", ("close_lu",), 1, "连板高度=2")
def _(b):
    s = streak_count(_g(b, "close_lu"))
    return (s == 2).astype(float)


@register("s1_high3", ("close_lu",), 0, "连板高度>=3")
def _(b):
    s = streak_count(_g(b, "close_lu"))
    return (s >= 3).astype(float)


@register("s1_break_gap", ("ohfq", "chfq", "close_lu"), 0, "昨涨停今断板隔夜缺口")
def _(b):
    o, c, lu = _g(b, "ohfq"), _g(b, "chfq"), np.nan_to_num(_g(b, "close_lu")) > 0
    prev_lu = np.vstack([np.zeros((1, lu.shape[1])), lu[:-1]]) > 0
    gap = o[1:] / c[:-1] - 1.0
    out = np.full_like(o, np.nan)
    out[1:] = np.where(prev_lu[1:] & ~lu[1:], gap, np.nan)
    return out


@register("s1_zha", ("touch_lu", "close_lu"), -1, "今日炸板")
def _(b):
    return _zha(b)


@register("s1_zha20", ("touch_lu", "close_lu"), -1, "20日炸板频率")
def _(b):
    return roll_sum(_zha(b), 20) / 20.0


@register("s1_touch20", ("touch_lu",), 1, "20日触涨停频率")
def _(b):
    return roll_sum(np.nan_to_num(_g(b, "touch_lu")), 20) / 20.0


@register("s1_ld20", ("close_ld",), -1, "20日收盘跌停频率")
def _(b):
    return roll_sum(np.nan_to_num(_g(b, "close_ld")), 20) / 20.0


@register("s1_prem_lu", ("ohfq", "chfq", "close_lu"), 1, "昨涨停今溢价（含仍涨停）")
def _(b):
    o, c, lu = _g(b, "ohfq"), _g(b, "chfq"), np.nan_to_num(_g(b, "close_lu")) > 0
    prev_lu = np.vstack([np.zeros((1, lu.shape[1])), lu[:-1]])
    gap = o[1:] / c[:-1] - 1.0
    out = np.full_like(o, np.nan)
    out[1:] = np.where(prev_lu[1:], gap, np.nan)
    return out


@register("s1_seal", ("ll_fd_amount", "total_mv"), 0, "涨停封单/总市值")
def _(b):
    fd, mv = _g(b, "ll_fd_amount"), _g(b, "total_mv")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = fd / mv
    return np.where(np.isfinite(fd) & (fd > 0), r, 0.0)


@register("s1_ow_y", ("one_word_up",), 1, "昨日一字板")
def _(b):
    ow = np.nan_to_num(_g(b, "one_word_up")) > 0
    out = np.full_like(_g(b, "one_word_up"), np.nan)
    out[1:] = ow[:-1].astype(float)
    return out


@register("s1_gapfill", ("ohfq", "chfq", "raw_low", "raw_close", "close_lu"), 0, "涨停后缺口未回补天数(cap20)")
def _(b):
    o = _g(b, "ohfq")
    rc = _g(b, "raw_close")
    lo = _g(b, "raw_low") / np.where(rc > 0, rc, np.nan) * _g(b, "chfq")  # 未复权低点→后复权（日内因子近似）
    lu = np.nan_to_num(_g(b, "close_lu")) > 0
    T, N = lu.shape
    open_ref = np.full((T, N), np.nan)   # 最近一次涨停日的次日开盘（后复权）
    unfilled = np.zeros((T, N), float)
    for t in range(1, T):
        ref_new = np.where(lu[t - 1], o[t], np.nan)
        open_ref[t] = np.where(np.isfinite(ref_new), ref_new, open_ref[t - 1])
        filled = np.isfinite(open_ref[t]) & np.isfinite(lo[t]) & (lo[t] <= open_ref[t])
        active = np.isfinite(open_ref[t])
        unfilled[t] = np.where(active & ~filled, np.minimum(unfilled[t - 1] + 1.0, 20.0), 0.0)
    return np.where(unfilled > 0, unfilled, np.nan)


@register("s1_ldopen", ("open_le_dn",), 0, "昨日开盘<=跌停")
def _(b):
    ld = np.nan_to_num(_g(b, "open_le_dn")) > 0
    out = np.full_like(ld, np.nan)
    out[1:] = ld[:-1].astype(float)
    return out


# ---------- S2 t+1 隔夜跳空族 ----------
def _gap(b):
    o, c = _g(b, "ohfq"), _g(b, "chfq")
    out = np.full_like(o, np.nan)
    out[1:] = o[1:] / c[:-1] - 1.0
    return out


@register("s2_gap", ("ohfq", "chfq"), -1, "当日跳空（截面百分位）")
def _(b):
    return cs_pct(_gap(b))


@register("s2_gapvol", ("ohfq", "chfq", "volume_ratio"), 0, "跳空×量比")
def _(b):
    g = _gap(b)
    vr = _g(b, "volume_ratio")
    return np.where(np.isfinite(g) & np.isfinite(vr), g * np.nan_to_num(vr), np.nan)


@register("s2_on5", ("ohfq", "chfq"), 0, "5日均隔夜收益")
def _(b):
    return roll_mean(_gap(b), 5)


@register("s2_id5", ("chfq", "ohfq"), 1, "5日均日内收益")
def _(b):
    o, c = _g(b, "ohfq"), _g(b, "chfq")
    with np.errstate(invalid="ignore"):
        idr = c / o - 1.0
    return roll_mean(idr, 5)


@register("s2_onshare", ("ohfq", "chfq"), 0, "隔夜收益占比")
def _(b):
    on, idr = roll_mean(_gap(b), 5), roll_mean(_g(b, "chfq") / _g(b, "ohfq") - 1.0, 5)
    den = np.abs(on) + np.abs(idr)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-9, on / den, np.nan)


@register("s2_gapcnt20", ("ohfq", "chfq"), 0, "20日|gap|>2%天数")
def _(b):
    return roll_sum((np.abs(_gap(b)) > 0.02).astype(float), 20)


@register("s2_gapfresh", ("ohfq", "chfq"), 0, "20日首次大跳空×方向")
def _(b):
    g = _gap(b)
    big = (np.abs(g) > 0.02).astype(float)
    cnt = roll_sum(big, 20)
    fresh = np.where(cnt == 1.0, big, 0.0) * np.sign(g)
    return np.where(fresh != 0.0, fresh, np.nan)


@register("s2_idmon", ("chfq", "ohfq"), 0, "日内动量减隔夜")
def _(b):
    return roll_mean(_g(b, "chfq") / _g(b, "ohfq") - 1.0, 5) - roll_mean(_gap(b), 5)


# ---------- S3 事件族 ----------
def _ev_flag(x, cond):
    f = np.where(cond & np.isfinite(x), 1.0, 0.0)
    return f


@register("s3_unlock", ("unlock_ahead_ratio",), -1, "已公告解禁窗口占比%")
def _(b):
    return _g(b, "unlock_ahead_ratio")


@register("s3_unlock_any", ("unlock_ahead_ratio",), -1, "解禁窗口内标志")
def _(b):
    u = _g(b, "unlock_ahead_ratio")
    return np.where(np.isfinite(u) & (u > 0), 1.0, 0.0)


@register("s3_insider", ("ev_insider_net",), 1, "股东增减持%（增持正）")
def _(b):
    return _g(b, "ev_insider_net")


@register("s3_ins_big", ("ev_insider_net",), -1, "大额减持(<-1%)标志")
def _(b):
    x = _g(b, "ev_insider_net")
    return np.where(np.isfinite(x) & (x < -1.0), 1.0, 0.0)


@register("s3_fcst", ("ev_fcst_up",), 1, "预告上修幅度")
def _(b):
    return _g(b, "ev_fcst_up")


@register("s3_yoy", ("ev_yoy_ann",), 1, "快报/预告同比%")
def _(b):
    return _g(b, "ev_yoy_ann")


@register("s3_lhb_i", ("lhb_inst_net", "circ_mv"), 1, "龙虎榜机构净买/circ_mv")
def _(b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _g(b, "lhb_inst_net") / _g(b, "circ_mv")


@register("s3_lhb_h", ("lhb_hot_net", "circ_mv"), 0, "龙虎榜游资净买/circ_mv")
def _(b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _g(b, "lhb_hot_net") / _g(b, "circ_mv")


@register("s3_lhb_a", ("lhb_inst_net", "lhb_hot_net"), 1, "机构游资同日净买")
def _(b):
    i, h = _g(b, "lhb_inst_net"), _g(b, "lhb_hot_net")
    return np.where(np.isfinite(i) & np.isfinite(h) & (i > 0) & (h > 0), 1.0, 0.0)


@register("s3_hnum", ("holder_num_chg",), -1, "股东户数变化")
def _(b):
    return _g(b, "holder_num_chg")


@register("s3_block", ("ev_block_deep_amt", "amount"), -1, "深折大宗/成交额")
def _(b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _g(b, "ev_block_deep_amt") / _g(b, "amount")


@register("s3_surv", ("surv_inst_n",), 1, "调研机构数")
def _(b):
    return _g(b, "surv_inst_n")


@register("s3_repo", ("ev_repurchase_amt", "circ_mv"), 1, "回购金额/circ_mv")
def _(b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _g(b, "ev_repurchase_amt") / _g(b, "circ_mv")


@register("s3_top10", ("top10_ratio_chg",), 1, "十大股东集中度变化")
def _(b):
    return _g(b, "top10_ratio_chg")


# ---------- S4 边缘/状态族（池内百分位） ----------
@register("s4_mv", ("total_mv",), 1, "-总市值池内百分位")
def _(b):
    return cs_pct(_g(b, "total_mv"), invert=True)


@register("s4_px", ("raw_close",), 1, "-价格池内百分位")
def _(b):
    return cs_pct(_g(b, "raw_close"), invert=True)


@register("s4_amt", ("amount",), 0, "-成交额池内百分位")
def _(b):
    return cs_pct(_g(b, "amount"), invert=True)


@register("s4_turn", ("turnover_rate",), 0, "-换手率池内百分位")
def _(b):
    return cs_pct(_g(b, "turnover_rate"), invert=True)


@register("s4_stoff", ("st",), 0, "20日内摘帽")
def _(b):
    st = np.nan_to_num(_g(b, "st")) > 0
    prev = np.vstack([st[:1], st[:-1]])
    off = (prev & ~st).astype(float)
    return roll_sum(off, 20)


@register("s4_ston", ("st",), -1, "20日内戴帽")
def _(b):
    st = np.nan_to_num(_g(b, "st")) > 0
    prev = np.vstack([st[:1], st[:-1]])
    on = (~prev & st).astype(float)
    return roll_sum(on, 20)


@register("s4_dedge", ("raw_close",), -1, "价格∈[2.0,2.3]退市边缘")
def _(b):
    p = _g(b, "raw_close")
    return np.where(np.isfinite(p) & (p >= 2.0) & (p <= 2.3), 1.0, 0.0)


@register("s4_pe", ("pe_ttm",), -1, "亏损标志")
def _(b):
    pe = _g(b, "pe_ttm")
    return np.where(np.isfinite(pe) & (pe < 0), 1.0, 0.0)


@register("s4_pb", ("pb",), 0, "-pb池内百分位")
def _(b):
    return cs_pct(_g(b, "pb"), invert=True)


@register("s4_vr", ("volume_ratio",), 0, "-量比池内百分位")
def _(b):
    return cs_pct(_g(b, "volume_ratio"), invert=True)
