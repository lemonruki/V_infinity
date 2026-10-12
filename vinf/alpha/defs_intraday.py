# -*- coding: utf-8 -*-
"""R1d：5 分钟线类候选卡 E4、E5 的**定义**（只写定义、不登记）。

按审查方 2026-10-11 的安排：5 分钟线要等 R2 回补完成、质检通过以后才能用，所以这里的函数**不进 registry**、
不进白名单、不参与 research_run，也不计入试验次数。等数据就位后，再按 C3 的流程逐个登记：先在 SCHEMA 写口径、
补按时点重放和截断测试，事先方向维持卡片写定的值（见 vinf/alpha/cards.py 的 E4、E5）。

输入约定（预定，R2 落地时以实际表结构为准）：日内网格 bars，形状 (T, N, B)，B = 每天的 5 分钟根数（A 股 48 根，
9:35 … 11:30、13:05 … 15:00；最后一根含收盘集合竞价），键名 bar_open / bar_high / bar_low / bar_close /
bar_vol（股）/ bar_amount（元），未复权原价。
PIT 规则（预定）：第 t 天的 5 分钟线在 t 日收盘后完整，t 日决策可用（close_t）；只用第 t 天及以前的 bars。
"""
import warnings

import numpy as np

BARS_PER_DAY = 48
TAIL_BARS = 6                    # 尾盘 30 分钟 = 最后 6 根 5 分钟线（14:30–15:00）

# E5 试探性拉升的条件（事先写定，卡片原文：日内高点比开盘高 ≥ 4%，收盘回落）
E5_PROBE_UP, E5_PROBE_FADE, E5_VOL_LO, E5_VOL_HI = 0.04, -0.03, 1.2, 2.5


def _bars(b, key):
    x = np.asarray(b[key], float)
    if x.ndim != 3:
        raise ValueError(f"{key} 应为 (T, N, B) 的日内网格")
    return x


# ---------------- E4 盘中资金反应（方向 0：卡片用于买卖点和对 E1、E2 的确认，没有给方向） ----------------

def e4_price_impact(b):
    """单位成交额的价格冲击：当天各根 |对数收益| / 成交额 的均值（×1e8，即每亿元成交的价格变动）。"""
    c = _bars(b, "bar_close")
    o = _bars(b, "bar_open")
    amt = _bars(b, "bar_amount")
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(amt > 0, np.abs(np.log(c / o)) / amt * 1e8, np.nan)
    x = np.where(np.isfinite(x), x, np.nan)
    with warnings.catch_warnings():                 # 当天没有成交的股票：整行 NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=2)


def e4_tail_strength(b):
    """尾盘 30 分钟强弱：收盘价 / 14:30 那根开盘价 − 1。"""
    c = _bars(b, "bar_close")
    o = _bars(b, "bar_open")
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[:, :, -1] / o[:, :, -TAIL_BARS] - 1


def e4_vwap_dev(b):
    """收盘价相对当天 VWAP（成交额 / 成交量）的偏离。"""
    c = _bars(b, "bar_close")
    amt = _bars(b, "bar_amount").sum(axis=2)
    vol = _bars(b, "bar_vol").sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(vol > 0, c[:, :, -1] / (amt / vol) - 1, np.nan)


def e4_close_auction(b):
    """收盘集合竞价方向：最后一根（含集合竞价）的收益 = 收盘 / 最后一根开盘 − 1。
    5 分钟线无法把 14:57 以后的竞价单独分出来，R2 若有 1 分钟线再细化。"""
    c = _bars(b, "bar_close")
    o = _bars(b, "bar_open")
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[:, :, -1] / o[:, :, -1] - 1


# ---------------- E5 试探性拉升（方向 0，卡片原文） ----------------

def e5_probe_flag(b):
    """试盘日：日内最高价比开盘高 ≥ 4%，收盘比日内最高回落 ≥ 3%，当天成交量是前 5 日均量的 1.2–2.5 倍（小幅放量）。
    日内最高、开盘、收盘取自 5 分钟线（也可以用 daily）；只用第 t 天及以前的数据。"""
    o = _bars(b, "bar_open")[:, :, 0]
    h = _bars(b, "bar_high").max(axis=2)
    c = _bars(b, "bar_close")[:, :, -1]
    v = _bars(b, "bar_vol").sum(axis=2)
    prev5 = np.full_like(v, np.nan)
    for t in range(5, v.shape[0]):
        prev5[t] = v[t - 5:t].mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        up = h / o - 1 >= E5_PROBE_UP
        fade = c / h - 1 <= E5_PROBE_FADE
        vr = v / prev5
        flag = up & fade & (vr >= E5_VOL_LO) & (vr <= E5_VOL_HI)
    return np.where(np.isfinite(prev5) & np.isfinite(o) & np.isfinite(c), flag.astype(float), np.nan)


DEFINITIONS = {
    "E4": ("e4_price_impact", "e4_tail_strength", "e4_vwap_dev", "e4_close_auction"),
    "E5": ("e5_probe_flag",),
}
