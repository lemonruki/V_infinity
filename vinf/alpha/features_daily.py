# -*- coding: utf-8 -*-
"""C3d daily_basic 类与涨停生态类特征。

每个特征的 sign_prior 和经济学理由在登记时事先写定（2026-10-12），之后不改。
预期方向是**事先假设**，不是检验结论。

用到的网格（都是 close_t：t 日收盘后发布，第 t 行用 t 日数据）：
- turnover_rate（%）、volume_ratio（倍）、pe_ttm、pb、circ_mv（万元）：daily_basic；
- close_lu（收盘涨停，base）、traded（base）；
- touch_lu：盘中最高价触及涨停价（1/0），来自 daily.high 与 stk_limit.up_limit；
- ll_fd_amount：涨停封单金额（元），只来自 limit_list_d 中 limit='U' 的行（非涨停股当天没有，按 0 计）；
  炸板（Z）、跌停（D）行不混进来。炸板次数用 touch_lu 与 close_lu 判断，不读跌停。
"""
import numpy as np
import pandas as pd

from .registry import register

WAN = 1e4


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _rmean(x, w):
    return _df(x).rolling(w, min_periods=max(2, int(w * 0.8))).mean().to_numpy()


def _rsum_events(flag, traded, w):
    """过去 w 个交易日（日历行）里事件发生的次数；当天无行情记 NaN。"""
    f = np.where(np.asarray(traded, bool), np.asarray(flag, float), np.nan)
    s = _df(np.nan_to_num(f)).rolling(w, min_periods=w).sum().to_numpy()
    return np.where(np.asarray(traded, bool), s, np.nan)


def _ts_pctl(x, w, min_obs):
    """时序分位：今天的值在本股过去 w 行有效值中的分位（0–1，含今天）；只用正值。"""
    v = np.asarray(x, dtype=float)
    v = np.where(v > 0, v, np.nan)
    return _df(v).rolling(w, min_periods=min_obs).rank(pct=True).to_numpy()


# ---------------- daily_basic：换手、量比、估值分位 ----------------

@register("turnover_rate_20", "price_volume",
          "20 日平均换手率（daily_basic）；换手过高代表投机与关注度过剩，后续收益偏低",
          ("turnover_rate",), 20, sign_prior=-1)
def turnover_rate_20(b):
    return _rmean(b["turnover_rate"], 20)


@register("volume_ratio_5", "price_volume",
          "5 日平均量比；短期放量吸引注意力买入，事后偏反转",
          ("volume_ratio",), 5, sign_prior=-1)
def volume_ratio_5(b):
    return _rmean(b["volume_ratio"], 5)


@register("pe_pctl_250", "fundamental",
          "市盈率（TTM）在本股过去 250 日中的分位；相对自身历史越贵，后续均值回归压力越大（亏损股不计）",
          ("pe_ttm",), 250, sign_prior=-1)
def pe_pctl_250(b):
    return _ts_pctl(b["pe_ttm"], 250, 200)


@register("pb_pctl_250", "fundamental",
          "市净率在本股过去 250 日中的分位；相对自身历史越贵，后续均值回归压力越大",
          ("pb",), 250, sign_prior=-1)
def pb_pctl_250(b):
    return _ts_pctl(b["pb"], 250, 200)


# ---------------- 涨停生态：连板、涨停频率、炸板、封单 ----------------

@register("lu_streak", "event",
          "截至当日的连续涨停天数（停牌日跳过）；连板后情绪过热，可买入的样本后续偏回落",
          ("close_lu", "traded"), 1, sign_prior=-1)
def lu_streak(b):
    lu = np.asarray(b["close_lu"], bool)
    tr = np.asarray(b["traded"], bool)
    T, N = lu.shape
    out = np.full((T, N), np.nan)
    cur = np.zeros(N)
    for t in range(T):
        cur = np.where(tr[t], np.where(lu[t], cur + 1, 0.0), cur)   # 停牌日保持计数
        out[t] = np.where(tr[t], cur, np.nan)
    return out


@register("lu_count_20", "event",
          "过去 20 日收盘涨停次数；频繁涨停代表游资炒作，热度消退后偏弱",
          ("close_lu", "traded"), 20, sign_prior=-1)
def lu_count_20(b):
    return _rsum_events(b["close_lu"], b["traded"], 20)


@register("lu_break_20", "event",
          "过去 20 日炸板次数（盘中触及涨停但收盘未封住）；封不住说明涨停价上抛压大，后续偏弱",
          ("touch_lu", "close_lu", "traded"), 20, sign_prior=-1)
def lu_break_20(b):
    brk = (np.nan_to_num(np.asarray(b["touch_lu"], float)) == 1) & ~np.asarray(b["close_lu"], bool)
    return _rsum_events(brk, b["traded"], 20)


@register("lu_seal_5", "event",
          "过去 5 日涨停封单金额合计占流通市值；封单越大说明涨停价上买盘越坚决，短期偏延续",
          ("ll_fd_amount", "circ_mv", "traded"), 5, sign_prior=1)
def lu_seal_5(b):
    tr = np.asarray(b["traded"], bool)
    fd = np.where(tr, np.nan_to_num(np.asarray(b["ll_fd_amount"], float)), np.nan)  # 非涨停日 = 0
    s = _df(fd).rolling(5, min_periods=4).sum().to_numpy()
    mv = np.asarray(b["circ_mv"], float) * WAN
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tr & (mv > 0), s / mv, np.nan)
