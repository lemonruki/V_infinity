# -*- coding: utf-8 -*-
"""R1c2：候选卡 E10–E14 的特征（卡片见 docs/ALPHA_CANDIDATES.md，登记见 vinf/alpha/cards.py）。

事先方向照卡片写定：E10 封单强度 +（次日溢价）、高位炸板 −；E11 +；E12 +；E13 −；E14 方向 0（支撑或压力，
事先不设方向；衰减监控用 2020–2021 淘汰窗口冻结的方向，见 D-C7-2）。参数只取一个值，见 D-R1c2-1。
"""
import numpy as np
import pandas as pd

from .registry import register

WAN = 1e4
E10_HIGH = 3                      # 高位板：此前连续涨停 ≥ 3 天
E11_W, E11_BASE = 20, 120         # 近 20 日调研机构数 vs 此前 120 日的 20 日均值
E12_W = 60
E13_W = 20


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _rsum0(x, w):
    return _df(np.nan_to_num(np.asarray(x, float))).rolling(w, min_periods=1).sum().to_numpy()


def _shift(x, k):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def _streak(flag):
    """截至每一行（含）连续为真的天数。"""
    f = np.asarray(flag, bool)
    out = np.zeros(f.shape)
    run = np.zeros(f.shape[1])
    for t in range(f.shape[0]):
        run = np.where(f[t], run + 1, 0)
        out[t] = run
    return out


# ---------------- E10 涨停生态 ----------------

@register("e10_seal_ratio", "event",
          "E10：涨停当天封单金额占流通市值的比例（非涨停为 NaN）；封单越强说明买盘越坚决，次日溢价越高",
          ("ll_fd_amount", "circ_mv"), 0, sign_prior=1)
def e10_seal_ratio(b):
    mv = np.asarray(b["circ_mv"], float) * WAN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mv > 0, np.asarray(b["ll_fd_amount"], float) / mv, np.nan)


def e10_high_break_flag(b):
    """t 日盘中触及涨停但收盘没封住（炸板），且此前已连续收盘涨停 ≥ E10_HIGH 天（高位板）。"""
    cl = np.asarray(b["close_lu"], bool)
    prev_streak = _shift(_streak(cl), 1)
    touch = np.asarray(b["touch_lu"], float)
    tr = np.asarray(b["traded"], bool)
    with np.errstate(invalid="ignore"):
        flag = (touch == 1) & ~cl & (prev_streak >= E10_HIGH)
    return np.where(tr & np.isfinite(touch), flag.astype(float), np.nan)


@register("e10_high_break", "event",
          "E10：高位板（此前连续涨停 ≥ 3 天）当天炸板；接力资金撤退，之后风险集中释放",
          ("close_lu", "touch_lu", "traded"), E10_HIGH + 2, sign_prior=-1)
def e10_high_break(b):
    return e10_high_break_flag(b)


# ---------------- E11 机构调研（+） ----------------

@register("e11_surv_jump", "event",
          "E11：近 20 日调研机构数减去此前 120 日的 20 日平均；机构关注突然增加往往先于基本面信息被市场认识",
          ("surv_inst_n",), E11_W + E11_BASE, sign_prior=1)
def e11_surv_jump(b):
    n20 = _rsum0(b["surv_inst_n"], E11_W)
    base = _shift(_df(np.nan_to_num(np.asarray(b["surv_inst_n"], float)))
                  .rolling(E11_BASE, min_periods=E11_BASE).sum().to_numpy(), E11_W)
    return n20 - base * E11_W / E11_BASE


# ---------------- E12 回购（+） ----------------

@register("e12_repurchase_60", "event",
          "E12：60 日内公告的回购预案计划金额占总市值比例；回购是管理层认为低估的信号，也是实际的买盘",
          ("ev_repurchase_amt", "total_mv"), E12_W, sign_prior=1)
def e12_repurchase_60(b):
    mv = np.asarray(b["total_mv"], float) * WAN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mv > 0, _rsum0(b["ev_repurchase_amt"], E12_W) / mv, np.nan)


# ---------------- E13 大宗交易（−） ----------------

@register("e13_block_deep_20", "event",
          "E13：20 日内深度折价（≥ 5%）大宗交易金额占流通市值比例；大股东折价出货，二级市场承接压力大",
          ("ev_block_deep_amt", "circ_mv"), E13_W, sign_prior=-1)
def e13_block_deep_20(b):
    mv = np.asarray(b["circ_mv"], float) * WAN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mv > 0, _rsum0(b["ev_block_deep_amt"], E13_W) / mv, np.nan)


# ---------------- E14 筹码与成本线（方向 0） ----------------

@register("e14_winner_rate", "fundamental",
          "E14：获利盘比例（cyq_perf.winner_rate，前一交易日）；获利盘多可能是抛压，也可能是趋势，事先不设方向",
          ("cyq_winner_rate_lag",), 1, sign_prior=0)
def e14_winner_rate(b):
    return np.asarray(b["cyq_winner_rate_lag"], float)


@register("e14_cost_dev", "fundamental",
          "E14：收盘价相对平均成本（weight_avg，前一交易日）的偏离；成本线可能是支撑或压力，事先不设方向",
          ("raw_close", "cyq_weight_avg_lag"), 1, sign_prior=0)
def e14_cost_dev(b):
    w = np.asarray(b["cyq_weight_avg_lag"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 0, np.asarray(b["raw_close"], float) / w - 1, np.nan)


@register("e14_dense_dist", "fundamental",
          "E14：收盘价离成本密集区中心（cost_50pct）的距离，按 15%–85% 成本区间宽度标准化；"
          "接近密集区时支撑或压力最强，事先不设方向",
          ("raw_close", "cyq_cost_15pct_lag", "cyq_cost_50pct_lag", "cyq_cost_85pct_lag"), 1, sign_prior=0)
def e14_dense_dist(b):
    lo, mid, hi = (np.asarray(b[k], float) for k in ("cyq_cost_15pct_lag", "cyq_cost_50pct_lag",
                                                        "cyq_cost_85pct_lag"))
    width = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(width > 0, np.abs(np.asarray(b["raw_close"], float) - mid) / width, np.nan)
