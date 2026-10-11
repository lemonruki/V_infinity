# -*- coding: utf-8 -*-
"""R1c：资金行为类候选卡 E1–E3 的特征（卡片见 docs/ALPHA_CANDIDATES.md，登记见 vinf/alpha/cards.py）。

事先方向照卡片写定：E1 −（冲高回落之后超额为负）；E2 +（低位吸筹之后超额为正）；
E3 机构席位净买入 +、游资席位净买入 −。参数（窗口、门槛）都只取一个值，写在下面的常量里，见 D-R1c-1。
所有截面统计（分位、排名）只用当天这一行，时序统计只用过去的行，截断一致。
"""
import warnings

import numpy as np
import pandas as pd

from .registry import register

# E1 冲高回落
E1_N, E1_TOP, E1_VR, E1_SHADOW, E1_GAP = 10, 0.02, 3.0, 0.5, 0.02
# E2 低位吸筹
E2_VOL_W, E2_VOL_PCTL, E2_FLAT_W, E2_FLAT, E2_AMT_LO, E2_AMT_HI, E2_K = 60, 0.2, 20, 0.05, 1.2, 2.0, 5
# E3 龙虎榜
E3_W = 5


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _shift(x, k):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def _row_quantile(x, ok, q):
    with warnings.catch_warnings():                    # 没有有效值的行（窗口初期）为 NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(np.where(ok, x, np.nan), q, axis=1)


# ---------------- E1 冲高回落（−） ----------------

def e1_flag(b):
    """t 日同时满足：E1_N 日涨幅在当天有行情的股票里位于前 E1_TOP；量比 ≥ E1_VR；
    并且当天出现长上影线（上影线 ≥ 全天振幅的 E1_SHADOW）或高开低走（开盘 ≥ 昨收 × (1+E1_GAP) 且收盘 < 开盘）。
    当天无行情或数据不全为 NaN，其余 1/0。"""
    tr = np.asarray(b["traded"], bool)
    c = np.asarray(b["chfq"], float)
    ret = c / _shift(c, E1_N) - 1
    ok = tr & np.isfinite(ret)
    thr = _row_quantile(ret, ok, 1 - E1_TOP)[:, None]
    hi, lo = np.asarray(b["raw_high"], float), np.asarray(b["raw_low"], float)
    op, cl = np.asarray(b["raw_open"], float), np.asarray(b["raw_close"], float)
    prev = _shift(cl, 1)
    rng = hi - lo
    with np.errstate(invalid="ignore"):
        shadow = (rng > 0) & ((hi - np.maximum(op, cl)) >= E1_SHADOW * rng)
        fade = (op >= prev * (1 + E1_GAP)) & (cl < op)
        flag = (ret >= thr) & (np.asarray(b["volume_ratio"], float) >= E1_VR) & (shadow | fade)
    full = ok & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(op) & np.isfinite(cl)
    return np.where(full, flag.astype(float), np.nan)


@register("e1_spike_fade", "event",
          "E1：10 日涨幅全市场前 2%、量比 ≥ 3，当天长上影线或高开低走（冲高回落）；"
          "短期过热叠加抛压显现，之后 5–20 天超额为负",
          ("chfq", "traded", "volume_ratio", "raw_high", "raw_low", "raw_open", "raw_close"),
          E1_N + 1, sign_prior=-1)
def e1_spike_fade(b):
    return e1_flag(b)


# ---------------- E2 低位吸筹（+） ----------------

def e2_flag(b):
    """t 日同时满足（都只用 t 日及以前）：
    60 日收益波动率在当天截面的后 E2_VOL_PCTL；20 日涨跌幅绝对值 ≤ E2_FLAT（价格基本不动）；
    20 日平均成交额 / 60 日平均成交额在 [E2_AMT_LO, E2_AMT_HI]（温和放量）；
    最近 E2_K 天大单 + 特大单每天都净流入；最新已知的股东户数比上一期减少。"""
    tr = np.asarray(b["traded"], bool)
    c = np.asarray(b["chfq"], float)
    r = np.log(c / _shift(c, 1))
    vol = _df(r).rolling(E2_VOL_W, min_periods=E2_VOL_W).std().to_numpy()
    ok = tr & np.isfinite(vol)
    pct = _df(np.where(ok, vol, np.nan)).rank(axis=1, pct=True).to_numpy()
    flat = np.abs(c / _shift(c, E2_FLAT_W) - 1) <= E2_FLAT
    amt = np.asarray(b["amount"], float)
    a20 = _df(amt).rolling(20, min_periods=20).mean().to_numpy()
    a60 = _df(amt).rolling(60, min_periods=60).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ar = a20 / a60
    net = sum(np.asarray(b[f"mf_buy_{s}_amount"], float) - np.asarray(b[f"mf_sell_{s}_amount"], float)
              for s in ("lg", "elg"))
    pos = _df((net > 0).astype(float)).rolling(E2_K, min_periods=E2_K).min().to_numpy()
    hold = np.asarray(b["holder_num_chg"], float)
    with np.errstate(invalid="ignore"):
        flag = (pct <= E2_VOL_PCTL) & flat & (ar >= E2_AMT_LO) & (ar <= E2_AMT_HI) & (pos == 1) & (hold < 0)
    return np.where(ok & np.isfinite(ar), flag.astype(float), np.nan)


@register("e2_quiet_accum", "event",
          "E2：低波动、价格横盘、温和放量、大单连续净流入、股东户数减少同时出现（低位吸筹）；"
          "知情资金在不推高价格的情况下收集筹码，之后 20–60 天超额为正",
          ("chfq", "traded", "amount", "mf_buy_lg_amount", "mf_sell_lg_amount",
           "mf_buy_elg_amount", "mf_sell_elg_amount", "holder_num_chg"),
          E2_VOL_W + 1, sign_prior=1)
def e2_quiet_accum(b):
    return e2_flag(b)


@register("e2_holder_drop", "event",
          "E2：最新已知股东户数相对上一期的减少幅度（−户数变化率）；户数减少说明筹码向少数人集中",
          ("holder_num_chg",), 0, sign_prior=1)
def e2_holder_drop(b):
    return -np.asarray(b["holder_num_chg"], float)


# ---------------- E3 龙虎榜席位（机构 +，游资 −） ----------------

def _lhb_share(b, key):
    num = _df(np.nan_to_num(np.asarray(b[key], float))).rolling(E3_W, min_periods=1).sum().to_numpy()
    den = _df(np.nan_to_num(np.asarray(b["amount"], float))).rolling(E3_W, min_periods=1).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


@register("e3_inst_net_5", "flow_chips",
          "E3：5 日内龙虎榜机构席位净买入占成交额比例；机构上榜买入代表有研究支撑的需求，之后偏正",
          ("lhb_inst_net", "amount"), E3_W, sign_prior=1)
def e3_inst_net_5(b):
    return _lhb_share(b, "lhb_inst_net")


@register("e3_hot_net_5", "flow_chips",
          "E3：5 日内龙虎榜游资（非机构营业部）净买入占成交额比例；游资接力推高的价格之后偏反转",
          ("lhb_hot_net", "amount"), E3_W, sign_prior=-1)
def e3_hot_net_5(b):
    return _lhb_share(b, "lhb_hot_net")
