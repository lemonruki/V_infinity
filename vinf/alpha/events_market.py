# -*- coding: utf-8 -*-
"""R1c2：候选卡 E10–E13 的事件定义，输出给 C4 event_study（E14 只有特征，没有事件）。

E10、E11、E13 的条件用 base 里已经按 PIT 规则对齐的网格判断，决策日就是网格所在的行；
E12 直接用 PITGrids 的回购预案公告（决策日 = 公告日的下一个交易日）。
"""
import numpy as np
import pandas as pd

from . import features_market as FM
from .events_behavior import events_from_mask

E11_MIN_N, E11_MULT = 10, 3.0      # 近 20 日调研机构 ≥ 10 家，且 ≥ 此前 20 日平均的 3 倍
E13_MIN_N, E13_W = 2, 5            # 5 个交易日内深度折价大宗交易 ≥ 2 笔


def e10_events(base):
    """E10 高位炸板：features_market.e10_high_break_flag 为 1 的股票-日。"""
    return events_from_mask(base, FM.e10_high_break_flag(base) == 1)


def e11_events(base, refractory=20):
    """E11 调研骤增：近 20 日调研机构数 ≥ E11_MIN_N，且 ≥ 此前 120 日的 20 日平均 × E11_MULT；
    同一股票 20 个交易日内只算第一次。"""
    n = np.nan_to_num(np.asarray(base["surv_inst_n"], float))
    n20 = pd.DataFrame(n).rolling(FM.E11_W, min_periods=1).sum().to_numpy()
    prior = pd.DataFrame(n).rolling(FM.E11_BASE, min_periods=FM.E11_BASE).sum().to_numpy()
    avg = np.full_like(prior, np.nan)
    avg[FM.E11_W:] = prior[:-FM.E11_W] * FM.E11_W / FM.E11_BASE
    with np.errstate(invalid="ignore"):
        m = (n20 >= E11_MIN_N) & (n20 >= E11_MULT * avg)
    return events_from_mask(base, m, magnitude=n20, refractory=refractory)


def e12_events(g):
    """E12 回购预案：每次预案公告一个事件；magnitude = 计划回购金额（元）。"""
    ev = g.repurchase_events()
    return pd.DataFrame({"code": np.asarray(g.codes, dtype=object)[ev["j"].to_numpy(int)],
                         "ann_date": ev["ann"].to_numpy(), "magnitude": ev["planned_amt"].to_numpy(float)})


def e13_events(base, refractory=20):
    """E13 连续深度折价大宗交易：5 个交易日内深度折价（≥ 5%）≥ 2 笔；同一股票 20 个交易日内只算第一次。"""
    n = np.nan_to_num(np.asarray(base["ev_block_deep_n"], float))
    s = pd.DataFrame(n).rolling(E13_W, min_periods=1).sum().to_numpy()
    return events_from_mask(base, s >= E13_MIN_N, magnitude=s, refractory=refractory)
