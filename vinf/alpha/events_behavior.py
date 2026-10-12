# -*- coding: utf-8 -*-
"""R1c：资金行为类候选卡 E1–E3 的事件定义，输出给 C4 event_study。

E1、E2 的条件在 t 日收盘就能判断（close_t），决策日就是 t；E3 的龙虎榜网格已经落在
“上榜日的下一个交易日”那一行（PITGrids.lhb），决策日就是那一行。
event_study 把 ann_date 的下一个交易日当作决策日，所以这里统一把 ann_date 写成决策日的前一个交易日。
"""
import numpy as np
import pandas as pd

from . import features_behavior as FB

E3_KINDS = ("inst_buy", "hot_buy")


def events_from_mask(base, mask, magnitude=None, refractory=0):
    """mask[t, j] 为真的格 → 决策日 t 的事件（第 0 行没有前一个交易日，跳过）。
    refractory > 0 时，同一股票一次事件之后 refractory 行内的再次触发不算新事件。"""
    d = list(base["dates"])
    codes = np.asarray(base["codes"]).astype(str)
    m = np.asarray(mask, bool).copy()
    m[0] = False
    rows = []
    for j in range(m.shape[1]):
        last = -10 ** 9
        for t in np.flatnonzero(m[:, j]):
            if t - last < max(refractory, 1):
                continue
            last = t
            rows.append((codes[j], d[t - 1], d[t], np.nan if magnitude is None else float(magnitude[t, j])))
    return pd.DataFrame(rows, columns=["code", "ann_date", "decision_date", "magnitude"])


def e1_events(base):
    """E1 冲高回落：features_behavior.e1_flag 为 1 的股票-日。"""
    return events_from_mask(base, FB.e1_flag(base) == 1)


def e2_events(base, refractory=20):
    """E2 低位吸筹：e2_flag 为 1 的股票-日；同一股票 20 个交易日内只算第一次。"""
    return events_from_mask(base, FB.e2_flag(base) == 1, refractory=refractory)


def e3_events(base, kind):
    """E3 龙虎榜：inst_buy = 机构席位净买入 > 0；hot_buy = 游资席位净买入 > 0。
    base 里要有 PITGrids.lhb() 的网格（已经落在上榜日的下一个交易日）。"""
    if kind not in E3_KINDS:
        raise ValueError(f"E3 只有 {E3_KINDS}")
    g = np.asarray(base["lhb_inst_net" if kind == "inst_buy" else "lhb_hot_net"], float)
    with np.errstate(invalid="ignore"):
        return events_from_mask(base, g > 0, magnitude=g)
