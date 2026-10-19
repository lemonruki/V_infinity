# -*- coding: utf-8 -*-
"""因子库测试用的合成 base：make_synth_base 的价格网格 + 原价最高 / 最低价（truth）+ 成交量 raw_vol（手）。
不走 PITGrids（快）；网格口径与 PITGrids.daily_hl / daily_vol 相同：停牌日 NaN。"""
import numpy as np

from synth_base import make_synth_base


def make_lib_base(T=320, N=80, seed=5, start="2020-01-02"):
    base, truth = make_synth_base(T=T, N=N, seed=seed, start=start)
    tr = np.asarray(base["traded"], bool)
    nan = np.full((T, N), np.nan)
    base["raw_high"] = np.where(tr, truth["high"], nan)
    base["raw_low"] = np.where(tr, truth["low"], nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        base["raw_vol"] = np.where(tr, np.asarray(base["amount"], float) / np.asarray(base["raw_close"], float)
                                   / 100.0, nan)
    return base
