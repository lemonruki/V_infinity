# -*- coding: utf-8 -*-
"""首批量价特征（只依赖 load_base + augment_base 已有的网格）。

用到的网格：
- chfq / ohfq：后复权收盘价 / 开盘价（load_base）
- amount：成交额，单位元（augment_base，已从千元换算）
- total_mv：总市值，单位万元（augment_base）

所有滚动计算都只往回看（pandas rolling 默认右对齐），min_periods 取窗口的 80%。
日内结构类特征（5 分钟线）、资金筹码类、事件类，在对应数据就位后另开文件登记。
"""
import numpy as np
import pandas as pd

from .registry import register


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _logret(px):
    p = _df(px)
    return np.log(p / p.shift(1))


def _roll(df, w, how):
    r = df.rolling(w, min_periods=max(2, int(w * 0.8)))
    return getattr(r, how)().to_numpy()


def _mom(base, L):
    c = _df(base["chfq"])
    return (c / c.shift(L) - 1.0).to_numpy()


for _L, _sp in ((5, -1), (20, -1), (60, -1), (120, 1)):
    register(f"mom_{_L}", "price_volume",
             f"{_L} 日收益；A 股短期偏反转、中长期偏动量（事先假设，待检验）",
             ("chfq",), _L, sign_prior=_sp)(lambda b, L=_L: _mom(b, L))


@register("rev_1", "price_volume", "前一日收益，短期反转", ("chfq",), 1, -1)
def rev_1(b):
    return _mom(b, 1)


@register("vol_20", "price_volume", "20 日波动率，低波动异象", ("chfq",), 21, -1)
def vol_20(b):
    return _roll(_logret(b["chfq"]), 20, "std")


@register("vol_60", "price_volume", "60 日波动率，低波动异象", ("chfq",), 61, -1)
def vol_60(b):
    return _roll(_logret(b["chfq"]), 60, "std")


@register("downside_vol_20", "price_volume", "20 日下行波动（min(r,0) 的标准差），下行风险厌恶",
          ("chfq",), 21, -1)
def downside_vol_20(b):
    r = _logret(b["chfq"])
    return _roll(r.where(r < 0, 0.0).where(r.notna()), 20, "std")


@register("skew_20", "price_volume", "20 日收益偏度，彩票型偏好被高估",
          ("chfq",), 21, -1)
def skew_20(b):
    return _roll(_logret(b["chfq"]), 20, "skew")


@register("max_ret_20", "price_volume", "20 日最大单日涨幅，彩票效应（MAX）",
          ("chfq",), 21, -1)
def max_ret_20(b):
    return _roll(_logret(b["chfq"]), 20, "max")


@register("amihud_20", "price_volume", "Amihud 非流动性，流动性溢价",
          ("chfq", "amount"), 21, 1)
def amihud_20(b):
    r = _logret(b["chfq"]).abs()
    amt = _df(b["amount"]).where(lambda x: x > 0)
    return _roll(r / amt * 1e8, 20, "mean")


@register("turnover_20", "price_volume", "20 日平均换手（成交额/总市值），高换手被高估",
          ("amount", "total_mv"), 20, -1)
def turnover_20(b):
    t = _df(b["amount"]) / (_df(b["total_mv"]) * 1e4)
    return _roll(t, 20, "mean")


@register("turn_shock", "price_volume", "5 日成交额相对 60 日均值，放量后偏反转",
          ("amount",), 60, -1)
def turn_shock(b):
    a = _df(b["amount"]).where(lambda x: x > 0)     # 停牌日成交额为 0 → 视为缺失
    return _roll(a, 5, "mean") / _roll(a, 60, "mean")


@register("log_mv", "price_volume", "对数总市值，小市值效应", ("total_mv",), 0, -1)
def log_mv(b):
    mv = np.asarray(b["total_mv"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mv > 0, np.log(mv), np.nan)


@register("overnight_20", "price_volume",
          "20 日平均隔夜收益（开盘/前收），A 股隔夜与日内收益常反向",
          ("chfq", "ohfq"), 21, -1)
def overnight_20(b):
    o, c = _df(b["ohfq"]), _df(b["chfq"])
    return _roll(np.log(o / c.shift(1)), 20, "mean")


@register("intraday_20", "price_volume", "20 日平均日内收益（收盘/开盘）",
          ("chfq", "ohfq"), 20, 0)
def intraday_20(b):
    o, c = _df(b["ohfq"]), _df(b["chfq"])
    return _roll(np.log(c / o), 20, "mean")


@register("price_pos_60", "price_volume", "收盘价在 60 日高低区间里的位置",
          ("chfq",), 60, 0)
def price_pos_60(b):
    c = _df(b["chfq"])
    hi, lo = _roll(c, 60, "max"), _roll(c, 60, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c.to_numpy() - lo) / (hi - lo)
