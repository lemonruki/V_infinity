# -*- coding: utf-8 -*-
"""C3b 资金筹码类特征：融资融券与资金流（输入网格来自 vinf/data/pit_grids.py）。

每个特征的 sign_prior 和经济学理由在登记时事先写定（2026-10-12），之后不改。
预期方向是**事先假设**，不是检验结论。

用到的网格与单位：
- margin_rzye_lag / margin_rzmre_lag：融资余额 / 融资买入额，元（SCHEMA 2026-10-12 更正）；沪市第 t 行是 t-1 日、
  深市是 t-2 日的数据（PIT 规则 1）。
- mf_<side>_<size>_amount：资金流分档买卖额，万元，close_t（规则 2）。sm/lg/elg = 小单/大单/特大单。
- amount：成交额，元；circ_mv：流通市值，万元（close_t）。
换算：万元 × 1e4 = 元。

已知近似：融资网格比 amount 晚 1–2 个交易日。凡是用融资额除以成交额的特征都用 20 日窗口的
合计相除，1–2 天的错位在 20 日窗口里影响很小；不在单日上相除。
"""
import numpy as np
import pandas as pd

from .registry import register

WAN = 1e4                      # 万元 → 元


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _rsum(x, w):
    """往回看的 w 日合计；窗口内有效值少于 80% 记为 NaN。"""
    return _df(x).rolling(w, min_periods=max(2, int(w * 0.8))).sum().to_numpy()


def _pos(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, x, np.nan)


def _logchg(x, k):
    a = _df(_pos(x))
    return np.log(a / a.shift(k)).to_numpy()


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(num, float) / _pos(den)


# ---------------- 融资融券 ----------------

@register("margin_bal_chg_5", "flow_chips",
          "5 日融资余额对数变化；杠杆资金短期快速加仓多为追涨，拥挤后偏反转",
          ("margin_rzye_lag",), 7, sign_prior=-1)
def margin_bal_chg_5(b):
    return _logchg(b["margin_rzye_lag"], 5)


@register("margin_bal_chg_20", "flow_chips",
          "20 日融资余额对数变化；杠杆资金中期持续加仓代表乐观情绪累积，事后偏反转",
          ("margin_rzye_lag",), 22, sign_prior=-1)
def margin_bal_chg_20(b):
    return _logchg(b["margin_rzye_lag"], 20)


@register("margin_buy_share_20", "flow_chips",
          "20 日融资买入额占成交额比例；杠杆买盘占比高说明交易拥挤，后续收益偏低",
          ("margin_rzmre_lag", "amount"), 22, sign_prior=-1)
def margin_buy_share_20(b):
    return _ratio(_rsum(b["margin_rzmre_lag"], 20),                     # 两者都是元
                  _rsum(b["amount"], 20))


@register("margin_crowding", "flow_chips",
          "融资余额占流通市值比例（拥挤度）；杠杆持仓越重，去杠杆时抛压越大",
          ("margin_rzye_lag", "circ_mv"), 2, sign_prior=-1)
def margin_crowding(b):
    return _ratio(b["margin_rzye_lag"], np.asarray(b["circ_mv"], float) * WAN)   # 元 ÷ 元


# ---------------- 资金流 ----------------

def _net(b, sizes):
    tot = 0.0
    for s in sizes:
        tot = tot + (np.asarray(b[f"mf_buy_{s}_amount"], float)
                     - np.asarray(b[f"mf_sell_{s}_amount"], float))
    return tot * WAN                                          # 元


_LG = ("mf_buy_lg_amount", "mf_sell_lg_amount", "mf_buy_elg_amount", "mf_sell_elg_amount")


@register("mf_large_net_5", "flow_chips",
          "5 日大单+特大单净流入占成交额；大额委托更可能来自有信息优势的资金",
          (*_LG, "amount"), 5, sign_prior=1)
def mf_large_net_5(b):
    return _ratio(_rsum(_net(b, ("lg", "elg")), 5), _rsum(b["amount"], 5))


@register("mf_large_net_20", "flow_chips",
          "20 日大单+特大单净流入占成交额；有信息优势的资金持续净买入",
          (*_LG, "amount"), 20, sign_prior=1)
def mf_large_net_20(b):
    return _ratio(_rsum(_net(b, ("lg", "elg")), 20), _rsum(b["amount"], 20))


@register("mf_elg_net_5", "flow_chips",
          "5 日特大单净流入占成交额；最大档委托最接近机构行为，信息含量最高",
          ("mf_buy_elg_amount", "mf_sell_elg_amount", "amount"), 5, sign_prior=1)
def mf_elg_net_5(b):
    return _ratio(_rsum(_net(b, ("elg",)), 5), _rsum(b["amount"], 5))


@register("mf_small_net_20", "flow_chips",
          "20 日小单净流入占成交额；小单多为散户噪声交易，散户集中买入的股票后续偏弱",
          ("mf_buy_sm_amount", "mf_sell_sm_amount", "amount"), 20, sign_prior=-1)
def mf_small_net_20(b):
    return _ratio(_rsum(_net(b, ("sm",)), 20), _rsum(b["amount"], 20))
