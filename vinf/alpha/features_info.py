# -*- coding: utf-8 -*-
"""R1b：信息面候选卡 E6–E9 的特征（卡片定义见 docs/ALPHA_CANDIDATES.md；卡片登记见 vinf/alpha/cards.py）。

事先方向照卡片写定，不调整：E6 +、E7 +（增持为正）、E8 −、E9 −。
输入网格都来自 vinf/data/pit_grids.py，PIT 规则见那里的表格：
- ev_fcst_up、ev_yoy_ann、ev_insider_net：只在公告日的下一个交易日（事件行）有值；
- unlock_ahead_ratio：只汇总已公告、且解禁日落在 [今天 − 7 天, 今天 + 30 天] 的解禁；
- margin_rzye_lag、circ_mv：C3a / C3b 已有。
"""
import numpy as np
import pandas as pd

from .registry import register


def _df(x):
    return pd.DataFrame(np.asarray(x, dtype=float))


def _last_within(ev, w):
    """过去 w 行（含今天）里最近一次事件的值；没有事件为 NaN。"""
    return _df(ev).ffill(limit=w - 1).to_numpy()


def _sum_within(ev, w):
    """过去 w 行（含今天）里事件值之和；没有事件为 0（“没有增减持”本身是信息）。"""
    return _df(np.nan_to_num(np.asarray(ev, float))).rolling(w, min_periods=1).sum().to_numpy()


# ---------------- E6 业绩超预期漂移（+） ----------------

@register("e6_fcst_upgrade_60", "event",
          "E6：60 日内最近一次业绩预告相对同期上一次预告的上修幅度（百分点）；"
          "预告上修是管理层释放的超预期信息，市场反应不足，公告后 20–60 天正向漂移",
          ("ev_fcst_up",), 60, sign_prior=1)
def e6_fcst_upgrade_60(b):
    return _last_within(b["ev_fcst_up"], 60)


@register("e6_yoy_ann_60", "event",
          "E6：60 日内最近一次业绩预告（下限）或快报的归母净利润同比（%）；"
          "大幅超过去年同期的业绩，公告后存在盈余公告漂移",
          ("ev_yoy_ann",), 60, sign_prior=1)
def e6_yoy_ann_60(b):
    return _last_within(b["ev_yoy_ann"], 60)


# ---------------- E7 重要股东增减持（增持 +，减持 −） ----------------

@register("e7_insider_net_60", "event",
          "E7：60 日内公告的董监高与大股东增减持合计（占流通股本 %，增持为正）；"
          "内部人掌握更多信息，增持看好、减持看空",
          ("ev_insider_net",), 60, sign_prior=1)
def e7_insider_net_60(b):
    return _sum_within(b["ev_insider_net"], 60)


# ---------------- E8 限售股解禁（−） ----------------

@register("e8_unlock_ahead", "event",
          "E8：已公告、在今天前 7 天到后 30 天（自然日）内解禁的比例合计（占公告前一交易日流通盘 %）；"
          "解禁带来潜在供给，解禁前后承压",
          ("unlock_ahead_ratio",), 0, sign_prior=-1, version="2")
def e8_unlock_ahead(b):
    return np.asarray(b["unlock_ahead_ratio"], float)


# ---------------- E9 融资拥挤（−） ----------------

def _crowd(b):
    """融资余额（元，SCHEMA 2026-10-12 更正）÷ 流通市值（万元 × 1e4 = 元）。"""
    mv = np.asarray(b["circ_mv"], float) * 1e4
    return np.where(mv > 0, np.asarray(b["margin_rzye_lag"], float) / np.where(mv > 0, mv, 1.0), np.nan)


@register("e9_crowd_chg_10", "flow_chips",
          "E9：融资余额占流通市值比例的 10 日变化（短期急升）；杠杆资金快速拥挤，之后反转",
          ("margin_rzye_lag", "circ_mv"), 12, sign_prior=-1)
def e9_crowd_chg_10(b):
    c = _crowd(b)
    out = np.full_like(c, np.nan)
    out[10:] = c[10:] - c[:-10]
    return out


@register("e9_crowd_pctl_250", "flow_chips",
          "E9：融资余额占流通市值比例在本股过去 250 日中的分位（历史高位）；拥挤处于高位，之后反转",
          ("margin_rzye_lag", "circ_mv"), 250, sign_prior=-1)
def e9_crowd_pctl_250(b):
    return _df(_crowd(b)).rolling(250, min_periods=200).rank(pct=True).to_numpy()
