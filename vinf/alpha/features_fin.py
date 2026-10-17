# -*- coding: utf-8 -*-
"""C3c 十大股东与财报特征（输入网格来自 vinf/data/pit_grids.py 的 top10 / fin_metrics）。

每个特征的 sign_prior 和经济学理由在登记时事先写定（2026-10-12；top10 两个按审查方裁定改为 0），之后不改。
预期方向是**事先假设**，不是检验结论。

网格口径（详见 docs/SCHEMA.md 第六节）：
- top10_ratio / top10_ratio_chg：前十大股东持股比例合计（%）及较上一已公告报告期的变化
  （百分点）；首次公告日的下一个交易日起可用。
- fin_<ni|rev>_yoy：归母净利润 / 营业收入的累计口径同比；fin_<ni|rev>_sue：季节性随机游走 SUE。
  按公告日（f_ann_date 优先）的下一个交易日起可用；更正从更正公告的下一个交易日起进入计算。
这些都是“最近一次公告后的状态”，两次公告之间保持不变，所以预热（lookback）记 0。
"""
import numpy as np

from .registry import register


def _grid(b, key):
    return np.asarray(b[key], dtype=float)


# ---------------- 十大股东 ----------------

@register("top10_conc", "flow_chips",
          "前十大股东持股比例合计（股权集中度）；文献结论不一，事先不设方向",
          ("top10_ratio",), 0, sign_prior=0)
def top10_conc(b):
    return _grid(b, "top10_ratio")


@register("top10_conc_chg", "flow_chips",
          "前十大股东合计持股较上一报告期的变化；文献结论不一，事先不设方向",
          ("top10_ratio_chg",), 0, sign_prior=0)
def top10_conc_chg(b):
    return _grid(b, "top10_ratio_chg")


# ---------------- 财报：增速与业绩超预期 ----------------

@register("ni_yoy", "fundamental",
          "归母净利润累计同比；盈利增长的信息被市场逐步吸收，存在盈利动量",
          ("fin_ni_yoy",), 0, sign_prior=1)
def ni_yoy(b):
    return _grid(b, "fin_ni_yoy")


@register("rev_yoy", "fundamental",
          "营业收入累计同比；收入增长更难被会计手段操纵，反映真实需求扩张",
          ("fin_rev_yoy",), 0, sign_prior=1)
def rev_yoy(b):
    return _grid(b, "fin_rev_yoy")


@register("sue_ni", "fundamental",
          "归母净利润 SUE（季节性随机游走）；业绩超预期后股价反应不足，公告后漂移（PEAD）",
          ("fin_ni_sue",), 0, sign_prior=1)
def sue_ni(b):
    return _grid(b, "fin_ni_sue")


@register("sue_rev", "fundamental",
          "营业收入 SUE（季节性随机游走）；收入超预期同样存在公告后漂移，且比利润更难粉饰",
          ("fin_rev_sue",), 0, sign_prior=1)
def sue_rev(b):
    return _grid(b, "fin_rev_sue")
