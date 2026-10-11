# -*- coding: utf-8 -*-
"""A5 统一股票池模块（SYSTEM_GAPS_ALPHA_READY）。

一个函数 `universe(date, board, st_policy, risk_rule)` 返回当日可交易股票集合。
Engine2 的 plan_day 和因子研究都调用本函数，不再各自实现。

参数：
  date: 交易日期 YYYYMMDD
  board: "main" / "chinext" / "star" / "all"（不含北交所）
  st_policy: "exclude_all" / "exclude_star" / "include_all"
  risk_rule: None / {"px_min": 2.0, "mv_min_wan": 100000}
"""
from .st import classify


def board_of(code: str) -> int:
    """0=科创板(688) 1=创业板(30) 2=主板 3=北交所(8/4/92)。"""
    c = str(code)
    if c.startswith("68"):
        return 0
    if c.startswith("30"):
        return 1
    if c.startswith("8") or c.startswith("4") or c.startswith("92"):
        return 3
    return 2


def universe(codes, base, t, board="main", st_policy="exclude_all",
             risk_rule=None, use_t1_filter=False, min_list_days=63):
    """返回当日符合条件的股票下标列表。

  codes: list[str] 股票代码（bare 6 位）
  base: dict 包含 traded/delist/st_kind/raw_close/total_mv/board 网格
  t: 日期下标
  board: "main"/"chinext"/"star"/"all"
  st_policy: ST 三档
  risk_rule: None 或 {"px_min": float, "mv_min_wan": float}
  use_t1_filter: False（默认）= 选股只用 t 日信息（PIT 正确）；
                 True = 额外用 t+1 的 traded/one_word_up/delist 过滤（回测兼容）
  min_list_days: 上市至少 N 个交易日才入选（默认 63 = A1016 原口径）
  """
    import numpy as np
    N = len(codes)
    mask = np.ones(N, bool)

    # 板块过滤
    bd = base["board"] if "board" in base else np.array([board_of(c) for c in codes])
    if board == "main":
        mask &= bd == 2
    elif board == "chinext":
        mask &= bd == 1
    elif board == "star":
        mask &= bd == 0
    # "all" = 不限（但仍排除北交所）
    mask &= bd != 3

    # 上市天数过滤（REVIEW_073 一：A1016 原口径 ≥63 个交易日）
    if min_list_days > 0 and "list_idx" in base:
        # list_idx[j] = 该股在网格中的第一个有效交易日下标
        mask &= (t - base["list_idx"]) >= min_list_days

    # ST 过滤
    st_k = base["st_kind"][t]
    if st_policy == "exclude_all":
        mask &= st_k == 0
    elif st_policy == "exclude_star":
        mask &= st_k != 2

    # 风控规则（t 日信息）
    if risk_rule:
        px_min = risk_rule.get("px_min", 0)
        mv_min = risk_rule.get("mv_min_wan", 0)
        if px_min > 0:
            px = base["raw_close"][t]
            mask &= ~(np.isfinite(px) & (px < px_min))
        if mv_min > 0:
            mv = base["total_mv"][t]
            mask &= ~(np.isfinite(mv) & (mv < mv_min))

    # 执行过滤：t 日已停牌/退市的排除（PIT 正确——决策时已知）
    mask &= base["traded"][t]
    mask &= ~base["delist"][t]

    # t+1 过滤：仅回测兼容模式使用（R1 修复：默认关闭）
    if use_t1_filter and t + 1 < base["T"]:
        mask &= base["traded"][t + 1]
        mask &= ~base["one_word_up"][t + 1]
        mask &= ~base["delist"][t + 1]

    return np.where(mask)[0]
