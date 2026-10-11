# -*- coding: utf-8 -*-
"""统一 ST 分类函数（A5 股票池模块的一部分，REVIEW_071 四）。

所有 ST 判断必须调用本模块的 `classify()` 函数，不得在各处写 startswith("ST") 或
LIKE '%ST%'。判断一律用 namechange 的**当日历史名称**，不用 stock_basic 当前名。

分类：
  0 = 正常
  1 = ST（一般风险警示）
  2 = *ST/PT/退市整理期（退市风险警示）

前缀覆盖：ST、*ST、SST、S*ST、S PT、PT、退市整理期（名字带"退"）。
"""
import re

# 退市风险（tier 2）的模式：*ST、S*ST、PT、S PT、退（前缀或后缀）
_TIER2_PATTERNS = [
    re.compile(r"^[\*＊]ST"),       # *ST某某（含全角＊）
    re.compile(r"^S[\*＊]ST"),      # S*ST某某（股改前，含全角）
    re.compile(r"^PT"),             # PT某某
    re.compile(r"^S\s*PT"),         # S PT某某
    re.compile(r"^退"),             # 退市整理期（老写法：退XX）
    re.compile(r"退$"),             # 退市整理期（2020 新写法：XX退）
]

# 一般风险（tier 1）的模式：ST、SST（排除已被 tier 2 匹配的 *ST/S*ST）
_TIER1_PATTERNS = [
    re.compile(r"^ST"),             # ST某某
    re.compile(r"^SST"),            # SST某某（股改前 ST）
    re.compile(r"^S\s+ST"),         # S ST某某（空格变体）
]

# 仅 S 前缀（股改前）但无 ST → 正常（tier 0），但记录为"股改前"
_S_ONLY = re.compile(r"^S(?![S*])(?=\w)")  # S 后面不是 S 或 *


def classify(name: str) -> int:
    """根据股票名称判断 ST 等级。

    参数：name — namechange 表中的**当日历史名称**
    返回：0=正常, 1=ST, 2=*ST/PT/退市整理期
    """
    if not name:
        return 0
    nm = name.strip()
    if not nm:
        return 0

    # 先检查退市风险（tier 2）——search() 而非 match()，因为后缀模式（退$）需扫描全串
    for pat in _TIER2_PATTERNS:
        if pat.search(nm):
            return 2

    # 再检查一般风险（tier 1）
    for pat in _TIER1_PATTERNS:
        if pat.match(nm):
            return 1

    return 0


def is_st(name: str) -> bool:
    """便捷函数：是否为 ST 或 *ST/PT（tier > 0）。"""
    return classify(name) > 0


def is_star(name: str) -> bool:
    """便捷函数：是否为 *ST/PT/退市整理期（tier == 2）。"""
    return classify(name) == 2


def st_kind_grid(con, dates, codes, ci):
    """ST 分级网格：0/1/2，按 namechange 当日历史名称判断。

    与 engine2.st_kind_grid 的区别：本函数是全库统一版本，
    其他模块应调用本函数而不是自己实现。
    """
    import numpy as np
    import pandas as pd
    T, N = len(dates), len(codes)
    g = np.zeros((T, N), np.uint8)
    d_arr = np.array([int(d) for d in dates])
    nc = pd.read_sql_query(
        "SELECT ts_code, name, start_date FROM namechange "
        "ORDER BY ts_code, start_date", con)
    nc["bare"] = nc.ts_code.str[:6]
    for bare, grp in nc.groupby("bare"):
        j = ci.get(bare)
        if j is None:
            continue
        cur, prev_k = 0, 0
        for _, r in grp.iterrows():
            sd = str(r["start_date"] or "")
            if not sd or not sd.isdigit() or int(sd) > d_arr[-1]:
                continue
            k = int(np.searchsorted(d_arr, int(sd), "left"))
            tier = classify(str(r["name"] or ""))
            if k > prev_k:
                g[prev_k:k, j] = cur
            cur, prev_k = tier, k
        if prev_k < T:
            g[prev_k:, j] = cur
    return g
