# -*- coding: utf-8 -*-
"""A5 universe 模块测试（R1+R2 修复后）。"""
import numpy as np
import pytest

from vinf.data.universe import universe, board_of
from vinf.data.st import classify


def _base(T=60, N=8):
    codes = ["600001", "600002", "000003", "300004", "688005", "600006",
             "920007", "600008"]
    return dict(
        T=T, N=N, codes=codes,
        board=np.array([2, 2, 2, 1, 0, 2, 3, 2]),  # 920007=北交所
        traded=np.ones((T, N), bool),
        delist=np.zeros((T, N), bool),
        one_word_up=np.zeros((T, N), bool),
        one_word_dn=np.zeros((T, N), bool),
        st_kind=np.zeros((T, N), np.uint8),
        raw_close=np.full((T, N), 10.0),
        total_mv=np.full((T, N), 5e6),
    )


def test_board_of():
    assert board_of("600001") == 2
    assert board_of("000003") == 2
    assert board_of("300004") == 1
    assert board_of("688005") == 0
    assert board_of("830001") == 3   # 北交所
    assert board_of("920007") == 3   # 北交所 920 开头（R2 修复）


def test_universe_main_board():
    b = _base()
    idx = universe(b["codes"], b, 30, board="main")
    # 920007 应被排除（北交所）
    assert set(idx) == {0, 1, 2, 5, 7}


def test_universe_chinext():
    b = _base()
    idx = universe(b["codes"], b, 30, board="chinext")
    assert set(idx) == {3}


def test_universe_star():
    b = _base()
    idx = universe(b["codes"], b, 30, board="star")
    assert set(idx) == {4}


def test_universe_st_exclusion():
    b = _base()
    b["st_kind"][30, 0] = 1
    b["st_kind"][30, 1] = 2
    idx_all = universe(b["codes"], b, 30, board="main", st_policy="include_all")
    assert 0 in set(idx_all) and 1 in set(idx_all)
    idx_star = universe(b["codes"], b, 30, board="main", st_policy="exclude_star")
    assert 1 not in set(idx_star) and 0 in set(idx_star)
    idx_none = universe(b["codes"], b, 30, board="main", st_policy="exclude_all")
    assert 0 not in set(idx_none) and 1 not in set(idx_none)


def test_universe_risk_rules():
    b = _base()
    b["raw_close"][30, 0] = 1.5
    b["total_mv"][30, 1] = 50000
    idx = universe(b["codes"], b, 30, board="main",
                   risk_rule={"px_min": 2.0, "mv_min_wan": 100000})
    assert 0 not in set(idx) and 1 not in set(idx)


def test_universe_suspended_at_t():
    """t 日停牌排除（PIT 正确：决策时已知）。"""
    b = _base()
    b["traded"][30, 2] = False
    idx = universe(b["codes"], b, 30, board="main")
    assert 2 not in set(idx)


def test_r1_no_t1_filter_by_default():
    """R1 核心测试：默认不使用 t+1 信息。t+1 一字涨停的股票仍应入选。"""
    b = _base()
    b["one_word_up"][31, 0] = True    # t+1 一字涨停
    b["traded"][31, 1] = False         # t+1 停牌
    b["delist"][31, 2] = True          # t+1 退市
    # 默认（PIT 正确）：t+1 信息不影响选股
    idx = universe(b["codes"], b, 30, board="main")
    assert 0 in set(idx)               # t+1 一字涨停仍入选
    assert 1 in set(idx)               # t+1 停牌仍入选
    assert 2 in set(idx)               # t+1 退市仍入选


def test_r1_t1_filter_opt_in():
    """R1 兼容模式：显式 use_t1_filter=True 才用 t+1 过滤。"""
    b = _base()
    b["one_word_up"][31, 0] = True
    b["traded"][31, 1] = False
    b["delist"][31, 2] = True
    idx = universe(b["codes"], b, 30, board="main", use_t1_filter=True)
    assert 0 not in set(idx)           # t+1 一字涨停被过滤
    assert 1 not in set(idx)           # t+1 停牌被过滤
    assert 2 not in set(idx)           # t+1 退市被过滤


def test_universe_920_excluded():
    """R2：920xxx 北交所代码不从主板漏入。"""
    b = _base()
    assert board_of("920007") == 3     # 被归为北交所
    idx = universe(b["codes"], b, 30, board="main")
    assert 6 not in set(idx)           # 920007 不在主板池
    idx_all = universe(b["codes"], b, 30, board="all")
    assert 6 not in set(idx_all)       # "all" 也排除北交所


def test_min_list_days():
    """REVIEW_073 一：上市天数过滤。"""
    b = _base()
    b["list_idx"] = np.array([0, 0, 0, 0, 0, 0, 0, 50])  # 股票 7 在 t=50 上市
    # min_list_days=10：股票 7 仅 5 天 < 10 → 排除；老股票 55 天 ≥ 10 → 入选
    idx = universe(b["codes"], b, 55, board="main", min_list_days=10)
    assert 7 not in set(idx)
    assert 0 in set(idx)
    # min_list_days=5：股票 7 恰好 5 天 → 入选
    idx2 = universe(b["codes"], b, 55, board="main", min_list_days=5)
    assert 7 in set(idx2)
    assert 0 in set(idx2)
    # min_list_days=0 不过滤
    idx0 = universe(b["codes"], b, 55, board="main", min_list_days=0)
    assert 7 in set(idx0)
