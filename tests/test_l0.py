# -*- coding: utf-8 -*-
"""L0/L1 单元测试：代码映射、日历、单位归一、ST、涨停、qa。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf.data.core import (to_bare, to_suffix, resolve_codes, calendar,
                             universe, prices, st_status, limit_prices, industry,
                             connect_ro)

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def test_code_roundtrip():
    assert to_suffix("000001") == "000001.SZ"
    assert to_suffix("600519") == "600519.SH"
    assert to_suffix("688981") == "688981.SH"
    assert to_bare("000001.SZ") == "000001"
    assert to_bare("600519.SH") == "600519"


@pytest.fixture(scope="module")
def conn():
    c = connect_ro()
    yield c
    c.close()


def test_calendar(conn):
    cal = calendar(conn, "20240101", "20240115")
    assert "20240102" in cal          # 第一个开市日
    assert "20240106" not in cal      # 周六
    assert "20240101" not in cal      # 元旦


def test_universe_excludes_recent_ipo(conn):
    codes = universe(conn, "20240104", min_list_days=60)
    assert len(codes) > 3000
    assert all(len(c) == 6 for c in codes)
    # 不含北交所（8/4/92 开头）
    assert not any(c.startswith(("8", "4", "92")) for c in codes)


def test_prices_unit_and_adj(conn):
    codes = ["000001"]
    dates, codes2, g = prices(conn, codes, "20240102", "20240115", adj="hfq")
    # vol：手→股（000001 20240102 vol≈864193.99 手 → ~86,419,399 股）
    vol_first_day = g["vol"][0, 0]
    assert vol_first_day > 1e7            # 股级（如果还是手级只有 ~1e6）
    assert vol_first_day < 1e9
    # amount：千元→元
    amt = g["amount"][0, 0]
    assert amt > 1e8                      # 元级


def test_hfq_scale(conn):
    """hfq ≥ bfq（adj_factor ≥ 1 的股）。"""
    codes = ["600519"]
    dates, _, g = prices(conn, codes, "20240104", "20240104", adj="hfq")
    dates_b, _, gb = prices(conn, codes, "20240104", "20240104", adj="bfq")
    assert g["close"][0, 0] >= gb["close"][0, 0]


def test_st_status_returns_series(conn):
    s = st_status(conn, "20240104")
    assert isinstance(s, pd.Series)
    assert s.dtype == bool
    assert len(s) > 0


def test_limit_prices_hf_grid(conn):
    codes = ["000001"]
    dates = calendar(conn, "20240102", "20240115")
    up, dn = limit_prices(conn, codes, dates)
    assert up.shape == (len(dates), 1)
    # 2024-01 已有 stk_limit → 有值
    assert np.isfinite(up[0, 0])
    assert up[0, 0] > 0


def test_industry(conn):
    codes = ["600519"]
    dates = calendar(conn, "20240104", "20240104")
    grid, names = industry(conn, codes, dates)
    assert grid.shape == (1, 1)
    assert grid[0, 0] >= 0        # 茅台有行业
    assert len(names) >= 1
