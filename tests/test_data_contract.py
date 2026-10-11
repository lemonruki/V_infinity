# -*- coding: utf-8 -*-
"""A3 DATA_CONTRACT 单元测试：用真实数据抽样核对单位。"""
import sqlite3
import pytest

from vinf.data.contract import UNIT_TEST_CASES

DB = r"D:\stockdb\tushare_relay.db"

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


@pytest.mark.parametrize("case_name", UNIT_TEST_CASES.keys())
def test_unit(case_name):
    case = UNIT_TEST_CASES[case_name]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    row = con.execute(case["sql"]).fetchone()
    con.close()
    assert row is not None and row[0] is not None, f"{case_name}: 无数据"
    val = float(row[0])
    lo, hi = case["expect_range"]
    assert lo <= val <= hi, \
        f"{case_name}: 值={val} 不在 [{lo}, {hi}] 范围内（{case['note']}）"
