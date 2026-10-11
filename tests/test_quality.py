# -*- coding: utf-8 -*-
"""B3 数据质检测试。"""
import sqlite3
import pytest
from vinf.bt.quality import daily_check


@pytest.fixture
def q_con(tmp_path):
    con = sqlite3.connect(str(tmp_path / "q.db"))
    con.execute("CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close REAL)")
    con.execute("CREATE TABLE adj_factor(ts_code TEXT, trade_date TEXT, adj_factor REAL)")
    con.execute("CREATE TABLE daily_basic(ts_code TEXT, trade_date TEXT, total_mv REAL)")
    con.execute("CREATE TABLE stk_limit(ts_code TEXT, trade_date TEXT, up_limit REAL, down_limit REAL)")
    con.execute("CREATE TABLE suspend_d(ts_code TEXT, trade_date TEXT)")
    con.execute("CREATE TABLE index_daily(ts_code TEXT, trade_date TEXT, close REAL)")
    # 插入足够数据
    for i in range(5000):
        c = str(i).zfill(6)
        con.execute("INSERT INTO daily VALUES(?,?,10.0)", (c, "20260108"))
        con.execute("INSERT INTO adj_factor VALUES(?,?,1.0)", (c, "20260108"))
        con.execute("INSERT INTO daily_basic VALUES(?,?,1000000)", (c, "20260108"))
        con.execute("INSERT INTO stk_limit VALUES(?,?,11.0,9.0)", (c, "20260108"))
    con.execute("INSERT INTO index_daily VALUES('399001.SZ','20260108',10000)")
    con.commit()
    yield con
    con.close()


def test_all_pass(q_con):
    r = daily_check(q_con, "20260108")
    assert r["ok"] is True
    assert all(c["ok"] for c in r["checks"])


def test_missing_daily(q_con):
    q_con.execute("DELETE FROM daily WHERE trade_date='20260108' AND CAST(ts_code AS INTEGER) < 4000")
    q_con.commit()
    r = daily_check(q_con, "20260108")
    daily_check_result = next(c for c in r["checks"] if c["name"] == "daily")
    assert not daily_check_result["ok"]


def test_empty_date(q_con):
    r = daily_check(q_con, "20260101")  # 没有数据
    assert r["ok"] is False
