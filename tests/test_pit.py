# -*- coding: utf-8 -*-
"""A4 PIT 接口测试（R3 修正后：列名/f_ann_date/imp_ann_date）。"""
import sqlite3
import os
import sys
import pytest

from vinf.data.pit import PITReader, AVAILABILITY


@pytest.fixture
def pit_con(tmp_path):
    db = str(tmp_path / "pit_test.db")
    con = sqlite3.connect(db)
    # income 含 f_ann_date（实际公告日，可能与首次 ann_date 不同）
    con.execute("CREATE TABLE income(ts_code TEXT, ann_date TEXT, f_ann_date TEXT, "
                "end_date TEXT, report_type TEXT, n_income_attr_p REAL)")
    # 首次公告 3/15，实际公告（修订）4/20
    con.execute("INSERT INTO income VALUES('000001.SZ','20240315','20240315','20231231','1',100.0)")
    con.execute("INSERT INTO income VALUES('000001.SZ','20240315','20240420','20231231','1',105.0)")
    # f_ann_date 为空的行（退回用 ann_date）
    con.execute("INSERT INTO income VALUES('000002.SZ','20240328','','20231231','1',50.0)")
    # namechange 含 ann_date 为空的行（退回用 start_date）
    con.execute("CREATE TABLE namechange(ts_code TEXT, name TEXT, start_date TEXT, "
                "end_date TEXT, ann_date TEXT, change_reason TEXT)")
    con.execute("INSERT INTO namechange VALUES('600001.SH','ST某','20240101','','','ST')")
    con.execute("INSERT INTO namechange VALUES('600002.SH','某','20240301','','20240225','其他')")
    # dividend 含 imp_ann_date
    con.execute("CREATE TABLE dividend(ts_code TEXT, ann_date TEXT, imp_ann_date TEXT, "
                "ex_date TEXT, div_proc TEXT, cash_div_tax REAL)")
    con.execute("INSERT INTO dividend VALUES('000001.SZ','20240301','20240601','20240605','实施',0.5)")
    con.execute("CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close REAL)")
    con.execute("INSERT INTO daily VALUES('000001.SZ','20240101',10.0)")
    con.execute("INSERT INTO daily VALUES('000001.SZ','20240102',10.5)")
    con.commit()
    yield con
    con.close()


def test_pit_income_f_ann_date(pit_con):
    """R3：income 用 f_ann_date。3/31 只看到首次公告（f=3/15），5/1 看到修订（f=4/20）。"""
    reader = PITReader(pit_con)
    # 3/31：应只看到首次公告版（n_income=100）
    rows = reader.query("income", as_of="20240331", ts_code="000001.SZ")
    assert len(rows) >= 1
    for r in rows:
        assert r[2] <= "20240331"  # f_ann_date ≤ 3/31
    # 去重后应只剩首次版
    deduped = reader._dedup_latest(rows, "f_ann_date", "income")
    assert len(deduped) == 1
    assert deduped[0][5] == 100.0  # 首次公告值

    # 5/1：应看到修订版（n_income=105）
    rows5 = reader.query("income", as_of="20240501", ts_code="000001.SZ")
    deduped5 = reader._dedup_latest(rows5, "f_ann_date", "income")
    assert len(deduped5) == 1
    assert deduped5[0][5] == 105.0  # 修订值


def test_pit_income_f_ann_date_null_fallback(pit_con):
    """R3：f_ann_date 为空时退回用 ann_date。"""
    reader = PITReader(pit_con)
    rows = reader.query("income", as_of="20240401", ts_code="000002.SZ")
    assert len(rows) >= 1  # ann_date=3/28 ≤ 4/1，应能看到


def test_pit_namechange_ann_fallback_start(pit_con):
    """R3：namechange 的 ann_date 为空时退回用 start_date。"""
    reader = PITReader(pit_con)
    rows = reader.query("namechange", as_of="20240115")
    # ST某 start_date=20240101 ≤ 20240115，应能看到（ann_date 为空但退回 start_date）
    found = [r for r in rows if r[1] == "ST某"]
    assert len(found) >= 1


def test_pit_dividend_imp_ann_date(pit_con):
    """R3：dividend 用 imp_ann_date（实施公告日）。4 月看不到 6 月才实施的分红。"""
    reader = PITReader(pit_con)
    rows_apr = reader.query("dividend", as_of="20240401")
    assert len(rows_apr) == 0  # imp_ann_date=6/1 > 4/1
    rows_jul = reader.query("dividend", as_of="20240701")
    assert len(rows_jul) == 1  # imp_ann_date=6/1 ≤ 7/1


def test_pit_rejects_future(pit_con):
    rows = reader_query(pit_con, "income", "20240301", ts_code="000001.SZ")
    assert len(rows) == 0  # f_ann_date=3/15 > 3/1


def test_pit_same_day_before_1650(pit_con):
    reader = PITReader(pit_con)
    rows = reader.query("daily", as_of="20240102_1000")
    assert all(r[1] <= "20240101" for r in rows)


def test_pit_same_day_after_1650(pit_con):
    reader = PITReader(pit_con)
    rows = reader.query("daily", as_of="20240102_1700")
    assert any(r[1] == "20240102" for r in rows)


def test_pit_unregistered(pit_con):
    reader = PITReader(pit_con)
    with pytest.raises(ValueError):
        reader.query("nonexistent", as_of="20240101")


def reader_query(con, table, as_of, **kw):
    return PITReader(con).query(table, as_of, **kw)


# ---------- A4：PITReader 接入封存守卫（REVIEW_077） ----------

def test_sealed_guard_via_pitreader(tmp_path, monkeypatch):
    """as_of 落在封存段（2016-2019 / 2026+）→ ResearchSealedError；
    设计段（2020-2025）正常返回。"""
    import sqlite3 as sq
    import vinf.research.protocol as P
    import vinf.data.pit as pit
    from vinf.research.protocol import ResearchSealedError

    db = tmp_path / "t.db"
    con = sq.connect(str(db))
    con.execute("CREATE TABLE daily(trade_date TEXT, ts_code TEXT, close REAL)")
    con.execute("INSERT INTO daily VALUES ('20200102','000001.SZ',10.0)")
    con.execute("INSERT INTO daily VALUES ('20170601','000001.SZ',9.0)")
    con.commit()
    rd = pit.PITReader(con)
    rows = rd.query("daily", as_of="20200102")            # 00:00 < 16:50 → 仅 < 当日
    assert len(rows) == 1 and rows[0][0] == "20170601"     # 设计段正常，当日行不可见
    rows2 = rd.query("daily", as_of="20200102_1700")       # 盘后 → 当日行可见
    assert len(rows2) == 2
    with pytest.raises(ResearchSealedError):
        rd.query("daily", as_of="20170601")               # 封存段拦截
    with pytest.raises(ResearchSealedError):
        rd.query("daily", as_of="20260105")               # 2026+ 封存
    con.close()


# ---------- REVIEW_081：load_base 日期下限 + 封存守卫 ----------

def test_load_base_sealed_date_rejected(tmp_path, monkeypatch):
    """start < 20200102 且未登记 → ResearchSealedError。"""
    import vinf.research.protocol as P
    monkeypatch.setattr(P, "RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(tmp_path / "unseal_registry.json"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from research_engine import load_base
    from vinf.research.protocol import ResearchSealedError
    with pytest.raises((ResearchSealedError, ValueError)):
        load_base(None, start="20160101")       # 未登记 → 拒绝


def test_load_base_default_start_is_2020():
    """默认 start=20200102（不侵入封存段）。"""
    import inspect
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from research_engine import load_base
    sig = inspect.signature(load_base)
    assert sig.parameters["start"].default == "20200102"
