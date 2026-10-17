# -*- coding: utf-8 -*-
"""中转快照库 L0 读取层测试（内存夹具，不触真实库）。"""
import sys, os, sqlite3, warnings
from contextlib import closing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd

import vinf.data.lastpull as LP


@pytest.fixture()
def lp_db(tmp_path):
    p = tmp_path / "lp.db"
    con = sqlite3.connect(str(p))
    con.executescript("""
    CREATE TABLE dc_member (_unit TEXT, _pulled_at TEXT, trade_date TEXT, ts_code TEXT,
      con_code TEXT, name TEXT);
    CREATE TABLE dc_daily (_unit TEXT, _pulled_at TEXT, ts_code TEXT, trade_date TEXT,
      close TEXT, vol TEXT, amount TEXT);
    CREATE TABLE ths_member (_unit TEXT, _pulled_at TEXT, ts_code TEXT, con_code TEXT, con_name TEXT);
    CREATE TABLE moneyflow_ths (_unit TEXT, _pulled_at TEXT, trade_date TEXT, ts_code TEXT,
      name TEXT, net_amount TEXT, buy_lg_amount TEXT);
    CREATE TABLE ths_daily (_unit TEXT, _pulled_at TEXT, ts_code TEXT, trade_date TEXT,
      close TEXT, vol TEXT);
    -- dc_member 同板同股双快照（去重保留最新）+ 北交所成分
    INSERT INTO dc_member VALUES ('u','2026-10-04 10:00:00','20260930','BK0153.DC','000001.SZ','平安银行');
    INSERT INTO dc_member VALUES ('u','2026-10-04 11:00:00','20260930','BK0153.DC','000001.SZ','平安银行');
    INSERT INTO dc_member VALUES ('u','2026-10-04 10:00:00','20260930','BK0153.DC','830001.BJ','北交所股');
    INSERT INTO dc_member VALUES ('u','2026-10-04 10:00:00','20260929','BK0153.DC','000002.SZ','万科A');
    INSERT INTO dc_daily VALUES ('u','t','BK0153.DC','20260930','43972.40','159977233','273152800000');
    INSERT INTO ths_member VALUES ('u','t','885001.TI','000001.SZ','平安银行');
    INSERT INTO moneyflow_ths VALUES ('u','t','20260930','000001.SZ','平安银行','34828.35','18260.17');
    INSERT INTO moneyflow_ths VALUES ('u','t','20260930','830001.BJ','北交所股','1','1');
    INSERT INTO ths_daily VALUES ('u','t','700001.TI','20260930','4114.167','912341700');
    """)
    con.commit()
    con.close()
    return str(p)


def _con(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_dc_members_dedup_and_bj(lp_db):
    with closing(_con(lp_db)) as con:
        m = LP.dc_members("20260930", con=con)
    assert len(m) == 1                                # 双快照去重 + 北交所排除
    assert m.iloc[0]["board"] == "BK0153" and m.iloc[0]["code"] == "000001"
    assert m.iloc[0]["con_name"] == "平安银行"


@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_board_filter_strips_suffix(lp_db):
    with closing(_con(lp_db)) as con:
        dd = LP.read("dc_daily", "20260901", "20260930", board=["BK0153"], con=con)
        td = LP.read("ths_daily", "20260901", "20260930", board=["700001"], con=con)
    assert len(dd) == 1 and dd.iloc[0]["board"] == "BK0153"
    assert dd.iloc[0]["amount"] == pytest.approx(273152800000.0)
    assert len(td) == 1


def test_ths_members_warns_lookahead(lp_db):
    with closing(_con(lp_db)) as con:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            tm = LP.ths_members(con=con)
        assert any("前视" in str(x.message) for x in w)
        tm2 = LP.ths_members(warn=False, con=con)     # 可显式关告警
    assert len(tm) == 1 and tm.iloc[0]["board"] == "885001"
    assert len(tm2) == 1


@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_moneyflow_numeric_and_bj(lp_db):
    with closing(_con(lp_db)) as con:
        mf = LP.moneyflow_ths(start="20260930", end="20260930", con=con)
    assert len(mf) == 1                                # 北交所排除
    assert mf.iloc[0]["net_amount"] == pytest.approx(34828.35)
    assert mf.iloc[0]["code"] == "000001"


def test_qa_lastpull_coverage(lp_db):
    from vinf.qa.checks import lastpull_coverage
    lp = _con(lp_db)
    relay = sqlite3.connect(":memory:")
    relay.execute("CREATE TABLE trade_cal (exchange TEXT, cal_date TEXT, is_open INTEGER)")
    for d, o in [("20260929", 1), ("20260930", 1), ("20251028", 1)]:
        relay.execute("INSERT INTO trade_cal VALUES ('SSE', ?, ?)", (d, o))
    relay.commit()
    r = lastpull_coverage(lp, relay)
    # dc_daily 只在 0930 有行 → 跨度内缺 0（跨度=0930~0930）
    assert r["dc_daily"]["n_missing"] == 0 and r["dc_daily"]["days"] == 1
    assert r["ths_member"]["kind"] == "snapshot(无日期列)"
    lp.close(); relay.close()


def test_open_only_filter(lp_db, monkeypatch):
    """ths_daily 61 非交易日行：默认按 trade_cal 过滤，open_only=False 关闭。"""
    con_w = sqlite3.connect(lp_db)
    con_w.execute("INSERT INTO ths_daily VALUES ('u','t','700001.TI','20261010','4000.0','1.0')")  # 周日
    con_w.commit(); con_w.close()
    relay = sqlite3.connect(":memory:")
    relay.execute("CREATE TABLE trade_cal (exchange TEXT, cal_date TEXT, is_open INTEGER)")
    relay.execute("INSERT INTO trade_cal VALUES ('SSE','20260930',1)")   # 1010 不在开市日
    relay.commit()
    with closing(_con(lp_db)) as con:
        got = LP.read("ths_daily", con=con, cal_con=relay)               # 默认 open_only
        raw = LP.read("ths_daily", con=con, open_only=False, cal_con=relay)
    assert "20261010" not in set(got.trade_date) and len(raw) == 2
    # report_rc 类（date_col=report_date）不受过滤（TABLES 元数据语义）
    assert LP.TABLES["report_rc"]["date_col"] == "report_date"
    relay.close()
