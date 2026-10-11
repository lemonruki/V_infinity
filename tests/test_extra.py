# -*- coding: utf-8 -*-
"""v6r11 新表读取层测试（内存夹具）：extra_coverage、PMI 字典、block_trade 不去重。"""
import sys, os, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

import vinf.data.extra as EX
from vinf.qa.checks import extra_coverage


@pytest.fixture()
def db(tmp_path, monkeypatch):
    con = sqlite3.connect(":memory:")
    con.executescript("""
    CREATE TABLE block_trade (ts_code TEXT, trade_date TEXT, price TEXT, vol TEXT,
      amount TEXT, buyer TEXT, seller TEXT, _dup_seq TEXT);
    CREATE TABLE cn_pmi (MONTH TEXT, PMI010000 TEXT, PMI010400 TEXT, ID TEXT, CREATE_TIME TEXT);
    CREATE TABLE shibor (date TEXT, "on" TEXT, "1w" TEXT);
    CREATE TABLE fina_indicator (ts_code TEXT, ann_date TEXT, end_date TEXT,
      update_flag TEXT, eps TEXT);
    INSERT INTO block_trade VALUES ('600036.SH','20260930','41.26','29.0','1196.54','A','B','0'),
      ('600036.SH','20260930','41.26','29.0','1196.54','A','B','1');   -- 同键第二笔
    INSERT INTO cn_pmi VALUES ('202608','49.4','51.2','1','t');
    INSERT INTO shibor VALUES ('20260930','1.4','1.9');
    INSERT INTO fina_indicator VALUES ('000001.SZ','20260425','20260331','0','0.65'),
      ('000001.SZ','20260425','20260331','1','0.70');
    """)
    con.commit()
    yield con
    con.close()


def test_block_trade_no_dedup(db):
    df = EX.read_extra("block_trade", "20260930", "20260930", con=db)
    assert len(df) == 2                                  # _dup_seq=1 的第二笔保留
    assert df.amount.sum() == pytest.approx(2 * 1196.54)  # 金额不去重
    assert df["_dup_seq"].tolist() == ["0", "1"]


def test_pmi_field_dict(db):
    d = EX.pmi_field_dict(db)
    assert d["PMI010000"] == "制造业PMI"
    assert d["PMI010400"] == "制造业PMI:构成指数/生产指数"
    assert "审计列" in d["ID"] and d["MONTH"] == "月份YYYYMM"


def test_extra_coverage(db):
    r = extra_coverage(db, tables={"block_trade": EX.TABLES["block_trade"],
                                   "shibor": EX.TABLES["shibor"],
                                   "fut_daily": EX.TABLES["fut_daily"]})
    assert r["block_trade"]["rows"] == 2
    assert r["block_trade"]["dup_seq_dist"] == {"0": 1, "1": 1}
    assert r["shibor"]["span"] == "20260930~20260930"
    assert r["fut_daily"]["status"] == "NOT_IN_DB"
    r2 = extra_coverage(db)
    assert r2["fina_indicator"]["dup_three_key"] == 1     # 0/1 双版本共存
    assert r2["fina_indicator"]["flag_dist"] == {"0": 1, "1": 1}
