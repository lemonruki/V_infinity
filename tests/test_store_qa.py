# -*- coding: utf-8 -*-
"""REVIEW_033 §四：因子库 store 与 L1 QA 两项新检查的测试。"""
import sys, os, sqlite3, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from test_rebuild import _mk_db


# ---------------- factor store ----------------
def test_store_roundtrip_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("VINF_FACTOR_STORE", str(tmp_path / "store"))
    import vinf.factors.store as store
    importlib.reload(store)
    con, dates = _mk_db(130)
    assert store.store_dates() == set()
    w1 = store.upsert_dates(con, [str(dates[-1])])
    assert w1[str(dates[-1])] > 0
    assert str(dates[-1]) in store.store_dates()
    # 同日重算=替换（幂等，不翻倍）
    w2 = store.upsert_dates(con, [str(dates[-1])])
    df = store.load_store(family="A1016")     # S10 R5：读取须显式传 family
    assert len(df) == w2[str(dates[-1])]
    assert list(df.columns[:2]) == ["date", "code"]
    # 跨年分区：目录里只有 year=YYYY 与 _meta.json
    store.upsert_dates(con, [str(dates[70])])
    entries = set(os.listdir(str(tmp_path / "store")))
    assert "_meta.json" in entries
    assert all(e.startswith("year=") for e in entries - {"_meta.json"})
    con.close()


def test_store_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("VINF_FACTOR_STORE", str(tmp_path / "store"))
    import vinf.factors.store as store
    importlib.reload(store)
    df = pd.DataFrame({"date": ["20250101", "20250102"], "code": ["600001", "600001"],
                       "a101_6": [0.1, 0.2], "ret63": [0.0, 0.0], "turn5": [1.0, 1.0],
                       "vol20": [100.0, 100.0], "amount20": [1000.0, 1000.0],
                       "rsi14": [50.0, 50.0], "ret21": [0.0, 0.0]})
    src = tmp_path / "src.parquet"
    df.to_parquet(src, index=False)
    n = store.bootstrap_from_parquet(str(src))
    assert n["2025"] == 2
    assert len(store.load_store(family="A1016")) == 2    # S10 R5


# ---------------- L1 QA：relay 缺口 / stock_basic 缺列 ----------------
def _qa_db():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE trade_cal (exchange TEXT, cal_date TEXT, is_open INTEGER)")
    for i, d in enumerate(["20250314", "20250317", "20250318"]):
        con.execute("INSERT INTO trade_cal VALUES ('SSE', ?, 1)", (d,))
    con.execute("CREATE TABLE stk_limit (ts_code TEXT, trade_date TEXT, up_limit REAL, down_limit REAL)")
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, close REAL)")
    # 600358：14/18 有行、17 无（孤立洞）；600999 三日全无（真停牌）
    for d in ("20250314", "20250318"):
        con.execute("INSERT INTO daily VALUES ('600358.SH', ?, 5.0)", (d,))
    con.execute("INSERT INTO stk_limit VALUES ('600358.SH', '20250317', 5.5, 5.0)")
    con.execute("INSERT INTO stk_limit VALUES ('600999.SH', '20250317', 5.5, 5.0)")
    con.execute("CREATE TABLE stock_basic (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("INSERT INTO stock_basic VALUES ('600358.SH', 'X', '20000101')")
    con.commit()
    return con


def test_coverage_gap_detail():
    from vinf.qa.checks import _coverage_gap_detail
    con = _qa_db()
    r = _coverage_gap_detail(con, "20250317")
    assert r["n_stklimit_only"] == 2                  # 600358 + 600999
    assert r["n_isolated_gap"] == 1                   # 只有 600358 前后都有行
    assert r["isolated_samples"] == ["600358"]
    con.close()


def test_stock_basic_columns():
    from vinf.qa.checks import _stock_basic_columns
    con = _qa_db()
    r = _stock_basic_columns(con)
    assert "list_status" in r["missing_columns"]
    assert "delist_date" in r["missing_columns"]
    assert "list_date" not in r["missing_columns"]
    assert r["list_date_empty"] == 0
    con.close()


def test_fina_update_flag():
    """REVIEW_035：update_flag 观测 + 三键重复组（v6r10 双版本预期）。"""
    from vinf.qa.checks import _fina_update_flag
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE fina_indicator (ts_code TEXT, ann_date TEXT, end_date TEXT, "
                "update_flag TEXT, eps REAL)")
    rows = [("000001.SZ", "20260427", "20260331", "0", 0.5),   # 原始
            ("000001.SZ", "20260427", "20260331", "1", 0.6),   # 更正（同三键，v6r10 后并存）
            ("000002.SZ", "20260428", "20260331", "1", 0.3),
            ("000003.SZ", "20260429", "20260331", None, 0.2)]  # 旧数据无标记
    con.executemany("INSERT INTO fina_indicator VALUES (?,?,?,?,?)", rows)
    con.commit()
    r = _fina_update_flag(con)
    assert r["flag_dist"] == {"0": 1, "1": 2, "None": 1}
    assert r["dup_three_key_groups"] == 1
    assert r["pit_default"] == "COALESCE(update_flag,'0')='0'"
    con.close()
    # 无该列的库 → NO_UPDATE_FLAG_COLUMN
    con2 = sqlite3.connect(":memory:")
    con2.execute("CREATE TABLE fina_indicator (ts_code TEXT)")
    assert _fina_update_flag(con2)["status"] == "NO_UPDATE_FLAG_COLUMN"
    con2.close()
