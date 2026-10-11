# -*- coding: utf-8 -*-
"""R030-5 L0 修正测试：limit_prices 覆盖/理论价回退/2019-12 前报错、industry PIT 对 SQL。"""
import sys, os, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

from vinf.data.core import (limit_prices, limit_gap_stats, industry, _limit_pct,
                            connect_ro, to_bare, to_suffix)

RELAY = "file:D:/stockdb/tushare_relay.db?mode=ro"

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


# ---------------- _limit_pct 板别规则 ----------------
def test_limit_pct_boards():
    assert _limit_pct("600000", "20260930", False) == (0.10, 0.10)   # 主板
    assert _limit_pct("600000", "20260930", True) == (0.05, 0.05)    # 主板 ST
    assert _limit_pct("300001", "20200823", False) == (0.10, 0.10)   # 创业板改前
    assert _limit_pct("300001", "20200823", True) == (0.05, 0.05)    # 创业板改前 ST
    assert _limit_pct("300001", "20200824", False) == (0.20, 0.20)   # 创业板改后
    assert _limit_pct("300001", "20200824", True) == (0.20, 0.20)    # 改后无 ST 折扣
    assert _limit_pct("688001", "20260930", False) == (0.20, 0.20)   # 科创板
    assert _limit_pct("830001", "20260930", False) == (0.30, 0.30)   # 北交所（防御）


# ---------------- 理论价回退（内存库全路径） ----------------
def _mem_db():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE stk_limit (ts_code TEXT, trade_date TEXT, up_limit REAL, down_limit REAL)")
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, pre_close REAL)")
    con.execute("CREATE TABLE namechange (ts_code TEXT, name TEXT, start_date TEXT, end_date TEXT)")
    con.execute("CREATE TABLE stock_basic (ts_code TEXT, list_date TEXT)")
    # 600001 主板非ST：stk_limit 缺 20260902 → 回退 10%
    con.execute("INSERT INTO daily VALUES ('600001.SH','20260902',10.0)")
    con.execute("INSERT INTO stk_limit VALUES ('600001.SH','20260901',9.9,9.05)")  # 前一日有
    con.execute("INSERT INTO stock_basic VALUES ('600001.SH','20200101')")
    # 600002 主板 ST（namechange 覆盖当日）：缺 20260902 → 回退 5%
    con.execute("INSERT INTO daily VALUES ('600002.SH','20260902',20.0)")
    con.execute("INSERT INTO stock_basic VALUES ('600002.SH','20200101')")
    con.execute("INSERT INTO namechange VALUES ('600002.SH','ST某某','20250101','')")
    # 600003 主板新股首日（list_date==date）→ ±44%
    con.execute("INSERT INTO daily VALUES ('600003.SH','20260902',10.0)")
    con.execute("INSERT INTO stock_basic VALUES ('600003.SH','20260902')")
    # 688004 科创板：缺 20260902 → 20%
    con.execute("INSERT INTO daily VALUES ('688004.SH','20260902',50.0)")
    con.execute("INSERT INTO stock_basic VALUES ('688004.SH','20250101')")
    # 300005 创业板 20260902（改后）缺 → 20%
    con.execute("INSERT INTO daily VALUES ('300005.SZ','20260902',8.0)")
    con.execute("INSERT INTO stock_basic VALUES ('300005.SZ','20250101')")
    con.commit()
    return con


def test_fallback_theoretical_paths():
    con = _mem_db()
    codes = ["600001", "600002", "600003", "688004", "300005"]
    up, dn = limit_prices(con, codes, ["20260902"])
    assert up[0, 0] == round(10.0 * 1.10, 2) and dn[0, 0] == round(10.0 * 0.90, 2)
    assert up[0, 1] == round(20.0 * 1.05, 2) and dn[0, 1] == round(20.0 * 0.95, 2)
    assert up[0, 2] == round(10.0 * 1.44, 2) and dn[0, 2] == round(10.0 * 0.56, 2)
    assert up[0, 3] == round(50.0 * 1.20, 2) and dn[0, 3] == round(50.0 * 0.80, 2)
    assert up[0, 4] == round(8.0 * 1.20, 2)
    # stk_limit 命中的格子不被覆盖（600001@20260901）
    up2, _ = limit_prices(con, ["600001"], ["20260901"])
    assert up2[0, 0] == 9.9
    # gap 统计：5 格中 4 格原始缺（600001@0902,600002,600003,688004,300005 → 5 缺全回退）
    st = limit_gap_stats(con, codes, ["20260902"])
    assert st["raw_missing"] == 5 and st["missing_after_fallback"] == 0


def test_pre_2019_raises():
    con = _mem_db()
    with pytest.raises(ValueError, match="20191202"):
        limit_prices(con, ["600001"], ["20191129"])
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        limit_prices(con, ["600001"], ["20191129"], strict=False)
        assert any("20191202" in str(x.message) for x in w)


# ---------------- 真实数据：stk_limit 全取 + industry PIT 对 SQL ----------------
@pytest.fixture(scope="module")
def relay():
    try:
        return connect_ro()
    except sqlite3.Error:
        pytest.skip("relay 不可读")


def test_limit_real_full_coverage(relay):
    codes = ["000001", "600519", "300750", "688981", "002594", "601318"]
    dates = ["20260923", "20260924", "20260928", "20260929", "20260930"]  # 0925 非交易日
    up, dn = limit_prices(relay, codes, dates)
    assert np.isfinite(up).all() and np.isfinite(dn).all()
    assert (up > 0).all() and (dn > 0).all()
    # 与 SQL 直查完全一致
    for j, c in enumerate(codes):
        for t, d in enumerate(dates):
            r = relay.execute(
                "SELECT up_limit, down_limit FROM stk_limit WHERE ts_code=? AND trade_date=?",
                (to_suffix(c), d)).fetchone()
            assert r and up[t, j] == pytest.approx(float(r[0])) and dn[t, j] == pytest.approx(float(r[1]))


def test_limit_gap_stats_recent(relay):
    codes = ["000001", "600519", "300750", "688981", "002594"]
    st = limit_gap_stats(relay, codes, ["20260928", "20260929", "20260930"])
    assert st["cells"] == 15
    assert st["raw_missing"] == st["missing_after_fallback"] == 0     # 覆盖期内无缺值


def test_industry_pit_vs_sql(relay):
    """REVIEW_030 §五.2 要求：50 只股票 × 3 个日期，与 index_member_all/hist 直查一致。"""
    import random
    rng = random.Random(30)
    all_codes = [r[0] for r in relay.execute(
        "SELECT ts_code FROM index_member_all UNION SELECT ts_code FROM index_member_hist")]
    codes = sorted(to_bare(c) for c in rng.sample(all_codes, 50))
    dates = ["20200630", "20231229", "20260930"]
    grid, names = industry(relay, codes, dates)
    nid = {n: i for i, n in enumerate(names)}
    ph = ",".join("?" * len(codes))
    suf = [to_suffix(c) for c in codes]
    rows = []
    for tbl in ("index_member_all", "index_member_hist"):
        rows += relay.execute(
            f"SELECT l1_name, ts_code, in_date, out_date FROM [{tbl}] WHERE ts_code IN ({ph})",
            suf).fetchall()
    by_code = {}
    for l1, ts, sd, ed in rows:
        sd = str(sd) if sd not in (None, "") else "00000000"
        ed = str(ed) if ed not in (None, "") else ""
        by_code.setdefault(to_bare(str(ts)), []).append((l1, sd, ed))
    for j, c in enumerate(codes):
        for t, d in enumerate(dates):
            cands = [(l1, sd, ed) for l1, sd, ed in by_code.get(c, [])
                     if l1 and sd <= d and (not ed or d < ed)]
            expect = -1
            if cands:
                best = max(cands, key=lambda r: r[1])       # in_date 最晚者
                expect = nid[best[0]]
            assert grid[t, j] == expect, f"{c}@{d}: 期望 {expect} 实得 {grid[t, j]}"


# ---------------- REVIEW_036 四：三表股票池 + 退市股进出 ----------------
def _pool_db():
    """合成 L/D/P + daily：5 只退市股（D 表）+ 2 只在市。"""
    con = sqlite3.connect(":memory:")
    for t in ("stock_basic_L", "stock_basic_D", "stock_basic_P"):
        con.execute(f"CREATE TABLE {t} (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, close REAL)")
    con.execute("INSERT INTO stock_basic_L VALUES ('600001.SH','甲公司','20200101')")
    con.execute("INSERT INTO stock_basic_L VALUES ('600002.SH','乙公司','20210101')")
    for k, last in enumerate(["20220301", "20230501", "20240701", "20250901", "20260401"]):
        ts = f"6001{k+1}.SH"
        con.execute("INSERT INTO stock_basic_D VALUES (?,'退市股','20200101')", (ts,))
        for d in ("20210201", last):
            con.execute("INSERT INTO daily VALUES (?, ?, 10.0)", (ts, d))
    for d in ("20210201", "20260930"):
        con.execute("INSERT INTO daily VALUES ('600001.SH', ?, 10.0)", (d,))
        con.execute("INSERT INTO daily VALUES ('600002.SH', ?, 10.0)", (d,))
    con.commit()
    return con


def test_stock_list_and_universe_delisted():
    from vinf.data.core import stock_list, universe
    con = _pool_db()
    sl = stock_list(con)
    dl = sl[sl.tbl == "stock_basic_D"]
    assert len(sl[sl.tbl == "stock_basic_L"]) == 2
    assert len(dl) == 5
    assert (dl.delist_src == "daily_max").all()          # 无 delist_date 列 → daily 近似
    for _, r in dl.iterrows():
        assert r.bare in universe(con, str(int(r.delist_date) - 1), min_list_days=60)  # 退市前在池
        assert r.bare not in universe(con, "20260930", min_list_days=60)               # 退市后不在
    assert "600001" in universe(con, "20260930", min_list_days=60)
    assert "600002" not in universe(con, "20210201", min_list_days=60)                 # 上市<60天
    con.close()


def test_stock_list_fallback_no_tables():
    from vinf.data.core import stock_list
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE stock_basic (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("INSERT INTO stock_basic VALUES ('000001.SZ','回退','19910403')")
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, close REAL)")
    con.commit()
    sl = stock_list(con)
    assert (sl.tbl == "stock_basic").all() and len(sl) == 1
    con.close()
