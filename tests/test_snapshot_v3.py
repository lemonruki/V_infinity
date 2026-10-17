# -*- coding: utf-8 -*-
"""快照 v3（SO-20261018-01 补充 10-18 02:55）：创业板、科创板的行情网格只用于横截面排名；E20、E26 新增表的列名以
Zcode 确认的为准（占位时拒绝）。两条守卫：非主板股票不能出现在任何选股结果和组合里；观测日期仍 ≤ 20231229。
默认（v2）导出与加载不变（合成数据）。"""
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

from vinf.data import snapshot as S  # noqa: E402
from vinf.data import snapshot_export as X  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def clean_tree():
    mp = pytest.MonkeyPatch()
    mp.setattr(X, "git_commit", lambda: ("0" * 40, False))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def world():
    base, truth = make_synth_base(T=300, N=60, seed=2)            # 20200102..20210224
    return base, make_synth_tables(base, seed=2, truth=truth)


EXTRA_SQL = [
    ("CREATE TABLE balancesheet (ts_code TEXT, ann_date TEXT, f_ann_date TEXT, end_date TEXT, report_type TEXT, "
     "total_assets TEXT, total_liab TEXT)", ()),
    ("CREATE TABLE index_weight (index_code TEXT, con_code TEXT, trade_date TEXT, weight TEXT)", ()),
]


def _con(tables, extra=()):
    con = load_into(sqlite3.connect(":memory:"), tables)
    for sql, params in extra:
        con.execute(sql, params)
    con.commit()
    return con


def _export(world, out, **kw):
    b, tables = world
    extra = kw.pop("extra", ())
    con = _con(tables, extra)
    try:
        return X.export(con, str(out), loader=lambda c, f: b, **kw)
    finally:
        con.close()


def _pending_tables(d):
    """四张 v3 新增表全是占位的清单（仓库里的清单已填好列名，测试占位行为用这个）。"""
    spec = {"balancesheet": {"rule": "fin", "columns": None}, "cashflow": {"rule": "fin", "columns": None},
            "fina_indicator": {"rule": "fin", "columns": None}, "index_weight": {"rule": "trade", "columns": ["待贴"]}}
    p = d / "pending_tables.json"
    p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return str(p)


@pytest.fixture(scope="module")
def snaps(world, tmp_path_factory):
    root = tmp_path_factory.mktemp("v3")
    m2 = _export(world, root / "v2")
    m3 = _export(world, root / "v3", version=3, v3_tables_path=_pending_tables(root), skip_extra_tables=True)
    return root, m2, m3


def _codes_of(world, mask):
    b = world[0]
    return sorted(str(c) for c, ok in zip(b["codes"], mask) if ok)


def test_default_export_is_still_v2(snaps):
    root, m2, _ = snaps
    assert m2["format"] == 2 and "rank_only_universe" not in m2
    codes = pd.read_parquet(root / "v2" / "codes.parquet")
    assert "role" not in codes.columns and (codes["board"] == 2).all()


def test_v3_manifest_and_rank_only_rows(snaps, world):
    root, m2, m3 = snaps
    b = world[0]
    assert m3["format"] == 3 and m3["universe"] == m2["universe"]           # 可交易的股票范围不变
    ro = _codes_of(world, X.rank_only_mask(b))
    assert m3["rank_only_universe"] == ro and len(ro) == 18
    assert set(m3["universe"]).isdisjoint(ro)
    assert m3["v3_tables_skipped"] == ["balancesheet", "cashflow", "fina_indicator", "index_weight"]
    codes = pd.read_parquet(root / "v3" / "codes.parquet")
    assert set(codes["role"]) == {"main", "rank_only"}
    assert (codes.loc[codes["role"] == "main", "board"] == 2).all()
    assert codes.loc[codes["role"] == "rank_only", "board"].isin([0, 1]).all()
    g = pd.read_parquet(root / "v3" / "base_grids.parquet")
    assert set(g["ts_code"].str[:6]) == set(m3["universe"]) | set(ro)
    for t in ("daily", "daily_basic", "stk_limit", "adj_factor"):
        df = S._table(str(root / "v3"), m3, f"raw/{t}")
        rk = df[df["ts_code"].str[:6].isin(ro)]
        assert len(rk) > 0, t
        others = [c for c in df.columns if c not in X.RANK_ONLY_TABLES[t]]
        assert rk[others].isna().all().all(), t                              # 未登记的列置空
    for t in ("moneyflow", "margin_detail", "top_inst", "income", "cyq_perf"):
        df = S._table(str(root / "v3"), m3, f"raw/{t}")
        if df is not None:
            assert not df["ts_code"].str[:6].isin(ro).any(), t              # 其余原始表不含只用于排名的股票
    assert X.manifest_date_max(m3) <= X.END


def test_v3_refuses_placeholder_columns(world, tmp_path):
    with pytest.raises(X.SnapshotError, match="占位"):
        _export(world, tmp_path / "x", version=3, v3_tables_path=_pending_tables(tmp_path))
    assert not os.path.exists(tmp_path / "x") and not os.path.exists(str(tmp_path / "x") + ".partial")
    with pytest.raises(ValueError, match="格式"):
        _export(world, tmp_path / "y", version=4)


def _v3_tables(tmp_path, **cols):
    spec = {"balancesheet": {"rule": "fin", "columns": cols.get("balancesheet")},
            "cashflow": {"rule": "fin", "columns": None}, "fina_indicator": {"rule": "fin", "columns": None},
            "index_weight": {"rule": "trade", "columns": cols.get("index_weight")}}
    p = tmp_path / "v3_tables.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    return str(p)


def test_v3_extra_tables_follow_confirmed_columns_and_date_limits(world, tmp_path):
    b = world[0]
    main = _codes_of(world, X.universe_mask(b))
    ro = _codes_of(world, X.rank_only_mask(b))
    sz = lambda c: c + (".SH" if c.startswith("6") else ".SZ")          # noqa: E731
    rows = [("INSERT INTO balancesheet VALUES (?,?,?,?,?,?,?)", (sz(main[0]), "20210430", "", "20201231", "1", "10", "4")),
            ("INSERT INTO balancesheet VALUES (?,?,?,?,?,?,?)", (sz(main[0]), "20240429", "", "20231231", "1", "11", "5")),
            ("INSERT INTO index_weight VALUES (?,?,?,?)", ("000905.SH", sz(main[1]), "20210129", "0.5")),
            ("INSERT INTO index_weight VALUES (?,?,?,?)", ("000905.SH", sz(ro[0]), "20210129", "0.4")),
            ("INSERT INTO index_weight VALUES (?,?,?,?)", ("000905.SH", "830799.BJ", "20210129", "0.1")),
            ("INSERT INTO index_weight VALUES (?,?,?,?)", ("000905.SH", sz(main[1]), "20240131", "0.6"))]
    path = _v3_tables(tmp_path, balancesheet=["ts_code", "ann_date", "f_ann_date", "end_date", "report_type",
                                              "total_assets", "total_liab"],
                      index_weight=["index_code", "con_code", "trade_date", "weight"])
    m = _export(world, tmp_path / "s", version=3, v3_tables_path=path, skip_extra_tables=True,
                extra=EXTRA_SQL + rows)
    assert set(m["v3_tables"]) == {"balancesheet", "index_weight"}
    assert m["v3_tables_skipped"] == ["cashflow", "fina_indicator"]
    bs = S._table(str(tmp_path / "s"), m, "raw/balancesheet")
    assert list(bs["ann_date"]) == ["20210430"]                               # 2024 年才公告的年报不进
    iw = S._table(str(tmp_path / "s"), m, "raw/index_weight")
    assert set(iw["con_code"].str[:6]) == {main[1], ro[0]} and iw["trade_date"].max() <= X.END   # 北交所、2024 年的行不进
    assert X.manifest_date_max(m) <= X.END
    S.verify(str(tmp_path / "s"))


def test_v3_tables_spec_rejects_bad_entries(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"balancesheet": {"rule": "whatever", "columns": ["ts_code"]}}), encoding="utf-8")
    with pytest.raises(X.SnapshotError, match="规则"):
        X.load_v3_tables(str(p))
    p.write_text(json.dumps({"daily": {"rule": "trade", "columns": ["ts_code"]}}), encoding="utf-8")
    with pytest.raises(X.SnapshotError, match="重名"):
        X.load_v3_tables(str(p))
    p.write_text(json.dumps({"x_tbl": {"rule": "ann", "columns": ["ts_code", "ann_date", "list_date"]}}), encoding="utf-8")
    with pytest.raises(X.SnapshotError, match="禁止"):
        X.load_v3_tables(str(p))
    p.write_text(json.dumps({"x_tbl": {"rule": "ann", "columns": ["待贴"]}}), encoding="utf-8")
    assert X.load_v3_tables(str(p)) == ({}, ["x_tbl"])
    specs, pending = X.load_v3_tables()                                       # 仓库里的清单：列名已按 Zcode 清单填好
    assert pending == [] and set(specs) == {"balancesheet", "cashflow", "fina_indicator", "index_weight"}
    assert specs["index_weight"] == (("index_code", "con_code", "trade_date", "weight"), "trade")
    assert all(specs[t][1] == "fin" and specs[t][0][:2] == ("ts_code", "ann_date")
               for t in ("balancesheet", "cashflow", "fina_indicator"))


def test_v3_confirmed_table_missing_from_db_refuses(world, tmp_path):
    """列已确认的 v3 表在库里不存在 → 拒绝导出（不像 v2 那样只记进 missing_tables）。"""
    with pytest.raises(X.SnapshotError, match="不存在"):
        _export(world, tmp_path / "s", version=3)                           # 合成库里没有这四张表
    assert not os.path.exists(tmp_path / "s") and not os.path.exists(str(tmp_path / "s") + ".partial")


def test_guard_observation_dates(world):
    """守卫 2：只用于排名的股票的行也受同样的日期上限约束。"""
    b = world[0]
    ro = _codes_of(world, X.rank_only_mask(b))
    late = pd.DataFrame({"ts_code": [ro[0] + ".SZ"], "trade_date": ["20240102"], "open": ["1"], "close": ["1"],
                         "high": ["1"], "low": ["1"], "pre_close": ["1"], "vol": ["1"], "amount": ["1"]})
    with pytest.raises(X.SnapshotError, match="封存线"):
        X.validate_frame("raw/daily", late, ro)
    iw = pd.DataFrame({"index_code": ["000905.SH"], "con_code": ["000001.SZ"], "trade_date": ["20191231"],
                       "weight": ["1"]})
    with pytest.raises(X.SnapshotError, match="早于窗口"):
        X.validate_frame("raw/index_weight", iw, None)


def test_default_load_of_v3_equals_v2(snaps):
    root, _, _ = snaps
    b2 = S.load_base(str(root / "v2"), "research_snapshot")
    b3 = S.load_base(str(root / "v3"), "research_snapshot")
    assert set(b2) == set(b3) and "rank_only" not in b3
    for k, v in b2.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(v, b3[k], err_msg=k)
        else:
            assert v == b3[k], k
    import research_run as RR
    m2, m3 = S.verify(str(root / "v2")), S.verify(str(root / "v3"))
    for b, path, m in ((b2, root / "v2", m2), (b3, root / "v3", m3)):
        con = S.connect(str(path), manifest=m)
        try:
            RR.add_pit_grids(b, con, "research_snapshot")
        finally:
            con.close()
    for k in b2:
        if isinstance(b2[k], np.ndarray) and b2[k].ndim == 2:
            np.testing.assert_array_equal(b2[k], b3[k], err_msg=k)               # PIT 网格也相同


def test_guard_rank_only_never_selected(snaps, world):
    """守卫 1：只用于排名的股票不进股票池、不进选股结果和组合。"""
    root, _, m3 = snaps
    from vinf.alpha import evaluate as E
    b = S.load_base(str(root / "v3"), "research_snapshot", include_rank_only=True)
    ro = np.asarray(b["rank_only"], bool)
    assert ro.sum() == 18 and (np.asarray(b["board"])[ro] != 2).all() and b["N"] == len(m3["universe"]) + 18
    U = E.default_universe(b)
    assert not U[:, ro].any() and U.any()
    assert S.check_main_only(b, U)
    with pytest.raises(X.SnapshotError, match="非主板"):
        S.check_main_only(b, np.broadcast_to(ro, U.shape))
    with pytest.raises(X.SnapshotError, match="非主板"):
        S.check_main_only(b, ro)
    from vinf.alpha.portfolio_engine import PortfolioEngine, PortfolioConfig
    from vinf.bt.engine2 import ExecConfig
    score = np.where(ro[None, :], 100.0, np.random.default_rng(0).normal(size=(b["T"], b["N"])))  # 只用于排名的分数最高
    _, nav, trades = PortfolioEngine(b, ExecConfig(), PortfolioConfig()).run(score, 5, 5, "main")
    bought = {str(x.get("code"))[:6] for x in trades}
    assert bought and not bought & set(np.asarray(b["codes"]).astype(str)[ro])
    held = np.zeros(b["N"], bool)
    for c in bought:
        held[list(np.asarray(b["codes"]).astype(str)).index(c)] = True
    assert S.check_main_only(b, held)


def test_check_only_v3(world, tmp_path):
    b, tables = world
    con = _con(tables)
    try:
        rep = X.check_only(con, loader=lambda c, f: b, version=3, v3_tables_path=_pending_tables(tmp_path))
    finally:
        con.close()
    assert rep["format"] == 3 and rep["base"]["n_rank_only"] == 18 and rep["ok"]
    assert set(rep["v3_tables_pending"]) == {"balancesheet", "cashflow", "fina_indicator", "index_weight"}
    assert rep["tables"]["daily"]["rows_in_universe"] > 0 and not rep["tables"]["daily"]["errors"]
    con = _con(tables)
    try:
        rep = X.check_only(con, loader=lambda c, f: b, version=3)            # 仓库里的清单，合成库里没有这四张表
    finally:
        con.close()
    assert not rep["ok"] and set(rep["v3_tables_missing"]) == {"balancesheet", "cashflow", "fina_indicator",
                                                               "index_weight"}


def test_v3_date_columns_are_classified_explicitly():
    """v3 新增表的每个日期列都显式登记（V3_DATE_KINDS）；报告期 end_date 是期间标签，其余是观测日期。"""
    for t, kinds in X.V3_DATE_KINDS.items():
        assert t not in X.DATE_KINDS
        for c, k in kinds.items():
            assert X.date_kind(f"raw/{t}", c) == k
    assert X.date_kind("raw/balancesheet", "end_date") == X.PERIOD
    assert X.date_kind("raw/index_weight", "trade_date") == X.OBS
    assert X.date_kind("raw/fina_indicator", "some_new_date") == X.OBS            # 没登记的按观测日期（从严）
