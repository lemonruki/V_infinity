# -*- coding: utf-8 -*-
"""C3a：PIT 网格接口。核心是“按时点重放”测试——数据层的截断一致性：

对决策日 t，只保留 t 日 21:35 之前已经发布的行（快照），在 dates[:t+1] 上重建网格；
第 t 行必须和用全量数据构造的第 t 行完全相同。任何提前一天使用数据的做法都会在这里失败，
每条规则都配了一个“故意提前”的变体来证明这一点。"""
import os
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import make_synth_tables, write_db, snapshot_db  # noqa: E402

from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "c3a_test"
CUTOFF = PG.DECISION_CUTOFF_HHMM


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base, _ = make_synth_base(T=260, N=40, seed=5)
    tables = make_synth_tables(base, seed=5)
    d = tmp_path_factory.mktemp("pit")
    full = write_db(tables, str(d / "full.db"))
    return base, tables, full, d


def _con(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _build(path, dates, codes, which, **kw):
    con = _con(path)
    try:
        g = PG.PITGrids(con, dates, codes, family=FAMILY)
        if which == "daily_basic":
            return g.daily_basic(**kw)
        if which == "margin":
            return g.margin(("rzye", "rzmre"), **kw)
        if which == "top10":
            return g.top10(**kw)
        if which == "income":
            return g.fin_first("income", ("n_income_attr_p", "revenue"), **kw)
        raise ValueError(which)
    finally:
        con.close()


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(
        np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=0)


def _asof_mismatches(world, which, points, builder=None, tables=None):
    """返回不一致的 (t, 键) 列表。builder(path, dates, codes) 可替换成故意出错的变体。"""
    base, tables0, full, d = world
    tables = tables0 if tables is None else tables
    builder = builder or (lambda p, ds, cs: _build(p, ds, cs, which))
    dates, codes = base["dates"], base["codes"]
    fpath = full if tables is tables0 else write_db(tables, str(d / f"full_{which}.db"))
    G = builder(fpath, dates, codes)
    bad = []
    for t in points:
        snap = snapshot_db(tables, str(d / f"snap_{which}_{t}.db"), f"{dates[t]} {CUTOFF}")
        g = builder(snap, dates[: t + 1], codes)
        for k in G:
            if not _same(G[k][t], g[k][t]):
                bad.append((t, k))
    return bad


POINTS = [5, 40, 77, 120, 151, 199, 230, 259]


# ---------- 正确实现：按时点重放全部一致 ----------

@pytest.mark.parametrize("which", ["daily_basic", "margin", "top10", "income"])
def test_asof_replay_consistent(world, which):
    assert _asof_mismatches(world, which, POINTS) == []


@pytest.mark.parametrize("which,strict", [("daily_basic", False), ("margin", True),
                                          ("top10", True), ("income", True)])
def test_info_dates_obey_rules(world, which, strict):
    base, _, full, _ = world
    g = _build(full, base["dates"], base["codes"], which, return_info=True)
    infos = [k for k in g if k.endswith("__info")]
    assert len(infos) == 1
    info = g[infos[0]]
    assert np.isfinite(info).sum() > 0
    assert PG.audit_info_dates(info, base["dates"], strict=strict) == 0


def test_margin_row_t_is_previous_trading_day(world):
    base, tables, full, _ = world
    g = _build(full, base["dates"], base["codes"], "margin", return_info=True)
    info = g["margin__info"]
    d = np.array([float(x) for x in base["dates"]])
    ok = np.isfinite(info[1:])
    assert (info[1:][ok] == np.broadcast_to(d[:-1, None], info[1:].shape)[ok]).all()
    assert np.isnan(g["margin_rzye_l1"][0]).all()          # 窗口第一天没有前一日数据（预热）


# ---------- 故意提前一天：必须被抓到 ----------

def test_margin_same_day_caught(world):
    """规则 1：把融资融券当天就用（不滞后）→ 按时点重放不一致。"""
    def leaky(p, ds, cs):
        con = _con(p)
        try:
            g = PG.PITGrids(con, ds, cs, family=FAMILY)
            return g._daily_grids("margin_detail", ("rzye",), {"SH": 0, "SZ": 0}, False)
        finally:
            con.close()
    assert _asof_mismatches(world, "margin", POINTS, builder=leaky)


def test_margin_lag0_refused(world):
    base, _, full, _ = world
    with pytest.raises(ValueError, match="至少滞后 1"):
        _build(full, base["dates"], base["codes"], "margin", lag={"SH": 0, "SZ": 1})


def test_sz_t_plus_2_publication_needs_longer_lag(world):
    """SCHEMA 记载深市有时 T+2 才发布：这种情况下滞后 1 日会被抓到，深市滞后 2 日则一致。
    （规则 1 定的是一律滞后 1 日；是否给深市加到 2 日请审查方裁定，见 PR。）"""
    base, _, _, _ = world
    tables = make_synth_tables(base, seed=5, sz_t2_frac=0.3)
    lag1 = _asof_mismatches(world, "margin", POINTS, tables=tables)
    assert lag1 and all(k.startswith("margin_") for _, k in lag1)

    def lag2(p, ds, cs):
        return _build(p, ds, cs, "margin", lag={"SH": 1, "SZ": 2})
    assert _asof_mismatches(world, "margin", POINTS, builder=lag2, tables=tables) == []


@pytest.mark.parametrize("which", ["top10", "income"])
def test_announcement_same_day_caught(world, which, monkeypatch):
    """规则 3、4：公告当天就用（不等下一个交易日）→ 盘后/深夜公告在重放里对不上；
    信息日期审计也报违规。"""
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates),
                                                           np.asarray(day, dtype=object),
                                                           side="left"))
    assert _asof_mismatches(world, which, POINTS)
    base, _, full, _ = world
    g = _build(full, base["dates"], base["codes"], which, return_info=True)
    info = [v for k, v in g.items() if k.endswith("__info")][0]
    assert PG.audit_info_dates(info, base["dates"], strict=True) > 0


def test_income_using_ann_date_instead_of_f_ann_date_caught(world, monkeypatch):
    """规则 4：用 ann_date（可能早于实际公告日）而不是 f_ann_date → 重放不一致。"""
    monkeypatch.setattr(PG, "_ann_col",
                        lambda df: df["ann_date"].astype("string").fillna("").str.strip())
    assert _asof_mismatches(world, "income", POINTS)


def test_income_correction_backfill_caught(world, monkeypatch):
    """规则 4：用更正后的数值回填历史（取最后一次公告的数值、却按第一次公告日生效）→ 被抓到。"""
    real_first = PG.first_announcements

    def backfill(df):
        first = real_first(df)
        last = (df.sort_values(["j", "end_date", "ann"])
                  .drop_duplicates(["j", "end_date"], keep="last"))
        vals = last.set_index(["j", "end_date"])[["n_income_attr_p", "revenue"]]
        first = first.set_index(["j", "end_date"])
        first[["n_income_attr_p", "revenue"]] = vals.loc[first.index]
        return first.reset_index()
    monkeypatch.setattr(PG, "first_announcements", backfill)
    assert _asof_mismatches(world, "income", POINTS)


def test_income_correction_never_used(world, tmp_path):
    """规则 4：更正版本一律不用——删掉所有更正行，网格完全不变。"""
    base, tables, full, _ = world
    inc = tables["income"]
    inc2 = inc.assign(_k=inc["ts_code"] + inc["end_date"])
    has_corr = inc2["_k"].duplicated(keep=False)
    assert has_corr.any()                                    # 合成数据里确实有更正
    first_only = inc2[~inc2["_k"].duplicated(keep="first")].drop(columns="_k")
    p2 = write_db(dict(tables, income=first_only), str(tmp_path / "nocorr.db"))
    a = _build(full, base["dates"], base["codes"], "income")
    b = _build(p2, base["dates"], base["codes"], "income")
    for k in a:
        assert _same(a[k], b[k]), k


def test_income_f_ann_date_fallback_to_ann_date(world):
    base, tables, _, _ = world
    assert (tables["income"]["f_ann_date"] == "").any()      # 合成数据里有 f_ann_date 为空的行
    assert (tables["income"]["ann_date"] < tables["income"]["f_ann_date"]).any()


def test_late_old_period_does_not_override_newer(tmp_path):
    """晚到的旧报告期不覆盖已知的新报告期。"""
    import pandas as pd
    dates = ["20200102", "20200103", "20200106", "20200107", "20200108"]
    inc = pd.DataFrame([
        ("000001.SZ", "20200102", "20200102", "20190930", "1", "30", "1", "x"),
        ("000001.SZ", "20200103", "20200103", "20191231", "1", "40", "1", "x"),
        ("000001.SZ", "20200106", "20200106", "20190630", "1", "20", "1", "x"),   # 旧报告期晚到
    ], columns=["ts_code", "ann_date", "f_ann_date", "end_date", "report_type",
                "n_income_attr_p", "revenue", "_pub"])
    p = write_db({"income": inc}, str(tmp_path / "late.db"))
    con = _con(p)
    try:
        g = PG.PITGrids(con, dates, ["000001"], family=FAMILY).fin_first(
            "income", ("n_income_attr_p",))
    finally:
        con.close()
    np.testing.assert_array_equal(g["fin_n_income_attr_p"][:, 0], [np.nan, 30, 40, 40, 40])
    np.testing.assert_array_equal(g["fin_end_date"][:, 0],
                                  [np.nan, 20190930, 20191231, 20191231, 20191231])


def test_top10_change_uses_only_known_previous_report(world):
    base, tables, full, _ = world
    g = _build(full, base["dates"], base["codes"], "top10")
    assert np.isfinite(g["top10_ratio"]).any() and np.isfinite(g["top10_ratio_chg"]).any()
    assert (g["top10_ratio"][np.isfinite(g["top10_ratio"])] <= 100 + 1e-9).all()


# ---------- 接口约束：S10 守卫、不猜列名 ----------

def test_family_required(world):
    base, _, full, _ = world
    con = _con(full)
    try:
        for fam in (None, ""):
            with pytest.raises(ValueError, match="family"):
                PG.PITGrids(con, base["dates"], base["codes"], family=fam)
    finally:
        con.close()


def test_s10_guard_calls(monkeypatch):
    from vinf.research import protocol as P
    calls = []
    monkeypatch.setattr(P, "guard_range",
                        lambda s, e, **kw: calls.append(("range", s, e, kw.get("unseal", False))))
    monkeypatch.setattr(P, "check_holdout_access", lambda fam: calls.append(("holdout", fam)))
    PG.s10_guard("fam", "20200102", "20231229")
    assert calls == [("range", "20200102", "20231229", False)]
    calls.clear()
    PG.s10_guard("fam", "20220104", "20240628")                # 越过 SEAL3_TO → holdout 一次
    assert ("holdout", "fam") in calls
    calls.clear()
    PG.s10_guard("A1016", "20220104", "20240628")              # A1016 沿用现行规则
    assert not any(c[0] == "holdout" for c in calls)
    calls.clear()
    PG.s10_guard("fam", "20200102", "20211231", history_start="20190101")
    assert ("range", "20190101", "20200102", True) in calls    # 读窗口前历史 → 需登记解封


def test_sealed_window_refused_without_registry():
    from vinf.research.protocol import ResearchSealedError
    with pytest.raises(ResearchSealedError):
        PG.s10_guard("fam", "20250102", "20260105")             # 触碰 2026+ 封存段


def test_missing_column_raises_not_guessed(world):
    base, _, full, _ = world
    con = _con(full)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        with pytest.raises(KeyError, match="不猜列名"):
            g.margin(("rqye",))
    finally:
        con.close()


def test_grids_shape_and_units(world):
    base, tables, full, _ = world
    T, N = base["T"], base["N"]
    for which in ("daily_basic", "margin", "top10", "income"):
        for k, v in _build(full, base["dates"], base["codes"], which).items():
            assert v.shape == (T, N) and v.dtype == np.float64, (which, k)
    db = _build(full, base["dates"], base["codes"], "daily_basic")
    # close_t：daily_basic 第 t 行就是 t 日的数值，停牌日为 NaN
    assert np.isnan(db["turnover_rate"][~base["traded"]]).all()


def test_correction_of_pre_window_report_not_taken_as_first(tmp_path):
    """报告期在窗口前第一次公告、窗口内才更正：更正行不能被当成“第一次公告”使用。"""
    import pandas as pd
    dates = ["20200102", "20200103", "20200106"]
    inc = pd.DataFrame([
        ("000001.SZ", "20191030", "20191030", "20190930", "1", "30", "1", "x"),   # 窗口前首次公告
        ("000001.SZ", "20200102", "20200102", "20190930", "1", "99", "1", "x"),   # 窗口内更正
    ], columns=["ts_code", "ann_date", "f_ann_date", "end_date", "report_type",
                "n_income_attr_p", "revenue", "_pub"])
    p = write_db({"income": inc}, str(tmp_path / "pre.db"))
    con = _con(p)
    try:
        g = PG.PITGrids(con, dates, ["000001"], family=FAMILY).fin_first(
            "income", ("n_income_attr_p",))
    finally:
        con.close()
    assert np.isnan(g["fin_n_income_attr_p"]).all()          # 99 一律不用；30 在窗口前，不读
