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
        if which == "moneyflow":
            return g.moneyflow(**kw)
        if which == "margin":
            return g.margin(("rzye", "rzmre"), **kw)
        if which == "top10":
            return g.top10(**kw)
        if which == "income":
            return g.fin("income", ("n_income_attr_p", "revenue"), **kw)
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


def _late_pub_points(world, table, k=8):
    """泄漏测试专用的重放日：该表在当天 21:35 之后才发布的那些日子（当天就用会露馅）。"""
    base, tables, _, _ = world
    dates = base["dates"]
    pub = tables[table]["_pub"]
    days = sorted({d for d, hm in (x.split() for x in pub) if hm > CUTOFF and d in dates})
    idx = [dates.index(d) for d in days]
    return sorted(set(idx[:: max(1, len(idx) // k)][:k]))


def _ann_before_f_ann_points(world, k=8):
    """ann_date 早于实际公告日 f_ann_date 的那些行：在 (ann_date, f_ann_date] 之间的重放日会露馅。"""
    base, tables, _, _ = world
    inc = tables["income"]
    rows = inc[(inc["f_ann_date"] != "") & (inc["ann_date"] < inc["f_ann_date"])]
    idx = set()
    for a, f in zip(rows["ann_date"], rows["f_ann_date"]):
        t = int(PG.next_trade_idx(base["dates"], a))
        if t < base["T"] and base["dates"][t] < f:      # 中间夹着交易日：提前使用才露馅
            idx.add(t)
    idx = sorted(idx)
    return sorted(set(idx[:: max(1, len(idx) // k)][:k]))


# ---------- 正确实现：按时点重放全部一致 ----------

@pytest.mark.parametrize("which", ["daily_basic", "moneyflow", "margin", "top10", "income"])
def test_asof_replay_consistent(world, which):
    assert _asof_mismatches(world, which, POINTS) == []


@pytest.mark.parametrize("which,strict", [("daily_basic", False), ("moneyflow", False),
                                          ("margin", True), ("top10", True), ("income", True)])
def test_info_dates_obey_rules(world, which, strict):
    base, _, full, _ = world
    g = _build(full, base["dates"], base["codes"], which, return_info=True)
    infos = [k for k in g if k.endswith("__info")]
    assert len(infos) == 1
    info = g[infos[0]]
    assert np.isfinite(info).sum() > 0
    assert PG.audit_info_dates(info, base["dates"], strict=strict) == 0


def test_margin_lag_by_exchange(world):
    """裁定 1：沪市第 t 行用前 1 个交易日，深市用前 2 个交易日。"""
    base, tables, full, _ = world
    g = _build(full, base["dates"], base["codes"], "margin", return_info=True)
    info = g["margin__info"]
    d = np.array([float(x) for x in base["dates"]])
    sz = np.array([str(c).startswith(("0", "3")) for c in base["codes"]])
    for lag, cols in ((1, ~sz), (2, sz)):
        sub = info[lag:, cols]
        ok = np.isfinite(sub)
        assert ok.any()
        assert (sub[ok] == np.broadcast_to(d[:-lag, None], sub.shape)[ok]).all()
        assert np.isnan(g["margin_rzye_lag"][:lag, cols]).all()   # 窗口头几天没有对应数据（预热）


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


def test_sz_margin_with_one_day_lag_caught(world):
    """裁定 1：深市有时 t+2 才发布（合成数据默认 30% 深市行如此），深市只滞后 1 日 → 被抓到；
    默认（深市 2 日）一致（见 test_asof_replay_consistent[margin]）。"""
    def sz_lag1(p, ds, cs):
        return _build(p, ds, cs, "margin", lag={"SH": 1, "SZ": 1})
    bad = _asof_mismatches(world, "margin", POINTS, builder=sz_lag1)
    assert bad and all(k.startswith("margin_") for _, k in bad)


@pytest.mark.parametrize("which", ["top10", "income"])
def test_announcement_same_day_caught(world, which, monkeypatch):
    """规则 3、4：公告当天就用（不等下一个交易日）→ 盘后/深夜公告在重放里对不上；
    信息日期审计也报违规。"""
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates),
                                                           np.asarray(day, dtype=object),
                                                           side="left"))
    table = {"top10": "top10_holders", "income": "income"}[which]
    pts = _late_pub_points(world, table)
    assert pts                                               # 合成数据里有盘后/深夜公告
    assert _asof_mismatches(world, which, pts)
    base, _, full, _ = world
    g = _build(full, base["dates"], base["codes"], which, return_info=True)
    info = [v for k, v in g.items() if k.endswith("__info")][0]
    assert PG.audit_info_dates(info, base["dates"], strict=True) > 0


def test_income_using_ann_date_instead_of_f_ann_date_caught(world, monkeypatch):
    """规则 4：用 ann_date（可能早于实际公告日）而不是 f_ann_date → 重放不一致。"""
    monkeypatch.setattr(PG, "_ann_col",
                        lambda df: df["ann_date"].astype("string").fillna("").str.strip())
    pts = _ann_before_f_ann_points(world)
    assert pts
    assert _asof_mismatches(world, "income", pts)


def test_income_correction_backfill_caught(world, monkeypatch):
    """裁定 4：把更正后的数值回填到首次公告起的历史 → 按时点重放不一致。"""
    real = PG.PITGrids.fin_events

    def backfill(self, table, fields, **kw):
        ev = real(self, table, fields, **kw)
        last = ev.sort_values("ann").groupby(["j", "end_date"])[list(fields)].transform("last")
        ev[list(fields)] = last.to_numpy()              # 每次公告都用“最后一次”的数值
        return ev
    monkeypatch.setattr(PG.PITGrids, "fin_events", backfill)
    assert _asof_mismatches(world, "income", POINTS)


def test_income_correction_applies_only_from_its_availability(world, tmp_path):
    """裁定 4：更正从更正公告的下一个交易日起替换数值；之前的历史保留首次公告的值。
    做法：与“删掉全部更正行”的网格比，每只股票在它第一个更正生效日之前完全相同，之后确有不同。"""
    base, tables, full, _ = world
    inc = tables["income"]
    key = inc["ts_code"] + inc["end_date"]
    corr = inc[key.duplicated(keep="first")]
    assert len(corr)                                         # 合成数据里确实有更正
    p2 = write_db(dict(tables, income=inc[~key.duplicated(keep="first")]),
                  str(tmp_path / "nocorr.db"))
    a = _build(full, base["dates"], base["codes"], "income")
    b = _build(p2, base["dates"], base["codes"], "income")
    codes = [str(c) for c in base["codes"]]
    differs_after = 0
    for code, grp in corr.groupby(corr["ts_code"].str[:6]):
        j = codes.index(code)
        e = int(PG.next_trade_idx(base["dates"], grp["f_ann_date"].min()))
        for k in a:
            assert _same(a[k][:e, j], b[k][:e, j]), (code, k)
        differs_after += int(not _same(a["fin_n_income_attr_p"][e:, j],
                                       b["fin_n_income_attr_p"][e:, j]))
    assert differs_after > 0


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
        g = PG.PITGrids(con, dates, ["000001"], family=FAMILY).fin(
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
    """报告期在窗口前第一次公告、窗口内更正：更正行不是“第一次公告”（is_first=False）；
    按裁定 4 它从自己的下一个交易日起可用；窗口前的数值（30）一律不读。"""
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
        G = PG.PITGrids(con, dates, ["000001"], family=FAMILY)
        ev = G.fin_events("income", ("n_income_attr_p",))
        g = G.fin("income", ("n_income_attr_p",))
    finally:
        con.close()
    assert len(ev) == 1 and not ev["is_first"].iloc[0]
    np.testing.assert_array_equal(g["fin_n_income_attr_p"][:, 0], [np.nan, 99, 99])


def test_prior_check_window_is_three_years(tmp_path):
    """裁定 3：“窗口前是否公告过”最多往前看 3 年：4 年前的公告不算，3 年内的算。"""
    import pandas as pd
    dates = ["20200102", "20200103"]
    rows = [("000001.SZ", "20160105", "20160105", "20151231", "1", "1", "1", "x"),  # 4 年前
            ("000001.SZ", "20200102", "20200102", "20151231", "1", "2", "1", "x"),
            ("000002.SZ", "20170605", "20170605", "20170331", "1", "1", "1", "x"),  # 3 年内
            ("000002.SZ", "20200102", "20200102", "20170331", "1", "2", "1", "x")]
    inc = pd.DataFrame(rows, columns=["ts_code", "ann_date", "f_ann_date", "end_date",
                                      "report_type", "n_income_attr_p", "revenue", "_pub"])
    p = write_db({"income": inc}, str(tmp_path / "y3.db"))
    con = _con(p)
    try:
        ev = PG.PITGrids(con, dates, ["000001", "000002"], family=FAMILY).fin_events(
            "income", ("n_income_attr_p",))
    finally:
        con.close()
    first = dict(zip(ev["ts_code"].str[:6], ev["is_first"]))
    assert first == {"000001": True, "000002": False}


@pytest.mark.parametrize("table,has_f,keys", [("income", True, ("end_date", "report_type")),
                                              ("top10_holders", False, ("end_date",))])
def test_prior_check_sql_reads_no_value_columns(world, table, has_f, keys):
    """裁定 3：窗口前检查的 SQL 只读键列和日期列，不读任何数值列（sqlite 授权回调逐列记录）。"""
    base, _, full, _ = world
    con = _con(full)
    reads = set()

    def auth(action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_READ:
            reads.add((arg1, arg2))
        return sqlite3.SQLITE_OK
    try:
        cols, where = PG._prior_keys_sql(has_f, keys)
        sql = f"SELECT DISTINCT {', '.join(cols)} FROM [{table}] WHERE {where}"
        con.set_authorizer(auth)
        con.execute(sql, ("20170101", "20200102")).fetchall()
        con.set_authorizer(None)
    finally:
        con.close()
    cols = {c for t, c in reads if t == table}
    assert cols and cols <= {"ts_code", "end_date", "report_type", "ann_date", "f_ann_date"}, cols


def test_top10_change_ignores_later_announced_older_period(tmp_path):
    """一季报先于年报公告时，一季报的“上一期”只能是当时已公告的三季报，
    不能因为之后才公告的年报而改变（否则用到未来信息）。"""
    import pandas as pd
    dates = ["20200410", "20200413", "20200420", "20200428", "20200429"]
    rows = [("000001.SZ", "20191025", "20190930", "h", "1", "40", "c", "x"),   # 窗口前，不读
            ("000001.SZ", "20200410", "20200331", "h", "1", "50", "c", "x"),   # 一季报先公告
            ("000001.SZ", "20200427", "20191231", "h", "1", "45", "c", "x")]   # 年报后公告
    t10 = pd.DataFrame(rows, columns=["ts_code", "ann_date", "end_date", "holder_name",
                                      "hold_amount", "hold_ratio", "holder_type", "_pub"])
    p = write_db({"top10_holders": t10}, str(tmp_path / "t10.db"))
    con = _con(p)
    try:
        g = PG.PITGrids(con, dates, ["000001"], family=FAMILY).top10()
    finally:
        con.close()
    # 一季报从 20200413 起可用；窗口内没有已公告的更早报告期 → chg 为 NaN（而不是 50−45）
    np.testing.assert_array_equal(g["top10_ratio"][:, 0], [np.nan, 50, 50, 50, 50])
    assert np.isnan(g["top10_ratio_chg"][:, 0]).all()


def test_empty_window_returns_all_nan(tmp_path):
    """窗口内没有任何公告（例如重放的早期日子）：返回全 NaN 网格，不报错。"""
    import pandas as pd
    inc = pd.DataFrame([("000001.SZ", "20210301", "20210301", "20201231", "1", "1", "1", "x")],
                       columns=["ts_code", "ann_date", "f_ann_date", "end_date", "report_type",
                                "n_income_attr_p", "revenue", "_pub"])
    t10 = pd.DataFrame([("000001.SZ", "20191030", "20190930", "h", "1", "40", "c", "x"),
                        ("000001.SZ", "20200102", "20190930", "h", "1", "41", "c", "x")],
                       columns=["ts_code", "ann_date", "end_date", "holder_name",
                                "hold_amount", "hold_ratio", "holder_type", "_pub"])
    p = write_db({"income": inc, "top10_holders": t10}, str(tmp_path / "empty.db"))
    con = _con(p)
    try:
        G = PG.PITGrids(con, ["20200102", "20200103"], ["000001"], family=FAMILY)
        g = G.fin("income", ("n_income_attr_p",))
        m = G.fin_metrics()
        t = G.top10()                      # 窗口内唯一一行是窗口前报告期的更正 → 过滤后为空
    finally:
        con.close()
    assert np.isnan(g["fin_n_income_attr_p"]).all()
    assert all(np.isnan(v).all() for v in t.values())
    assert all(np.isnan(v).all() and v.shape == (2, 1) for v in m.values())
