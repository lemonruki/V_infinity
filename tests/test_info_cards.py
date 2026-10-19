# -*- coding: utf-8 -*-
"""R1b 候选卡 E6–E9：五张信息面表的 PIT 网格与事件定义，以及卡片登记。
按时点重放（决策时刻 21:35 的库快照）逐行复现网格和事件；当天生效、质押滞后不足、
用未公告的解禁这三种泄漏会被抓到；特征截断一致；事件定义的细节口径；卡片方向照 ALPHA_CANDIDATES 写定。"""
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

import vinf.alpha.features_info  # noqa: E402,F401  登记特征
from vinf.alpha import cards as C  # noqa: E402
from vinf.alpha import event_study as ES  # noqa: E402
from vinf.alpha import events_info as EI  # noqa: E402
from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import truncation  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "synthetic_test"
INFO = ("forecast", "express", "stk_holdertrade", "share_float", "pledge_stat", "daily_basic")


@pytest.fixture(scope="module")
def world():
    base, _ = make_synth_base(T=320, N=90, seed=6)
    tables = make_synth_tables(base, seed=6)
    return base, {k: tables[k] for k in INFO}


def _con(tables):
    return load_into(sqlite3.connect(":memory:"), tables)


def _g(con, base, dates=None):
    return PG.PITGrids(con, dates or base["dates"], base["codes"], family=FAMILY)


def _grids(con, base, dates=None):
    try:
        g = _g(con, base, dates)
        return {**g.info_event_grids(), **g.unlock_ahead(), **g.pledge()}
    finally:
        con.close()


@pytest.fixture(scope="module")
def full(world):
    base, tables = world
    return _grids(_con(tables), base)


def _rows(full, base):
    """要核对的行：每个事件网格有值的行及前后一行，再加首尾。"""
    rows = {0, base["T"] - 1}
    for k in ("ev_fcst_up", "ev_yoy_ann", "ev_insider_net"):
        for t in np.flatnonzero(np.isfinite(full[k]).any(axis=1))[::6]:
            rows.update({t - 1, t, t + 1})
    chg = np.nan_to_num(np.diff(full["pledge_ratio_lag"], axis=0), nan=1.0) != 0
    for t in np.flatnonzero(chg.any(axis=1))[::7]:
        rows.update({t, t + 1})
    return sorted(r for r in rows if 0 <= r < base["T"])


def _mismatch(base, tables, rows, full=None):
    full = full or _grids(_con(tables), base)
    bad = {}
    for t in rows:
        cut = f"{base['dates'][t]} {PG.DECISION_CUTOFF_HHMM}"
        snap = _grids(_con({k: v[v["_pub"] <= cut] for k, v in tables.items()}), base, base["dates"][: t + 1])
        for k, g in snap.items():
            a, b = full[k][t], g[t]
            n = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
            if n:
                bad[k] = bad.get(k, 0) + n
    return bad


def test_grids_are_populated(full):
    assert np.isfinite(full["ev_fcst_up"]).sum() >= 10
    assert np.isfinite(full["ev_yoy_ann"]).sum() >= 30
    assert np.isfinite(full["ev_insider_net"]).sum() >= 100
    assert (full["unlock_ahead_ratio"] > 0).sum() >= 100
    assert np.isfinite(full["pledge_ratio_lag"]).mean() > 0.8


def test_as_of_replay_reproduces_rows(world, full):
    base, tables = world
    assert _mismatch(base, tables, _rows(full, base), full) == {}


def test_same_day_use_is_caught(world, full, monkeypatch):
    base, tables = world
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates), np.asarray(day, dtype=object),
                                                           side="left"))
    bad = _mismatch(base, tables, _rows(full, base))
    assert bad.get("ev_insider_net", 0) > 0 and bad.get("ev_yoy_ann", 0) > 0


def test_short_pledge_lag_is_caught(world, full, monkeypatch):
    base, tables = world
    monkeypatch.setattr(PG, "PLEDGE_LAG", 1)
    assert _mismatch(base, tables, _rows(full, base)).get("pledge_ratio_lag", 0) > 0


def test_unannounced_unlocks_are_caught(world, full, monkeypatch):
    """泄漏：把解禁安排当成一开始就已知（不看公告日）。"""
    base, tables = world
    real = PG.PITGrids.float_events
    monkeypatch.setattr(PG.PITGrids, "float_events", lambda self: real(self).assign(eff=0))
    rows = sorted(set(_rows(full, base)) | set(range(0, base["T"], 9)))
    assert _mismatch(base, tables, rows).get("unlock_ahead_ratio", 0) > 0


def test_pledge_lag_and_unlock_window_rules(world, full):
    base, tables = world
    d = base["dates"]
    pl = tables["pledge_stat"]
    ci = {str(c): j for j, c in enumerate(base["codes"])}
    r = pl.iloc[40]
    j, k = ci[r["ts_code"][:6]], d.index(r["end_date"])
    if k + 1 + PG.PLEDGE_LAG < base["T"]:
        assert full["pledge_ratio_lag"][k + 1 + PG.PLEDGE_LAG, j] == pytest.approx(float(r["pledge_ratio"]))
    sf = tables["share_float"]
    for _, r in sf.head(20).iterrows():
        j = ci[r["ts_code"][:6]]
        for t in range(base["T"]):
            dt = pd.Timestamp(d[t])
            in_win = dt - pd.Timedelta(days=PG.UNLOCK_AFTER_DAYS) <= pd.Timestamp(r["float_date"]) \
                <= dt + pd.Timedelta(days=PG.UNLOCK_BEFORE_DAYS)
            if full["unlock_ahead_ratio"][t, j] == 0:
                assert not (in_win and r["ann_date"] < d[t])     # 已公告、在窗口内的解禁一定被计入


def test_features_truncation_consistent(world, full):
    base, _ = world
    b = dict(base)
    b.update(full)
    b["margin_rzye_lag"] = np.abs(np.random.default_rng(1).normal(1e8, 3e7, (base["T"], base["N"])))   # 元
    b["circ_mv"] = base["total_mv"] * 0.6
    names = [n for c in ("E6", "E7", "E8", "E9") for n in C.CARDS[c].features]
    assert len(names) == 6
    for n in names:
        ok, det = truncation.check_feature(R.get(n), b, n_points=5)
        assert ok, (n, det["failures"])
        assert np.isfinite(R.get(n).compute(b)).any(), n


# ---------- 事件定义的口径（手写小表） ----------

def _tiny(tables, dates=("20200102", "20200103", "20200106", "20200107", "20200108", "20200109",
                         "20200110", "20200113", "20200114", "20200115")):
    con = _con(tables)
    return con, PG.PITGrids(con, list(dates), ["000001", "000002"], family=FAMILY)


def _empty(cols):
    return pd.DataFrame(columns=list(cols))


def test_forecast_upgrade_compares_only_with_earlier_forecasts():
    fc = pd.DataFrame([
        ("000001.SZ", "20200103", "20191231", "预增", 10, 30),     # mid 20
        ("000001.SZ", "20200107", "20191231", "修正", 40, 60),     # mid 50 → 上修 30
        ("000001.SZ", "20200109", "20200331", "预增", 0, 10),      # 另一报告期：没有更早的 → NaN
        ("000002.SZ", "20200106", "20191231", "预减", -50, -30),   # 另一只股票：没有更早的
    ], columns=PG.FORECAST_COLS)
    con, g = _tiny({"forecast": fc, "express": _empty(PG.EXPRESS_COLS)})
    try:
        ev = EI.e6_events(g, "fcst_upgrade")
        f = g.forecast_events()
    finally:
        con.close()
    assert list(ev["ann_date"]) == ["20200107"] and ev["magnitude"].iloc[0] == pytest.approx(30)
    assert f["upgrade"].isna().sum() == 3


def test_yoy_beat_first_qualifying_announcement_only():
    fc = pd.DataFrame([("000001.SZ", "20200103", "20191231", "预增", 60, 80),
                       ("000001.SZ", "20200108", "20191231", "修正", 120, 140)], columns=PG.FORECAST_COLS)
    ex = pd.DataFrame([("000001.SZ", "20200110", "20191231", 130.0),
                       ("000002.SZ", "20200106", "20191231", 49.0)], columns=PG.EXPRESS_COLS)
    con, g = _tiny({"forecast": fc, "express": ex})
    try:
        b50, b100 = EI.e6_events(g, "yoy_beat_50"), EI.e6_events(g, "yoy_beat_100")
    finally:
        con.close()
    assert list(b50["ann_date"]) == ["20200103"]                 # 49% 不够；之后的重复不算新事件
    assert list(b100["ann_date"]) == ["20200108"]


def test_holdertrade_events_merge_and_pledge_attribute():
    ht = pd.DataFrame([("000001.SZ", "20200106", "G", "IN", 0.5), ("000001.SZ", "20200106", "C", "DE", 0.2),
                       ("000002.SZ", "20200107", "C", "IN", 1.0), ("000002.SZ", "20200108", "G", "DE", 0.3)],
                      columns=PG.HOLDERTRADE_COLS)
    con, g = _tiny({"stk_holdertrade": ht})
    try:
        inc, exe, dec = (EI.e7_events(g, k) for k in EI.E7_KINDS)
        pledge = np.arange(20, dtype=float).reshape(10, 2)
        withp = EI.e7_events(g, "increase_any", pledge=pledge)
    finally:
        con.close()
    assert list(zip(inc["code"], inc["magnitude"].round(6))) == [("000001", 0.3), ("000002", 1.0)]
    assert list(exe["code"]) == ["000001"] and exe["magnitude"].iloc[0] == pytest.approx(0.5)
    assert list(dec["ann_date"]) == ["20200108"]
    # 000001 公告 20200106 → 决策日 20200107（第 3 行）
    assert withp["pledge_ratio"].tolist() == [pledge[3, 0], pledge[4, 1]]


def _sf_wan(rows):
    """share_float 测试行：(代码, 公告日, 解禁日, 解禁万股)。表里的 float_share 是“股”（补充二十一），这里 × 1e4 写进表；
    每行一个不同的 holder_name，share_type 相同（去重键的 6 列不完全相同，不会被去重）。"""
    return pd.DataFrame([(c, a, f, w * 1e4, f"holder{i}", "首发原股东限售股份") for i, (c, a, f, w) in enumerate(rows)],
                        columns=list(PG.FLOAT_COLS))


def test_unlock_event_fires_when_cumulative_known_ratio_reaches_threshold():
    """D-R1b-3：比例 = 解禁股数 ÷ 公告前一交易日的流通股本（daily_basic.float_share，万股）。"""
    sf = _sf_wan([("000001.SZ", "20191001", "20200301", 3.0),        # 公告早于窗口 → 用窗口第一天 100 → 3%
                       ("000001.SZ", "20200201", "20200301", 4.0),        # 前一交易日 0102 → 100 → 4%，累计 7%
                       ("000002.SZ", "20190101", "20200301", 6.0)])       # 早就公告 → 6% → 解禁前 31 天
    db = pd.DataFrame([("000001.SZ", "20200102", 100.0), ("000001.SZ", "20200203", 200.0),   # 公告后才变
                       ("000002.SZ", "20200102", 100.0), ("000002.SZ", "20200203", 100.0)],
                      columns=["ts_code", "trade_date", "float_share"])
    con, g = _tiny({"share_float": sf, "daily_basic": db}, dates=("20200102", "20200203", "20200302"))
    try:
        fe = g.float_events()
        ev = EI.e8_events(g)
    finally:
        con.close()
    assert fe["float_ratio"].tolist() == pytest.approx([3.0, 4.0, 6.0])
    assert fe["base_fallback"].tolist() == [True, False, True]
    ev = ev.set_index("code")
    assert ev.loc["000001", "ann_date"] == "20200201" and ev.loc["000001", "magnitude"] == pytest.approx(7.0)
    assert ev.loc["000002", "ann_date"] == "20200130"                    # 20200301 − 31 天


def test_unlock_ratio_uses_pre_window_float_share_from_2017(monkeypatch):
    """D-R1b-8（用户 2026-10-12 裁定，与财报预热同一口径）：公告早于窗口时，给了 fin_history_start 就读窗口前
    daily_basic 的 float_share（只读 ts_code、trade_date、float_share 三列，trade_date ∈ [fin_start, 窗口第一天)），
    取公告日之前最近的值；公告日不晚于 fin_start 的仍退回窗口第一天的流通股本。"""
    sf = _sf_wan([("000001.SZ", "20191001", "20200301", 3.0),        # 公告前最近 20190930 → 50 → 6%
                       ("000001.SZ", "20200201", "20200301", 4.0),        # 窗口内：前一交易日 0102 → 100 → 4%
                       ("000002.SZ", "20190104", "20200301", 6.0),        # 公告前最近 20181228 → 200 → 3%
                       ("000002.SZ", "20161201", "20200310", 5.0)])       # 早于 fin_start → 窗口第一天 100 → 5%
    db = pd.DataFrame([("000001.SZ", "20170103", 10.0), ("000001.SZ", "20190930", 50.0),
                       ("000001.SZ", "20191008", 70.0),                   # 公告之后 → 不能用
                       ("000002.SZ", "20181228", 200.0), ("000002.SZ", "20190104", 999.0),   # 公告当天 → 不能用
                       ("000001.SZ", "20200102", 100.0), ("000001.SZ", "20200203", 200.0),
                       ("000002.SZ", "20200102", 100.0), ("000002.SZ", "20200203", 100.0)],
                      columns=["ts_code", "trade_date", "float_share"])
    db["turnover_rate"] = 1.0                                             # 窗口前不许读的列
    con = _con({"share_float": sf, "daily_basic": db})
    reads = []
    real = PG.PITGrids._read

    def spy(self, table, cols, where, params, **kw):
        reads.append((table, tuple(cols), tuple(params)))
        return real(self, table, cols, where, params, **kw)
    monkeypatch.setattr(PG.PITGrids, "_read", spy)
    dates = ["20200102", "20200203", "20200302"]
    try:
        g = PG.PITGrids(con, dates, ["000001", "000002"], family=FAMILY, fin_history_start="20170102")
        fe = g.float_events()
        g0 = PG.PITGrids(con, dates, ["000001", "000002"], family=FAMILY)      # 不给 fin_history_start：不读窗口前
        fe0 = g0.float_events()
    finally:
        con.close()
    assert fe["float_ratio"].tolist() == pytest.approx([6.0, 4.0, 3.0, 5.0])
    assert fe["base_src"].tolist() == ["pre_window", "window", "pre_window", "window_first"]
    assert fe["base_fallback"].tolist() == [False, False, False, True]
    assert g.pre_window_reads == [("daily_basic.float_share", "20170102")]
    pre = [r for r in reads if r[0] == "daily_basic" and r[2] and str(r[2][-1]) <= dates[0]]
    assert pre and all(r[1] == PG.FLOAT_BASE_COLS and r[2][0] >= PG.FIN_HISTORY_FLOOR for r in pre)
    assert fe0["base_src"].tolist() == ["window_first", "window", "window_first", "window_first"]
    assert g0.pre_window_reads == []


def test_events_as_of_replay(world):
    """事件定义也是 PIT 的：决策日 ≤ t 的事件，用 t 日 21:35 的快照生成和用全量库生成完全相同。"""
    base, tables = world
    d = base["dates"]

    def events(tbl, dates):
        con = _con(tbl)
        try:
            g = _g(con, base, dates)
            out = {}
            for c in ("E6", "E7", "E8"):
                for e in C.CARDS[c].events:
                    ev = C.build_events(c, e.name, g)
                    _, td = ES.align_events(dates, base["codes"], ev)
                    out[e.name] = ev.assign(td=td)
            return out
        finally:
            con.close()
    full = events(tables, d)
    assert sum(len(v) for v in full.values()) > 50
    for t in (60, 150, 240, 319):
        cut = f"{d[t]} {PG.DECISION_CUTOFF_HHMM}"
        snap = events({k: v[v["_pub"] <= cut] for k, v in tables.items()}, d[: t + 1])
        for name in full:
            a = full[name][full[name]["td"] <= t].drop(columns="td").reset_index(drop=True)
            b = snap[name][snap[name]["td"] <= t].drop(columns="td").reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b, check_dtype=False, obj=f"{name}@{t}")


def test_missing_columns_raise(world):
    base, tables = world
    for table, method in (("forecast", "forecast_events"), ("express", "express_events"),
                          ("stk_holdertrade", "holdertrade_events"), ("share_float", "float_events"),
                          ("pledge_stat", "pledge")):
        t = dict(tables)
        t[table] = t[table].drop(columns=[c for c in t[table].columns if c not in ("ts_code", "_pub")][-1])
        con = _con(t)
        try:
            with pytest.raises(KeyError, match=table):
                getattr(_g(con, base), method)()
        finally:
            con.close()


# ---------- 卡片 ----------

def test_cards_follow_alpha_candidates():
    assert C.check_consistency(R.REGISTRY) == []
    exp = {"E6": 1, "E7": 1, "E8": -1, "E9": -1}                # docs/ALPHA_CANDIDATES.md 的事先方向
    assert {k: C.CARDS[k].sign_prior for k in exp} == exp
    assert all(C.CARDS[k].status == "registered" for k in exp)
    ev_sign = {e.name: e.sign_prior for c in C.CARDS.values() for e in c.events}
    assert ev_sign["E7_decrease_any"] == -1 and ev_sign["E7_increase_any"] == 1
    assert ev_sign["E8_unlock_5pct"] == -1 and ev_sign["E6_fcst_upgrade"] == 1
    assert {k: C.CARDS[k].n_trials for k in exp} == {"E6": 5, "E7": 4, "E8": 2, "E9": 2}
    for k in exp:
        for f in C.CARDS[k].features:
            assert R.get(f).sign_prior == exp[k]


def test_card_events_run_through_event_study(world, tmp_path):
    base, tables = world
    con = _con(tables)
    try:
        g = _g(con, base)
        ev = C.build_events("E7", "E7_increase_any", g)
    finally:
        con.close()
    e = next(x for x in C.CARDS["E7"].events if x.name == "E7_increase_any")
    p = tmp_path / "t.jsonl"
    res = ES.event_study(base, ev, family=FAMILY, name=e.name, horizons=e.horizons,
                         primary_h=e.primary_h, min_controls=1, _trials_path=str(p))
    assert res["n_input"] == len(ev) and res["n_used"] > 0
    assert json.loads(p.read_text(encoding="utf-8").splitlines()[-1])["factor"] == e.name
