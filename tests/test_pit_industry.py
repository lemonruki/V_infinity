# -*- coding: utf-8 -*-
"""C8 PIT 申万一级行业网格（index_member_all 的 in_date / out_date）：
逐格与独立实现一致；按时点重放（决策时刻 21:35 的库快照）复现每一行；提前一天用、用当前分类回填历史
这两种泄漏会被重放测试抓到；截断一致；缺列报错；接入事件研究对照组和 C5 中性化。"""
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

from vinf.alpha import event_study as ES  # noqa: E402
from vinf.alpha import model as M  # noqa: E402
from vinf.alpha.evaluate import default_universe  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "synthetic_test"


def _con(tables):
    return load_into(sqlite3.connect(":memory:"), tables)


def _snapshot(tables, cutoff):
    """决策时刻的库快照（只取行业表，重放只用到它）。"""
    sw = tables["index_member_all"]
    return {"index_member_all": sw[sw["_pub"] <= cutoff]}


@pytest.fixture(scope="module")
def world():
    base, _ = make_synth_base(T=260, N=90, seed=4)
    tables = make_synth_tables(base, seed=4)
    con = _con(tables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry(return_info=True)
    finally:
        con.close()
    return base, tables, g


def _final_rows(tables):
    sw = tables["index_member_all"]
    return sw.sort_values("_pub", kind="stable").drop_duplicates("_key", keep="last")


def _brute(rows, dates, codes):
    """独立实现：逐格找 in_date < dates[t] 且 out_date ≥ dates[t-1] 的记录（进出都滞后一个交易日），
    取 in_date 最晚的。"""
    ci = {c: j for j, c in enumerate(codes)}
    g = np.full((len(dates), len(codes)), np.nan)
    for t, d in enumerate(dates):
        prev = dates[t - 1] if t else d
        ok = (rows["in_date"] < d) & (rows["out_date"].isna() | (rows["out_date"] >= prev))
        for _, r in rows[ok].sort_values("in_date").iterrows():
            g[t, ci[r["ts_code"][:6]]] = float(r["l1_code"][:6])
    return g


def _reclass_days(tables, dates):
    rows = _final_rows(tables)
    new = rows[rows["in_date"].isin(dates)]
    return sorted({dates.index(d) for d in new["in_date"]})


def test_matches_independent_implementation(world):
    base, tables, g = world
    exp = _brute(_final_rows(tables), base["dates"], [str(c) for c in base["codes"]])
    np.testing.assert_array_equal(g["sw_l1"], exp)
    assert np.isfinite(g["sw_l1"]).mean() > 0.8
    # 合成数据里确实有：调整行业、两种 out_date 口径、生效当天深夜才公告、窗口内才有行业
    rows = _final_rows(tables)
    assert (rows["out_date"].notna() & (rows["out_date"] >= base["dates"][0])).sum() >= 10
    assert rows["_pub"].str.endswith("2330").sum() >= 3


def test_info_dates_strictly_before_decision_day(world):
    base, _, g = world
    assert PG.audit_info_dates(g["sw_l1__info"], base["dates"], strict=True) == 0


def test_reclassification_switches_on_next_trading_day(world):
    base, tables, g = world
    d = base["dates"]
    rows = _final_rows(tables)
    ci = {str(c): j for j, c in enumerate(base["codes"])}
    n = 0
    for _, r in rows[rows["in_date"].isin(d) & rows["in_date"].gt(d[0])].iterrows():
        j, k = ci[r["ts_code"][:6]], d.index(r["in_date"])
        old = rows[(rows["ts_code"] == r["ts_code"]) & rows["out_date"].notna()
                   & (rows["out_date"] >= d[0]) & (rows["in_date"] < r["in_date"])]
        if old.empty or k + 1 >= len(d):
            continue
        new_v = float(r["l1_code"][:6])
        assert g["sw_l1"][k + 1, j] == new_v                 # in_date 的下一个交易日起生效
        assert g["sw_l1"][k, j] != new_v                     # in_date 当天的计划用不上
        # 退出也滞后：in_date 当天仍是旧行业（out_date 无论等于 in_date 还是它的前一天），不留空档
        assert g["sw_l1"][k, j] == float(old.iloc[0]["l1_code"][:6])
        n += 1
    assert n >= 10


def _replay_mismatch(base, tables, grid_fn, rows_t):
    """按时点重放：对每个 t，用 dates[t] 21:35 的库快照、窗口 dates[:t+1] 重算，比较第 t 行。"""
    full = grid_fn(_con({"index_member_all": tables["index_member_all"]}), base["dates"])
    bad = 0
    for t in rows_t:
        cut = f"{base['dates'][t]} {PG.DECISION_CUTOFF_HHMM}"
        con = _con(_snapshot(tables, cut))
        try:
            snap = grid_fn(con, base["dates"][: t + 1])
        finally:
            con.close()
        bad += int((~((full[t] == snap[t]) | (np.isnan(full[t]) & np.isnan(snap[t])))).sum())
    return bad


def _pit_fn(base):
    def f(con, dates):
        try:
            return PG.PITGrids(con, dates, base["codes"], family=FAMILY).industry()["sw_l1"]
        finally:
            con.close()
    return f


def _check_rows(base, tables):
    ks = _reclass_days(tables, base["dates"])
    rows = sorted({x for k in ks for x in (k - 1, k, k + 1) if 0 <= x < base["T"]})
    return rows + [0, base["T"] - 1]


def test_as_of_replay_reproduces_every_checked_row(world):
    base, tables, _ = world
    assert _replay_mismatch(base, tables, _pit_fn(base), _check_rows(base, tables)) == 0


def test_using_in_date_same_day_is_caught(world, monkeypatch):
    """泄漏 1：in_date 当天就生效（不滞后）。当天 23:30 才公告的调整会在重放里露馅。"""
    base, tables, _ = world
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates),
                                                           np.asarray(day, dtype=object), side="left"))
    assert _replay_mismatch(base, tables, _pit_fn(base), _check_rows(base, tables)) > 0


def test_backfilling_current_classification_is_caught(world):
    """泄漏 2：不看 in_date / out_date，用每只股票当前（最新）的分类回填全部历史。"""
    base, tables, _ = world
    codes = [str(c) for c in base["codes"]]

    def latest(con, dates):
        try:
            df = pd.read_sql_query("SELECT ts_code, l1_code, in_date FROM index_member_all", con)
        finally:
            con.close()
        df = df.sort_values("in_date").drop_duplicates("ts_code", keep="last")
        g = np.full((len(dates), len(codes)), np.nan)
        for _, r in df.iterrows():
            if r["ts_code"][:6] in codes:
                g[:, codes.index(r["ts_code"][:6])] = float(r["l1_code"][:6])
        return g
    assert _replay_mismatch(base, tables, latest, _check_rows(base, tables)) > 0


def test_truncation_consistent(world):
    base, tables, g = world
    for t in (40, 130, 259):
        con = _con(tables)
        try:
            part = PG.PITGrids(con, base["dates"][: t + 1], base["codes"], family=FAMILY).industry()
        finally:
            con.close()
        np.testing.assert_array_equal(part["sw_l1"], g["sw_l1"][: t + 1])


def test_missing_columns_and_bad_codes(world):
    base, tables, _ = world
    sw = tables["index_member_all"].drop(columns=["out_date"])
    con = _con({"index_member_all": sw})
    try:
        with pytest.raises(KeyError, match="out_date"):
            PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry()
    finally:
        con.close()
    sw = tables["index_member_all"].copy()
    sw.loc[sw["ts_code"] == sw["ts_code"].iloc[0], "l1_code"] = "XX0001.SI"   # 该股所有版本
    con = _con({"index_member_all": sw})
    try:
        with pytest.raises(ValueError, match="6 位数字"):
            PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry()
        with pytest.raises(ValueError, match="l1"):
            PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry(level="l2")
        with pytest.raises(ValueError, match="family"):
            PG.PITGrids(con, base["dates"], base["codes"], family="")
    finally:
        con.close()


def test_sql_reads_only_rows_valid_in_window(world):
    """只读窗口内有效过的记录：窗口之前早已结束（out_date 2009）的旧记录一条也不读。"""
    base, tables, _ = world
    con = _con(tables)
    seen = []
    con.set_trace_callback(seen.append)
    try:
        PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry()
        n = con.execute("SELECT COUNT(*) FROM index_member_all WHERE out_date='20091231'").fetchone()[0]
    finally:
        con.close()
    sql = [s for s in seen if "index_member_all" in s and s.lstrip().upper().startswith("SELECT")
           and "COUNT" not in s]
    assert sql and all("in_date < " in s and "out_date >= " in s for s in sql)
    assert n > 0                                              # 合成数据里确实有这种旧记录


# ---------- 接入事件研究和中性化 ----------

@pytest.fixture(scope="module")
def ind_base():
    base, s = make_base(T=700, N=300, seed=12, ext=False)
    con = _con(make_synth_tables(base, seed=12))
    try:
        base["sw_l1"] = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).industry()["sw_l1"]
    finally:
        con.close()
    return base, s


def _events(base, n, seed):
    rng = np.random.default_rng(seed)
    U = default_universe(base)
    rows = []
    while len(rows) < n:
        t, j = int(rng.integers(60, 600)), int(rng.integers(0, base["N"]))
        if U[t, j]:
            rows.append((base["codes"][j], base["dates"][t - 1]))
    return pd.DataFrame(rows, columns=["code", "ann_date"])


def test_event_study_uses_pit_industry_from_base(ind_base, tmp_path):
    base, _ = ind_base
    ev = _events(base, 60, seed=3)
    kw = dict(family=FAMILY, min_controls=1, _trials_path=str(tmp_path / "t.jsonl"))
    auto = ES.event_study(base, ev, **kw)
    explicit = ES.event_study(base, ev, industry=base["sw_l1"], **kw)
    assert auto["control"] == "industry+size"
    pd.testing.assert_frame_equal(auto["events"], explicit["events"])
    size_only = ES.event_study(base, ev, industry=None, **kw)
    assert size_only["control"] == "size_only"
    # sw_l1 是当前截面、不是 PIT（D-C8-5）：用到时结果和报告都要标注
    assert auto["industry_note"] == explicit["industry_note"] == "行业 = 当前截面"
    assert "行业 = 当前截面" in ES.to_markdown(auto)
    assert size_only["industry_note"] is None and "行业 = 当前截面" not in ES.to_markdown(size_only)
    other = ES.event_study(base, ev, industry=np.asarray(base["sw_l1"]).copy(), **kw)
    assert other["industry_note"] is None                      # 调用方给的其他行业标签不加这条标注
    # 对照股都和事件股同一个 PIT 行业（按决策日 td 那一行）
    U = default_universe(base)
    sw = base["sw_l1"]
    for _, e in auto["events"].head(10).iterrows():
        j, td = int(e["j"]), int(e["td"])
        bucket = ES._size_bucket(base["total_mv"][td], U[td], 5)
        cand = (U[td] & (sw[td] == sw[td, j]) & (bucket == bucket[j])
                & base["traded"][td + 1] & ~base["limit_up_open"][td + 1] & ~base["delist"][td + 1])
        assert 1 <= e["n_controls"] <= cand.sum() - 1          # 去掉事件股自己


def test_event_with_missing_industry_is_dropped(ind_base, tmp_path):
    base, _ = ind_base
    b = dict(base)
    sw = base["sw_l1"].copy()
    U = default_universe(base)
    t, j = 300, int(np.flatnonzero(U[300] & base["traded"][301] & ~base["limit_up_open"][301])[0])
    sw[t, j] = np.nan
    b["sw_l1"] = sw
    ev = pd.DataFrame({"code": [base["codes"][j]], "ann_date": [base["dates"][t - 1]]})
    res = ES.event_study(b, ev, family=FAMILY, min_controls=1, _trials_path=str(tmp_path / "t.jsonl"))
    assert res["n_used"] == 0 and res["drops"]["no_controls"] == 1


def test_walk_forward_does_not_default_to_sw_l1(ind_base, tmp_path):
    base, s = ind_base
    U = default_universe(base)
    sw = base["sw_l1"]
    r = M.neutralize(s, U, how="industry+size", mv=base["total_mv"], industry=sw)
    t = 400
    m = U[t] & np.isfinite(r[t])
    for g in np.unique(sw[t, m]):
        assert abs(r[t, m & (sw[t] == g)].mean()) < 1e-8
    assert np.isnan(r[t, U[t] & np.isnan(sw[t])]).all()       # 没有行业的股票不参与
    feats = {"planted": s, "noise": np.random.default_rng(5).standard_normal(s.shape)}
    p = str(tmp_path / "t.jsonl")
    # D-C8-5：sw_l1 不是 PIT。base 里有 sw_l1 也不会自动拿来做行业中性化，要用必须显式传 industry
    with pytest.raises(ValueError, match="industry"):
        M.walk_forward_predict(base, feats, lambda: M.Ridge(), h=10, neutralize_how="industry+size",
                               family=FAMILY, _trials_path=p)
    b, _ = M.walk_forward_predict(base, feats, lambda: M.Ridge(), h=10, neutralize_how="industry+size",
                                  industry=sw, family=FAMILY, _trials_path=p)
    assert np.isfinite(b).any()
    # 默认（不中性化）的结果与 base 里有没有 sw_l1 无关
    nob = {k: v for k, v in base.items() if k != "sw_l1"}
    c, _ = M.walk_forward_predict(base, feats, lambda: M.Ridge(), h=10, family=FAMILY, _trials_path=p)
    d, _ = M.walk_forward_predict(nob, feats, lambda: M.Ridge(), h=10, family=FAMILY, _trials_path=p)
    np.testing.assert_array_equal(np.nan_to_num(c, nan=9.0), np.nan_to_num(d, nan=9.0))
