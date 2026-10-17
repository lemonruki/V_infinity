# -*- coding: utf-8 -*-
"""R1c2 候选卡 E10–E14：调研、回购、大宗交易、筹码四张表的 PIT 网格与按时点重放；
调研滞后不足、筹码当天用、大宗交易当天用、回购当天用这四种泄漏会被抓到；折价与回购口径；
E10、E11、E13 的事件条件；特征截断一致；卡片方向照 ALPHA_CANDIDATES（E14 为 0）。"""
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

from vinf.alpha import cards as C  # noqa: E402
from vinf.alpha import event_study as ES  # noqa: E402
from vinf.alpha import events_market as EM  # noqa: E402
from vinf.alpha import features_market as FM  # noqa: E402
from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import truncation  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "synthetic_test"
TABLES = ("stk_surv", "repurchase", "block_trade", "cyq_perf", "daily")


@pytest.fixture(scope="module")
def world():
    base, truth = make_synth_base(T=200, N=80, seed=9)
    t = make_synth_tables(base, seed=9, truth=truth)
    return base, {k: t[k] for k in TABLES}, t


def _con(tables):
    return load_into(sqlite3.connect(":memory:"), tables)


def _grids(con, base, dates=None):
    try:
        g = PG.PITGrids(con, dates or base["dates"], base["codes"], family=FAMILY)
        return {**g.survey(), **g.repurchase(), **g.block_trade(), **g.cyq()}
    finally:
        con.close()


@pytest.fixture(scope="module")
def full(world):
    base, tables, _ = world
    return _grids(_con(tables), base)


def _rows(full, base):
    rows = {0, 1, base["T"] - 1}
    for k, step in (("surv_inst_n", 25), ("ev_repurchase_amt", 1), ("ev_block_deep_n", 12)):
        for t in np.flatnonzero(np.isfinite(full[k]).any(axis=1))[::step]:
            rows.update({t - 1, t, t + 1})
    rows.update(range(5, base["T"], 61))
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


def test_as_of_replay(world, full):
    base, tables, _ = world
    assert np.isfinite(full["surv_inst_n"]).sum() > 50 and np.isfinite(full["ev_repurchase_amt"]).sum() >= 5
    assert np.isfinite(full["ev_block_deep_n"]).sum() > 20 and np.isfinite(full["cyq_winner_rate_lag"]).mean() > 0.8
    assert _mismatch(base, tables, _rows(full, base), full) == {}


@pytest.mark.parametrize("leak,key", [("SURV_LAG", "surv_inst_n"), ("CYQ_LAG", "cyq_winner_rate_lag"),
                                      ("BLOCK_LAG", "ev_block_deep_n"), ("same_day", "ev_repurchase_amt")])
def test_leaks_are_caught(world, full, monkeypatch, leak, key):
    base, tables, _ = world
    if leak == "same_day":
        monkeypatch.setattr(PG, "next_trade_idx",
                            lambda dates, day: np.searchsorted(np.asarray(dates), np.asarray(day, dtype=object),
                                                               side="left"))
    else:
        monkeypatch.setattr(PG, leak, {"SURV_LAG": 1, "CYQ_LAG": 0, "BLOCK_LAG": 0}[leak])
    assert _mismatch(base, tables, _rows(full, base)).get(key, 0) > 0


def test_block_discount_and_repurchase_rules():
    dates = ["20200102", "20200103", "20200106"]
    daily = pd.DataFrame([("000001.SZ", d, 10.0) for d in dates] + [("000002.SZ", d, 20.0) for d in dates],
                         columns=["ts_code", "trade_date", "close"])
    bt = pd.DataFrame([("000001.SZ", "20200102", 9.40, 1e6),     # −6%：深度折价
                       ("000001.SZ", "20200102", 9.60, 2e6),     # −4%：不算
                       ("000002.SZ", "20200103", 18.0, 3e6)],    # −10%
                      columns=PG.BLOCK_COLS)
    rp = pd.DataFrame([("000001.SZ", "20200102", "董事会预案", np.nan, 1e6, 10.0),   # 没有 amount → 1e7
                       ("000001.SZ", "20200103", "实施", 5e6, np.nan, np.nan),       # 不是预案：不算
                       ("000002.SZ", "20200103", "股东大会通过", 9e9, np.nan, np.nan)],
                      columns=PG.REPURCHASE_COLS)
    con = _con({"daily": daily, "block_trade": bt, "repurchase": rp})
    try:
        g = PG.PITGrids(con, dates, ["000001", "000002"], family=FAMILY)
        b, r = g.block_trade(), g.repurchase()
    finally:
        con.close()
    assert b["ev_block_deep_n"][1, 0] == 1 and b["ev_block_deep_amt"][1, 0] == 1e6
    assert b["ev_block_deep_n"][2, 1] == 1 and np.isnan(b["ev_block_deep_n"][1, 1])
    assert r["ev_repurchase_amt"][1, 0] == pytest.approx(1e7) and np.isfinite(r["ev_repurchase_amt"]).sum() == 1


# ---------- E10、E11、E13 的事件条件 ----------

def _mini(T=40, N=6):
    b = {"T": T, "N": N, "dates": [str(20200101 + k) for k in range(T)],
         "codes": np.array([f"{k:06d}" for k in range(N)]),
         "close_lu": np.zeros((T, N), bool), "touch_lu": np.zeros((T, N)), "traded": np.ones((T, N), bool),
         "surv_inst_n": np.full((T, N), np.nan), "ev_block_deep_n": np.full((T, N), np.nan)}
    return b


def test_e10_high_break_needs_three_prior_limit_ups():
    b = _mini()
    b["close_lu"][10:13, 0] = True                   # 3 连板
    b["touch_lu"][13, 0] = 1                         # 第 4 天炸板
    b["close_lu"][20:22, 1] = True                   # 只有 2 连板
    b["touch_lu"][22, 1] = 1
    f = FM.e10_high_break_flag(b)
    assert f[13, 0] == 1 and np.nansum(f) == 1
    ev = EM.e10_events(b)
    _, td = ES.align_events(b["dates"], b["codes"], ev)
    assert list(ev["code"]) == ["000000"] and list(td) == [13]


def test_e11_spike_threshold_and_refractory():
    b = _mini(T=200)
    b["surv_inst_n"][10:130:10, 0] = 1               # 平时：每 10 天 1 家
    b["surv_inst_n"][150, 0] = 12                    # 骤增：12 家 ≥ 10 且 ≥ 3 × 平均 2
    b["surv_inst_n"][160, 0] = 5                     # 冷却期内再次满足，不算新事件
    b["surv_inst_n"][150, 1] = 8                     # 不到 10 家
    ev = EM.e11_events(b)
    assert list(ev["code"]) == ["000000"] and ev["decision_date"].iloc[0] == b["dates"][150]


def test_e13_needs_two_deep_discount_trades_within_five_days():
    b = _mini()
    b["ev_block_deep_n"][10, 0] = 1
    b["ev_block_deep_n"][13, 0] = 1                  # 5 日内第 2 笔 → 事件
    b["ev_block_deep_n"][10, 1] = 1
    b["ev_block_deep_n"][20, 1] = 1                  # 相隔 10 天：不算
    ev = EM.e13_events(b)
    assert list(ev["code"]) == ["000000"] and ev["decision_date"].iloc[0] == b["dates"][13]


def test_features_truncation_consistent(world, full):
    base, _, alltables = world
    con = _con(alltables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        b = {**base, **g.daily_basic(), **g.limit_touch(), **g.limit_list(), **full}
    finally:
        con.close()
    b["close_lu"] = base["close_lu"].copy()
    b["close_lu"][100:103, 5] = True                 # 植入一次高位炸板
    b["touch_lu"] = b["touch_lu"].copy()
    b["touch_lu"][103, 5] = 1
    names = [f for c in ("E10", "E11", "E12", "E13", "E14") for f in C.CARDS[c].features]
    assert len(names) == 8
    for n in names:
        ok, det = truncation.check_feature(R.get(n), b, n_points=5)
        assert ok, (n, det["failures"])
        assert np.isfinite(R.get(n).compute(b)).any(), n
    assert R.get("e10_high_break").compute(b)[103, 5] == 1


def test_e10_uses_only_limit_up_rows(world):
    """E10 只用 limit_list_d 的涨停（U）行：炸板（Z）、跌停（D）行删掉与否，e10_seal_ratio、e10_high_break、
    E10 事件都完全不变；封单比例只在收盘涨停的格子上有值（2026-10-12 裁定：U / Z / D 不混用）。"""
    base, _, alltables = world
    ll = alltables["limit_list_d"]
    assert {"Z", "D"} <= set(ll["limit"])
    out = []
    for t in (alltables, dict(alltables, limit_list_d=ll[ll["limit"] == "U"])):
        con = _con(t)
        try:
            g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
            out.append({**base, **g.daily_basic(), **g.limit_touch(), **g.limit_list()})
        finally:
            con.close()
    for n in ("e10_seal_ratio", "e10_high_break"):
        a, b = (R.get(n).compute(x) for x in out)
        np.testing.assert_array_equal(a, b, err_msg=n)
    seal = R.get("e10_seal_ratio").compute(out[0])
    assert np.isfinite(seal).any() and base["close_lu"][np.isfinite(seal)].all()
    assert EM.e10_events(out[0]).equals(EM.e10_events(out[1]))


def test_cards_follow_alpha_candidates():
    assert C.check_consistency(R.REGISTRY) == []
    exp = {"E10": 1, "E11": 1, "E12": 1, "E13": -1, "E14": 0}
    assert {k: C.CARDS[k].sign_prior for k in exp} == exp
    assert R.get("e10_high_break").sign_prior == -1 and R.get("e10_seal_ratio").sign_prior == 1
    assert all(R.get(f).sign_prior == 0 for f in C.CARDS["E14"].features) and not C.CARDS["E14"].events
    ev = {e.name: e.sign_prior for c in C.CARDS.values() for e in c.events}
    assert ev["E10_high_break"] == -1 and ev["E11_surv_spike"] == 1 and ev["E12_plan"] == 1
    assert ev["E13_deep_multi"] == -1
    assert {k: C.CARDS[k].n_trials for k in exp} == {"E10": 3, "E11": 2, "E12": 2, "E13": 2, "E14": 3}
    md = C.export_markdown()
    ids = [ln.split("|")[1].strip() for ln in md.splitlines()[2:]]
    assert ids == sorted(ids, key=lambda x: int(x[1:]))


def test_e12_events_run_through_event_study(world, tmp_path):
    base, _, alltables = world
    con = _con(alltables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        ev = C.build_events("E12", "E12_plan", g)
    finally:
        con.close()
    p = tmp_path / "t.jsonl"
    res = ES.event_study(base, ev, family=FAMILY, name="E12_plan", min_controls=1, industry=None,
                         _trials_path=str(p))
    assert res["n_input"] == len(ev) > 0
    assert json.loads(p.read_text(encoding="utf-8").splitlines()[-1])["factor"] == "E12_plan"
