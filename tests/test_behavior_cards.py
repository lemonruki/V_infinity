# -*- coding: utf-8 -*-
"""R1c 候选卡 E1–E3：新网格（最高/最低价、股东户数变化、龙虎榜席位净买入）的 PIT 与按时点重放；
当天使用龙虎榜的泄漏会被抓到；席位去重和分类；E1、E2 的条件逐条必要（手工植入样本）；
特征截断一致；事件的决策日；卡片方向照 ALPHA_CANDIDATES。"""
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
from vinf.alpha import events_behavior as EB  # noqa: E402
from vinf.alpha import features_behavior as FB  # noqa: E402
from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import truncation  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "synthetic_test"
TABLES = ("daily", "stk_holdernumber", "top_inst")


@pytest.fixture(scope="module")
def world():
    base, truth = make_synth_base(T=300, N=120, seed=8)
    t = make_synth_tables(base, seed=8, truth=truth)
    return base, {k: t[k] for k in TABLES}, t


def _con(tables):
    return load_into(sqlite3.connect(":memory:"), tables)


def _grids(con, base, dates=None):
    try:
        g = PG.PITGrids(con, dates or base["dates"], base["codes"], family=FAMILY)
        return {**g.daily_hl(), **g.holder_number(), **g.lhb()}
    finally:
        con.close()


@pytest.fixture(scope="module")
def full(world):
    base, tables, _ = world
    return _grids(_con(tables), base)


def _check_rows(full, base):
    rows = {0, base["T"] - 1}
    for k in ("lhb_inst_net", "lhb_hot_net"):
        for t in np.flatnonzero(np.isfinite(full[k]).any(axis=1))[::25]:
            rows.update({t - 1, t, t + 1})
    chg = np.nan_to_num(np.diff(full["holder_num_chg"], axis=0), nan=1.0) != 0
    for t in np.flatnonzero(chg.any(axis=1))[::15]:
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


def test_as_of_replay(world, full):
    base, tables, _ = world
    assert np.isfinite(full["lhb_inst_net"]).sum() > 50 and np.isfinite(full["holder_num_chg"]).mean() > 0.3
    assert _mismatch(base, tables, _check_rows(full, base), full) == {}


def test_same_day_lhb_use_is_caught(world, full, monkeypatch):
    base, tables, _ = world
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates), np.asarray(day, dtype=object),
                                                           side="left"))
    bad = _mismatch(base, tables, _check_rows(full, base))
    assert bad.get("lhb_hot_net", 0) + bad.get("lhb_inst_net", 0) > 0 and bad.get("holder_num_chg", 0) > 0


def test_lhb_dedup_and_seat_classification(world, full):
    base, tables, _ = world
    ti = tables["top_inst"].drop_duplicates(["ts_code", "trade_date", "exalter", "buy", "sell"])
    d = base["dates"]
    ci = {str(c): j for j, c in enumerate(base["codes"])}
    for (code, td), grp in list(ti.groupby(["ts_code", "trade_date"]))[:40]:
        k = d.index(td) + 1
        if k >= base["T"]:
            continue
        j = ci[code[:6]]
        inst = grp[grp["exalter"] == PG.INST_SEAT]["net_buy"].sum()
        hot = grp[grp["exalter"] != PG.INST_SEAT]["net_buy"].sum()
        if (grp["exalter"] == PG.INST_SEAT).any():
            assert full["lhb_inst_net"][k, j] == pytest.approx(inst)
        if (grp["exalter"] != PG.INST_SEAT).any():
            assert full["lhb_hot_net"][k, j] == pytest.approx(hot)
        assert np.isnan(full["lhb_hot_net"][k - 1, j]) or (code, d[k - 2]) in set(zip(ti["ts_code"], ti["trade_date"]))
    assert tables["top_inst"].duplicated().sum() > 0                  # 合成数据里确实有重复列出的席位


def test_holder_number_change_uses_known_previous_period():
    # 报告期都早于公告日（补充七第 3 条起，公告日早于报告期末的行按源数据错误剔除；原来用 20200331 报告期、1 月公告，
    # 现在整体提前一个季度，判定不变）
    hn = pd.DataFrame([("000001.SZ", "20200110", "20190930", 1000),
                       ("000001.SZ", "20200115", "20191231", 800),     # 上一期 1000 已知 → −20%
                       ("000002.SZ", "20200115", "20191231", 500),
                       ("000002.SZ", "20200120", "20190930", 1000)],   # 旧报告期晚到：不覆盖、也不回头改
                      columns=PG.HOLDERNUM_COLS)
    dates = ["20200109", "20200113", "20200114", "20200116", "20200117", "20200121"]
    con = _con({"stk_holdernumber": hn})
    try:
        g = PG.PITGrids(con, dates, ["000001", "000002"], family=FAMILY).holder_number()["holder_num_chg"]
    finally:
        con.close()
    assert np.isnan(g[1, 0]) and g[3, 0] == pytest.approx(-0.2)         # 0115 公告 → 0116 起
    assert np.isnan(g[3, 1]) and np.isnan(g[5, 1])                      # 上一期在本期公告时未知 → NaN


# ---------- E1、E2：条件逐条必要 ----------

def _e1_base(T=30, N=200, seed=0):
    rng = np.random.default_rng(seed)
    c = np.cumprod(1 + rng.normal(0, 0.01, (T, N)), axis=0) * 10
    b = {"T": T, "N": N, "chfq": c, "traded": np.ones((T, N), bool), "volume_ratio": np.ones((T, N)),
         "raw_open": c.copy(), "raw_close": c.copy(), "raw_high": c * 1.01, "raw_low": c * 0.99}
    t, j = 25, 7
    b["chfq"][t - 9: t + 1, j] = c[t - 10, j] * np.linspace(1.05, 1.6, 10)   # 10 日涨 60%：截面第一
    b["volume_ratio"][t, j] = 4.0
    cl = b["chfq"][t, j]
    b["raw_close"][t, j], b["raw_open"][t, j] = cl, cl * 0.99
    b["raw_high"][t, j], b["raw_low"][t, j] = cl * 1.10, cl * 0.98             # 上影线占振幅 ~ 0.83
    return b, t, j


def test_e1_planted_and_each_condition_necessary():
    b, t, j = _e1_base()
    assert FB.e1_flag(b)[t, j] == 1 and np.nansum(FB.e1_flag(b)) == 1
    for breaker in ("ret", "vr", "shape"):
        x, _, _ = _e1_base()
        if breaker == "ret":
            x["chfq"][t - 9: t + 1, j] = x["chfq"][t - 10, j]
        elif breaker == "vr":
            x["volume_ratio"][t, j] = 2.9
        else:
            x["raw_high"][t, j] = x["raw_close"][t, j] * 1.005
        assert FB.e1_flag(x)[t, j] == 0, breaker
    # 高开低走也满足形态条件
    x, _, _ = _e1_base()
    x["raw_high"][t, j] = x["raw_close"][t, j] * 1.06
    x["raw_open"][t, j] = x["raw_close"][t - 1, j] * 1.05
    x["raw_close"][t, j] = x["raw_open"][t, j] * 0.97
    assert FB.e1_flag(x)[t, j] == 1


def _e2_base(T=90, N=150, seed=1):
    rng = np.random.default_rng(seed)
    c = np.cumprod(1 + rng.normal(0, 0.02, (T, N)), axis=0) * 10
    amt = np.full((T, N), 1e8) * np.exp(rng.normal(0, 0.1, (T, N)))
    b = {"T": T, "N": N, "chfq": c, "traded": np.ones((T, N), bool), "amount": amt,
         "mf_buy_lg_amount": rng.uniform(0, 100, (T, N)), "mf_sell_lg_amount": rng.uniform(0, 100, (T, N)),
         "mf_buy_elg_amount": np.zeros((T, N)), "mf_sell_elg_amount": np.zeros((T, N)),
         "holder_num_chg": np.full((T, N), 0.02)}
    t, j = 85, 3
    b["chfq"][:, j] = 10 * np.cumprod(1 + rng.normal(0, 0.002, T))            # 低波动、横盘
    b["amount"][: t - 19, j] = 1e8
    b["amount"][t - 19: t + 1, j] = 1.5e8                                       # 20 日 / 60 日 ≈ 1.4
    b["mf_buy_lg_amount"][t - 4: t + 1, j] = 200.0
    b["mf_sell_lg_amount"][t - 4: t + 1, j] = 50.0
    b["holder_num_chg"][:, j] = -0.05
    return b, t, j


def test_e2_planted_and_each_condition_necessary():
    b, t, j = _e2_base()
    assert FB.e2_flag(b)[t, j] == 1
    for breaker in ("vol", "flat", "amount", "inflow", "holders"):
        x, _, _ = _e2_base()
        if breaker == "vol":
            x["chfq"][:, j] = 10 * np.cumprod(1 + np.random.default_rng(9).normal(0, 0.05, x["T"]))
        elif breaker == "flat":
            x["chfq"][t - 19: t + 1, j] *= 1.10
        elif breaker == "amount":
            x["amount"][t - 19: t + 1, j] = 6e8                               # 20 日 / 60 日 ≈ 2.25 > 2
        elif breaker == "inflow":
            x["mf_sell_lg_amount"][t - 2, j] = 500.0
        else:
            x["holder_num_chg"][:, j] = 0.01
        assert FB.e2_flag(x)[t, j] == 0, breaker


def test_features_truncation_consistent(world, full):
    base, _, alltables = world
    con = _con(alltables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        b = {**base, **g.daily_basic(), **g.moneyflow(), **full}
    finally:
        con.close()
    names = [f for c in ("E1", "E2", "E3") for f in C.CARDS[c].features]
    assert len(names) == 5
    for n in names:
        ok, det = truncation.check_feature(R.get(n), b, n_points=5)
        assert ok, (n, det["failures"])
    e1, e2 = _e1_base(), _e2_base()
    for (bb, t, j), n in ((e1, "e1_spike_fade"), (e2, "e2_quiet_accum")):
        ok, det = truncation.check_feature(R.get(n), bb, n_points=6)
        assert ok and R.get(n).compute(bb)[t, j] == 1, n


def test_events_decision_day(world, full):
    b, t, j = _e1_base()
    b["dates"] = [f"2020{m:02d}{d:02d}" for m in (1, 2) for d in range(1, 29)][: b["T"]]
    b["codes"] = np.array([f"{k:06d}" for k in range(b["N"])])
    ev = EB.e1_events(b)
    jj, td = ES.align_events(b["dates"], b["codes"], ev)
    assert list(jj) == [j] and list(td) == [t]                          # close_t：决策日就是 t
    b2, t2, j2 = _e2_base()
    b2["holder_num_chg"][:, j2] = -0.05
    b2["dates"] = [str(20200101 + k) for k in range(b2["T"])]
    b2["codes"] = np.array([f"{k:06d}" for k in range(b2["N"])])
    for k in range(t2 - 10, t2):                                         # 让前几天也触发：冷却期内只算第一次
        b2["mf_buy_lg_amount"][k - 4: k + 1, j2] = 200.0
        b2["mf_sell_lg_amount"][k - 4: k + 1, j2] = 50.0
    ev2 = EB.e2_events(b2)
    assert len(ev2[ev2["code"] == f"{j2:06d}"]) == 1
    base, _, _ = world
    bb = {**base, **full}
    ev3 = EB.e3_events(bb, "inst_buy")
    _, td3 = ES.align_events(base["dates"], base["codes"], ev3)
    assert len(ev3) and all(full["lhb_inst_net"][t_, int(np.flatnonzero(base["codes"] == c)[0])] > 0
                            for t_, c in zip(td3, ev3["code"]))


def test_cards_follow_alpha_candidates():
    assert C.check_consistency(R.REGISTRY) == []
    assert {k: C.CARDS[k].sign_prior for k in ("E1", "E2", "E3")} == {"E1": -1, "E2": 1, "E3": 1}
    assert R.get("e3_hot_net_5").sign_prior == -1 and R.get("e3_inst_net_5").sign_prior == 1
    ev = {e.name: e.sign_prior for c in C.CARDS.values() for e in c.events}
    assert ev["E1_spike_fade"] == -1 and ev["E2_quiet_accum"] == 1
    assert ev["E3_inst_buy"] == 1 and ev["E3_hot_buy"] == -1
    assert {k: C.CARDS[k].n_trials for k in ("E1", "E2", "E3")} == {"E1": 2, "E2": 3, "E3": 4}


def test_e3_events_run_through_event_study(world, full, tmp_path):
    base, _, _ = world
    bb = {**base, **full}
    e = next(x for x in C.CARDS["E3"].events if x.name == "E3_hot_buy")
    ev = C.build_events("E3", e.name, bb)
    p = tmp_path / "t.jsonl"
    res = ES.event_study(bb, ev, family=FAMILY, name=e.name, horizons=e.horizons, primary_h=e.primary_h,
                         min_controls=1, industry=None, _trials_path=str(p))
    assert res["n_used"] > 0
    assert json.loads(p.read_text(encoding="utf-8").splitlines()[-1])["factor"] == "E3_hot_buy"
