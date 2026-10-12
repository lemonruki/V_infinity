# -*- coding: utf-8 -*-
"""C3b 融资与资金流特征：登记信息、单位（手算）、截断一致性，以及端到端按时点重放——
从“决策时刻库里看得到的原始表”一路算到特征，第 t 行必须与全量计算一致；
融资数据不滞后的变体必须被抓到。"""
import os
import sqlite3
import sys
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402
from synth_tables import make_synth_tables, load_into  # noqa: E402

from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import features_flow  # noqa: E402,F401
from vinf.alpha.truncation import check_feature, truncate_base  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FLOW = ["margin_bal_chg_5", "margin_bal_chg_20", "margin_buy_share_20", "margin_crowding",
        "mf_large_net_5", "mf_large_net_20", "mf_elg_net_5", "mf_small_net_20"]
EXPECTED_SIGN = {"margin_bal_chg_5": -1, "margin_bal_chg_20": -1, "margin_buy_share_20": -1,
                 "margin_crowding": -1, "mf_large_net_5": 1, "mf_large_net_20": 1,
                 "mf_elg_net_5": 1, "mf_small_net_20": -1}


@pytest.fixture(scope="module")
def synth():
    base, _ = make_base(T=260, N=40, seed=9)
    return base


# ---------- 登记信息：事先写定 ----------

def test_registered_with_prior_and_rationale():
    for n in FLOW:
        f = R.get(n)
        assert f.category == "flow_chips"
        assert f.sign_prior == EXPECTED_SIGN[n], n          # 事先写定的方向，之后不改
        assert len(f.rationale) >= 10
        assert set(f.sources) <= R.ALLOWED_INPUTS


def test_margin_inputs_are_lagged_grids_only():
    """融资类特征只能读滞后后的网格（margin_*_lag），白名单里没有不滞后的版本。"""
    for n in FLOW:
        for s in R.get(n).sources:
            if s.startswith("margin_"):
                assert s.endswith("_lag"), (n, s)
    assert not any(k.startswith("margin_") and not k.endswith("_lag") for k in R.ALLOWED_INPUTS)


# ---------- 单位：手算 ----------

def _tiny(T=30):
    t = np.arange(T, dtype=float)[:, None]
    one = np.ones((T, 1))
    return {
        "T": T, "N": 1,
        "margin_rzye_lag": 1e7 * np.exp(0.01 * t),          # 元（1000 万元），每天增长 1%
        "margin_rzmre_lag": 5e5 * one,                       # 元（50 万元）
        "circ_mv": 1e5 * one,                                # 万元（10 亿元）
        "amount": 2e7 * one,                                 # 元
        "mf_buy_lg_amount": 300.0 * one, "mf_sell_lg_amount": 200.0 * one,     # 万元
        "mf_buy_elg_amount": 150.0 * one, "mf_sell_elg_amount": 50.0 * one,
        "mf_buy_sm_amount": 400.0 * one, "mf_sell_sm_amount": 500.0 * one,
    }


def test_hand_computed_values():
    b = _tiny()
    v = {n: R.get(n).compute(b)[:, 0] for n in FLOW}
    assert v["margin_bal_chg_5"][10] == pytest.approx(0.05)
    assert v["margin_bal_chg_20"][25] == pytest.approx(0.20)
    assert np.isnan(v["margin_bal_chg_20"][19])               # 不足 20 日
    assert v["margin_buy_share_20"][25] == pytest.approx(50 * 1e4 / 2e7)      # 50 万元 ÷ 2000 万元
    assert v["margin_crowding"][3] == pytest.approx(1000 * np.exp(0.03) / 1e5)   # 1000 万元 ÷ 10 亿元（circ_mv 万元）
    net_lg = ((300 - 200) + (150 - 50)) * 1e4                 # 元/日
    assert v["mf_large_net_5"][10] == pytest.approx(net_lg / 2e7)
    assert v["mf_large_net_20"][25] == pytest.approx(net_lg / 2e7)
    assert v["mf_elg_net_5"][10] == pytest.approx(100 * 1e4 / 2e7)
    assert v["mf_small_net_20"][25] == pytest.approx(-100 * 1e4 / 2e7)


def test_zero_or_missing_denominator_is_nan():
    b = _tiny()
    b["amount"] = np.zeros_like(b["amount"])
    b["circ_mv"] = np.full_like(b["circ_mv"], np.nan)
    assert np.isnan(R.get("mf_large_net_5").compute(b)).all()
    assert np.isnan(R.get("margin_crowding").compute(b)).all()


# ---------- 截断一致性（W1 硬门槛） ----------

@pytest.mark.parametrize("name", FLOW)
def test_truncation(synth, name):
    ok, det = check_feature(R.get(name), synth, n_points=6)
    assert ok, det["failures"]
    assert np.isfinite(R.get(name).compute(synth)).any()      # 合成数据上确实算得出值


# ---------- 端到端按时点重放 ----------

def _ext(con, dates, codes, margin_lag=None):
    with mock.patch("vinf.research.protocol.check_holdout_access", lambda family: True):
        g = PG.PITGrids(con, dates, codes, family="synthetic_test")
    out = {}
    out.update(g.daily_basic())
    out.update(g.moneyflow())
    if margin_lag is None:
        out.update(g.margin(("rzye", "rzmre")))
    else:                                   # 故意出错：直接用不滞后的数据
        raw = g._daily_grids("margin_detail", ("rzye", "rzmre"), margin_lag, False)
        out.update({f"margin_{c}_lag": v for c, v in raw.items()})
    return out


def _e2e_mismatches(synth, names, points, margin_lag=None):
    base = synth
    tables = make_synth_tables(base, seed=9)
    full_con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        full = dict(base, **_ext(full_con, base["dates"], base["codes"], margin_lag))
    finally:
        full_con.close()
    F = {n: R.get(n).compute(full) for n in names}
    bad = []
    for t in points:
        cut = f"{base['dates'][t]} {PG.DECISION_CUTOFF_HHMM}"
        snap = load_into(sqlite3.connect(":memory:"),
                         {k: v[v["_pub"] <= cut] for k, v in tables.items()})
        part = truncate_base({k: v for k, v in base.items()}, t)
        try:
            part.update(_ext(snap, part["dates"], part["codes"], margin_lag))
        finally:
            snap.close()
        for n in names:
            a, p = F[n][t], R.get(n).compute(part)[t]
            if not (np.array_equal(np.isnan(a), np.isnan(p))
                    and np.allclose(np.nan_to_num(a), np.nan_to_num(p), rtol=1e-12, atol=0)):
                bad.append((t, n))
    return bad


E2E_POINTS = [30, 64, 101, 150, 199, 240]


def test_end_to_end_asof_replay_consistent(synth):
    assert _e2e_mismatches(synth, FLOW, E2E_POINTS) == []


def test_end_to_end_margin_without_lag_caught(synth):
    """融资数据当天就用（不滞后）：特征层面的按时点重放对不上。"""
    bad = _e2e_mismatches(synth, ["margin_bal_chg_5", "margin_buy_share_20", "margin_crowding"],
                          E2E_POINTS, margin_lag={"SH": 0, "SZ": 0})
    assert bad
    assert {n for _, n in bad} >= {"margin_bal_chg_5", "margin_crowding"}


def test_end_to_end_sz_margin_one_day_lag_caught(synth):
    """深市只滞后 1 日（深市有 t+2 才发布的数据）：特征层面也被抓到。"""
    bad = _e2e_mismatches(synth, ["margin_bal_chg_5", "margin_crowding"], E2E_POINTS,
                          margin_lag={"SH": 1, "SZ": 1})
    assert bad
