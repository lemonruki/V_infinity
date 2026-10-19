# -*- coding: utf-8 -*-
"""评估标准 V2：全相位前 K 名超额、最差相位、K = 20、最低 10% 分组超额、稳健收益 / 平台宽度 / 尖峰型、判定（合成数据）。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import benchmark as B  # noqa: E402
from vinf.alpha import eval_v2 as V  # noqa: E402
from vinf.alpha import evaluate as E  # noqa: E402


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=700, N=220, seed=81, ext=False)
    U = E.default_universe(base)
    d = E.norm_dates(base["dates"])
    s0, s1 = 300, len(d)
    bench = B.benchmark_daily_open(base, U)
    return base, np.asarray(s, float), U, s0, s1, bench


def test_phase_zero_matches_benchmark_portfolio(world):
    base, s, U, s0, s1, bench = world
    out = V.phase_excess(base, s, 5, 10, s0, s1, bench)
    assert [x["phase"] for x in out["phases"]] == [0, 1, 2, 3, 4]
    daily, _, _ = B.portfolio_daily(base, s, 5, 10, s0, s1)
    ref = B.excess(daily, bench, s0, s1)
    assert abs(out["phases"][0]["ann_excess"] - ref["ann_excess"]) < 1e-12
    assert out["worst"] == min(x["ann_excess"] for x in out["phases"])
    assert out["phases"][out["worst_phase"]]["ann_excess"] == out["worst"]
    assert abs(out["mean"] - np.mean([x["ann_excess"] for x in out["phases"]])) < 1e-12
    assert np.isfinite(out["mean_nw_t"]) and out["mean"] > 0                 # 合成信号有用


def test_topk_includes_k20(world):
    base, s, U, s0, s1, bench = world
    rep = V.topk_report(base, s, 5, s0, s1, bench)
    assert set(rep) == {5, 10, 20} and all(len(r["phases"]) == 5 for r in rep.values())
    assert all(np.isfinite(r["worst"]) for r in rep.values())


def test_bottom_decile_and_mine_phases(world):
    base, s, U, s0, s1, bench = world
    good = V.bottom_decile(base, s, 10, U, s0, s1)                         # 合成信号：低分 = 之后跑输
    assert good["periods"] > 20 and good["mean_excess"] < 0 and good["nw_t"] < -2 and good["nw_lags"] == 1
    noise = V.bottom_decile(base, np.random.default_rng(0).normal(size=s.shape), 10, U, s0, s1)
    assert abs(noise["mean_excess"]) < abs(good["mean_excess"])
    mp = V.mine_phases(base, s, 5, U, s0, s1, 0.06)
    assert len(mp["phases"]) == 5 and mp["worst"] == max(x["mean_excess"] for x in mp["phases"]) and mp["worst"] < 0


def test_robust_selector_rules():
    plateau = {(i, j): 0.10 for i in range(3) for j in range(3)}
    plateau[(1, 1)] = 0.14                                                   # 比相邻格平均高 40%：不是尖峰
    r = V.robust(plateau)
    assert r["best"] == (1, 1) and r["robust"] == 0.10 and r["cells"] == 5 and r["plateau"] == 5
    assert abs(r["neighbor_mean"] - 0.10) < 1e-12 and not r["spike"]
    tall = dict(plateau)
    tall[(1, 1)] = 0.16                                                      # 高出 60%：尖峰
    assert V.robust(tall)["spike"]
    neg_nb = {(0, 0): 0.3, (0, 1): -0.1, (1, 0): 0.2, (1, 1): 0.1}           # 边上：3 格
    r3 = V.robust(neg_nb)
    assert r3["best"] == (0, 0) and r3["cells"] == 3 and r3["robust"] == -0.1 and r3["plateau"] == 2
    assert V.robust({(0, 0): 0.3, (0, 1): np.nan})["robust"] == -np.inf
    assert V.robust({})["best"] is None
    # 判定：W2、W3 两个窗口都要满足
    assert V.survives_selector(r, r) == "存活"
    assert V.survives_selector(r, V.robust(tall)) == "淘汰"                 # W3 是尖峰
    assert V.survives_selector(r, r3) == "淘汰"                             # W3 稳健超额 < 0
    two = {(0, 0): 0.2, (0, 1): 0.15, (0, 2): -0.01, (1, 1): -0.01, (1, 0): -0.01}
    assert V.robust(two)["plateau"] < 3
    assert V.survives_selector(r, V.robust({})) == "无法评估"


def test_robust_mine_rules():
    g = {(i, j): -0.02 for i in range(3) for j in range(3)}
    g[(1, 1)] = -0.025                                                       # 绝对值比相邻格高 25%：不是尖峰
    r = V.robust(g, sign=-1)
    assert r["best"] == (1, 1) and r["best_value"] == -0.025 and r["robust"] == -0.02 and r["plateau"] == 5
    assert not r["spike"]
    assert V.survives_mine(r, r) == "存活"
    bad = dict(g)
    bad[(0, 1)] = 0.01                                                       # 一个相邻格被剔除组反而跑赢
    rb = V.robust(bad, sign=-1)
    assert rb["robust"] == 0.01 and V.survives_mine(r, rb) == "淘汰"
    sp = {(i, j): -0.001 for i in range(3) for j in range(3)}
    sp[(1, 1)] = -0.05                                                       # 尖峰型（|−0.05| 远超相邻格 |−0.001|）→ 淘汰
    rs = V.robust(sp, sign=-1)
    assert rs["spike"] and V.survives_mine(rs, rs) == "淘汰" and V.survives_mine(r, rs) == "淘汰"
    near = {(i, j): -0.02 for i in range(3) for j in range(3)}
    near[(1, 1)] = -0.029                                                    # 高出 45%：不是尖峰
    rn = V.robust(near, sign=-1)
    assert not rn["spike"] and V.survives_mine(rn, rn) == "存活"
    over = dict(near)
    over[(1, 1)] = -0.031                                                    # 高出 55%：尖峰
    assert V.robust(over, sign=-1)["spike"]
