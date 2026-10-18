# -*- coding: utf-8 -*-
"""持股层 E35–E37 与 E38 描述（holding_layer.py，R-20261018-03 第 9 条，规格见 docs/ALPHA_CANDIDATES.md）。合成数据。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import benchmark as B  # noqa: E402
from vinf.alpha import evaluate as E  # noqa: E402
from vinf.alpha import holding_layer as HL  # noqa: E402


@pytest.fixture(scope="module")
def world():
    b, s = make_base(T=500, N=150, seed=33, ext=False)
    b = dict(b)
    b["sw_l1"] = np.array([f"80{i % 6}" for i in range(b["N"])], dtype=object)
    return b, np.asarray(s, float)


def test_allocate_largest_remainder():
    assert HL.allocate({"a": 50, "b": 30, "c": 20}, 10) == {"a": 5, "b": 3, "c": 2}
    out = HL.allocate({"a": 7, "b": 7, "c": 6}, 10)                          # 3.5, 3.5, 3.0
    assert sum(out.values()) == 10 and out["c"] == 3 and sorted([out["a"], out["b"]]) == [3, 4]
    assert HL.allocate({"a": 1, "b": 2}, 10) == {"a": 1, "b": 2}            # 总数不足 10：全选
    for counts in ({"a": 3, "b": 97}, {i: 1 for i in range(30)}, {"a": 11, "b": 13, "c": 17, "d": 59}):
        out = HL.allocate(counts, 10)
        assert sum(out.values()) == 10 and all(out[k] <= counts[k] for k in counts)


def test_strata_buckets_and_industry(world):
    b, s = world
    U = E.default_universe(b)
    t = 300
    avail = np.flatnonzero(U[t])
    st = HL.strata(b, t, avail, mv_buckets=5)
    assert sum(len(v) for v in st.values()) == len(avail)
    assert {k[0] for k in st} <= set(range(5)) and {k[1] for k in st} <= {f"80{i}" for i in range(6)}
    mv = np.asarray(b["total_mv"], float)[t]
    lo = max(mv[v].max() for k, v in st.items() if k[0] == 0)
    hi = min(mv[v].min() for k, v in st.items() if k[0] == 4)
    assert lo <= hi                                                         # 最低一档的市值都不高于最高一档


def test_e35_top_per_stratum_and_random_control(world):
    b, s = world
    U = E.default_universe(b)
    t = 300
    picks = HL.e35_picks(b, s, U, t, t + 1, K=10)[t]
    assert len(picks) == 10 and len(set(picks)) == 10 and U[t, picks].all()
    st = HL.strata(b, t, np.flatnonzero(U[t] & np.isfinite(s[t])), 5)
    alloc = HL.allocate({k: len(v) for k, v in st.items()}, 10)
    for k, n in alloc.items():
        want = set(st[k][np.argsort(-s[t, st[k]])[:n]])
        assert want <= set(picks)                                           # 每层取合成分最高的
    r1 = HL.e35_picks(b, s, U, t, t + 1, K=10, rng=np.random.default_rng(5))[t]
    r2 = HL.e35_picks(b, s, U, t, t + 1, K=10, rng=np.random.default_rng(5))[t]
    assert r1 == r2 and len(r1) == 10                                       # 固定种子可复现
    for k, n in alloc.items():
        assert len(set(r1) & set(st[k])) == n                               # 同样的分层与名额


def test_e36_constraints(world):
    b, s = world
    U = E.default_universe(b)
    t = 300
    picks = HL.e36_picks(b, s, U, t, t + 1, preselect=30, pick=10, max_corr=0.7, corr_window=60,
                         max_per_industry=3)[t]
    idx = np.flatnonzero(U[t] & np.isfinite(s[t]))
    top30 = set(idx[np.argsort(-s[t, idx])[:30]])
    assert set(picks) <= top30 and len(picks) <= 10
    ind = b["sw_l1"][picks]
    assert max(np.unique(ind, return_counts=True)[1]) <= 3
    R = HL._ret_window(b, t, np.asarray(picks), 60)
    for i in range(len(picks)):
        for j in range(i + 1, len(picks)):
            c = HL._corr(R[:, i], R[:, j], 20)
            assert not (np.isfinite(c) and c >= 0.7)
    assert picks == sorted(picks, key=lambda j: -s[t, j])                   # 按合成分顺序贪心
    one = HL.e36_picks(b, s, U, t, t + 1, preselect=30, pick=10, max_corr=0.7, max_per_industry=1)[t]
    assert len(one) <= 6                                                    # 6 个行业、每个最多 1 只：不放宽约束


def test_picks_use_only_past_data(world):
    """截断一致性：t 日的选股只用 t 日（含）以前的分数、价格、市值。"""
    b, s = world
    U = E.default_universe(b)
    t = 300
    b2 = dict(b)
    for k in ("chfq", "total_mv"):
        x = np.array(b[k], float, copy=True)
        x[t + 1:] *= np.random.default_rng(0).uniform(0.5, 2.0, size=x[t + 1:].shape)
        b2[k] = x
    s2 = s.copy()
    s2[t + 1:] = np.random.default_rng(1).normal(size=s2[t + 1:].shape)
    assert HL.e35_picks(b, s, U, t, t + 1)[t] == HL.e35_picks(b2, s2, U, t, t + 1)[t]
    assert HL.e36_picks(b, s, U, t, t + 1)[t] == HL.e36_picks(b2, s2, U, t, t + 1)[t]
    d1, d2 = HL.defense_score(b, U), HL.defense_score(b2, U)
    np.testing.assert_array_equal(d1[: t + 1], d2[: t + 1])


def test_pick_grid_orders_picks_first(world):
    b, s = world
    U = E.default_universe(b)
    t = 300
    picks = [int(j) for j in np.flatnonzero(U[t])[:5]]
    g = HL.pick_grid(s, U, {t: picks})
    order = np.argsort(-np.where(np.isfinite(g[t]), g[t], -np.inf))
    assert list(order[:5]) == picks                                         # 选中的排最前，按选中顺序
    assert np.isnan(g[t][~U[t]]).all() and np.isnan(g[t - 1]).all()


def test_no_fees_restores_and_gross_not_below_net(world):
    from vinf.bt import engine2 as E2
    b, s = world
    before = (E2.FEE, E2.COMM_MIN, E2.fees_at)
    with HL.no_fees():
        assert E2.FEE == 0 and E2.COMM_MIN == 0 and E2.fees_at("20200102", "sell") == (0.0, 0.0)
    assert (E2.FEE, E2.COMM_MIN, E2.fees_at) == before
    U = E.default_universe(b)
    bench = B.benchmark_daily_open(b, U)
    s0, s1 = 200, 400
    net = HL.phase_stats(b, s, 10, 10, s0, s1, bench, phases=[0, 3])
    gross = HL.phase_stats(b, s, 10, 10, s0, s1, bench, phases=[0, 3], gross=True)
    assert gross["mean"] >= net["mean"] and 0 < net["turnover"] <= 1.0 + 1e-9
    buf = HL.phase_stats(b, s, 10, 10, s0, s1, bench, phases=[0, 3], buffer=5.0)
    assert buf["turnover"] <= net["turnover"] + 1e-9                       # 缓冲区降低换手
    assert np.isfinite(net["tracking_error"]) and net["tracking_error"] > 0


def test_split_by_flag():
    x = np.array([np.nan, 0.01, 0.02, -0.01, 0.03, 0.0])
    flag = np.array([True, True, False, False, True, True])
    out = HL.split_by_flag(x, flag, 0, 6)
    assert out["on"]["days"] == 3 and out["off"]["days"] == 2               # 第 t 日的收益按 t−1 日的状态
    assert out["on"]["ann_mean_excess"] == pytest.approx(np.mean([0.01, 0.02, 0.0]) * B.DAYS_PER_YEAR)
