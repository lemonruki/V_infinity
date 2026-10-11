# -*- coding: utf-8 -*-
"""C6 组合到持仓的桥接：前 2000 名 → Engine2.plan_day → 按 Engine2 口径（t+1 开盘、整手、费用）回放。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import bridge as B  # noqa: E402
from vinf.bt.engine2 import Engine2, ExecConfig  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    base, s = make_base(T=500, N=300, seed=5, ext=False)
    return base, s


def test_top_n_mask_exact_with_ties():
    s = np.array([[5.0, 3.0, 3.0, 3.0, np.nan, 1.0]])
    m = B.top_n_mask(s, 3)
    assert np.isfinite(m).sum() == 3
    np.testing.assert_array_equal(np.isfinite(m[0]), [True, True, True, False, False, False])
    assert np.array_equal(np.isfinite(B.top_n_mask(s, None)), np.isfinite(s))


def test_scores_to_frame(synth):
    base, s = synth
    df = B.scores_to_frame(s, base, n=20)
    assert (df.groupby("date").size() <= 20).all()
    first = df[df["date"] == base["dates"][100]]
    assert first["score"].is_monotonic_decreasing


def test_plan_matches_engine2_and_respects_filters(synth):
    base, s = synth
    t = 250
    p = B.plan_from_scores(base, s, t)
    sc = np.full((t + 1, base["N"]), np.nan)
    sc[t] = s[t]
    direct = Engine2(base, ExecConfig()).plan_day(sc, t, 10, "main")
    assert p["bench"] == [str(base["codes"][j]) for j in direct]
    assert p["targets"] == p["bench"][:10] and len(p["bench"]) <= 20
    ci = {str(c): j for j, c in enumerate(base["codes"])}
    for c in p["bench"]:
        j = ci[c]
        assert base["board"][j] == 2 and base["st_kind"][t, j] == 0
        assert not base["s_prefix"][t, j] and base["traded"][t, j]
        assert base["raw_close"][t, j] >= 2.0 and base["total_mv"][t, j] >= 1e5


def test_plan_only_uses_top_n_and_decision_row(synth):
    base, s = synth
    t = 300
    p = B.plan_from_scores(base, s, t, top_n=15)
    top15 = set(np.argsort(-np.nan_to_num(s[t], nan=-np.inf))[:15])
    ci = {str(c): j for j, c in enumerate(base["codes"])}
    assert all(ci[c] in top15 for c in p["bench"])
    s2 = s.copy()
    s2[t + 1:] = np.random.default_rng(0).standard_normal(s2[t + 1:].shape)   # 改未来
    assert B.plan_from_scores(base, s2, t, top_n=15) == p


def test_replay_default_equals_engine2_run(synth):
    """默认不截断（D-C6-1）：与直接调用 Engine2.run 完全一致。"""
    base, s = synth
    r = B.replay(base, s, H=10, K=10)
    _, nav, _ = Engine2(base, ExecConfig()).run(s, 10, 10, "main")
    np.testing.assert_allclose(r["nav"], nav)
    assert r["summary"]["top_n"] is None


def test_top_n_is_optional_and_off_by_default(synth):
    base, s = synth
    t = 300
    assert B.plan_from_scores(base, s, t) == B.plan_from_scores(base, s, t, top_n=None)
    # 截断很紧时，候补名单只能来自前 top_n
    p = B.plan_from_scores(base, s, t, top_n=12)
    assert len(p["bench"]) <= 12
    r = B.replay(base, s, H=10, K=10, top_n=B.PROD_TOP_N)
    assert r["summary"]["top_n"] == B.PROD_TOP_N


def test_replay_is_causal(synth):
    """决策只用当日分数：改动第 t 天之后的分数，t 日及以前的净值不变。"""
    base, s = synth
    t = 220
    a = B.replay(base, s, H=10, K=10)
    s2 = s.copy()
    s2[t:] = -s2[t:]
    b = B.replay(base, s2, H=10, K=10)
    np.testing.assert_allclose(a["nav"][: t + 1], b["nav"][: t + 1])
    assert not np.allclose(a["nav"][t + 20:], b["nav"][t + 20:])


def test_replay_trade_timing_and_signal(synth):
    base, s = synth
    H = 10
    r = B.replay(base, s, H=H, K=10)
    tr = r["trades"]
    assert len(tr) and (tr["buy_t"] % H == 0).all()          # 买入的决策日都在调仓日
    assert (tr["sell_t"] > tr["buy_t"]).all()                  # 成交都在决策日之后
    rnd = B.replay(base, np.random.default_rng(1).standard_normal(s.shape), H=H, K=10)
    assert r["summary"]["final_nav"] > rnd["summary"]["final_nav"]   # 合成真信号确实被执行出来
    assert r["summary"]["n_trades"] == len(tr) and r["summary"]["top_n"] is None
