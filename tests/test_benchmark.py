# -*- coding: utf-8 -*-
"""D-SO2-7 / 8：主板等权基准（收盘到收盘、封存段的开盘到开盘）、候选逐日收益、超额与 Newey-West t；
combo_benchmark 的核对（合成数据）。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import benchmark as B  # noqa: E402
from vinf.alpha import combo as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=1060, N=220, seed=51, ext=False)
    d = base["dates"]
    k = sum(1 for x in d if x <= C.LAST_TEST)
    base = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v)
            for key, v in base.items()}
    base["dates"], base["T"] = list(d[:k]), k
    rng = np.random.default_rng(7)
    s = s[:k]
    feats = {"a": s, "b": s + rng.normal(0, 2, s.shape), "c": rng.normal(size=s.shape)}
    cats = {"a": "x", "b": "x", "c": "y"}
    return base, feats, cats


def test_benchmark_daily_by_hand():
    dates = ["20220103", "20220104", "20220105", "20220106"]
    c = np.array([[10., 20., 5., 8.],
                  [11., 20., np.nan, 8.8],         # 第 3 只停牌：不计
                  [11., 22., 5., np.nan],          # 第 4 只第 2 天退市：记 −1
                  [12.1, 22., 5.5, np.nan]])
    dl = np.zeros((4, 4), bool)
    dl[2:, 3] = True
    base = {"dates": dates, "codes": ["a", "b", "c", "d"], "T": 4, "N": 4, "chfq": c, "delist": dl}
    U = np.ones((4, 4), bool)
    U[:, 1] = [True, True, False, True]              # 第 2 只第 2 行（作为 t−1）不在股票池
    U &= ~dl
    r = B.benchmark_daily(base, U)
    assert np.isnan(r[0])
    np.testing.assert_allclose(r[1], np.mean([0.1, 0.0, 0.1]))          # 第 3 只停牌不计
    np.testing.assert_allclose(r[2], np.mean([0.0, 0.1, -1.0]))         # 第 3 只前一天停牌不计；第 4 只退市 −1
    np.testing.assert_allclose(r[3], np.mean([0.1, 0.1]))               # 第 2 只不在 t−1 股票池；第 4 只已退市


def test_benchmark_daily_open_by_hand():
    """D-SO2-8：开盘到开盘、股票池按入场前一交易日（t−2）、持有期内退市 −1、停牌不计。"""
    o = np.array([[10., 20., 5., 8.],
                  [10., 20., 5., 8.],
                  [11., 22., np.nan, 8.8],        # 第 3 只停牌：这一天不计
                  [11., 22., 5.5, np.nan],         # 第 4 只这天退市：记 −1
                  [12.1, 22., 5.5, np.nan]])
    dl = np.zeros((5, 4), bool)
    dl[3:, 3] = True
    base = {"dates": ["20220103", "20220104", "20220105", "20220106", "20220107"], "codes": list("abcd"),
            "T": 5, "N": 4, "ohfq": o, "delist": dl}
    U = np.ones((5, 4), bool)
    U[1, 1] = False                                  # 第 2 只在第 1 行不在池 → 第 3 行（t−2 = 1）不计
    U &= ~dl
    r = B.benchmark_daily_open(base, U)
    assert np.isnan(r[:2]).all()
    np.testing.assert_allclose(r[2], np.mean([0.1, 0.1, 0.1]))          # 第 3 只停牌不计
    np.testing.assert_allclose(r[3], np.mean([0.0, -1.0]))              # 第 2 只不在 t−2 池；第 3 只前一天无开盘价；第 4 只退市 −1
    np.testing.assert_allclose(r[4], np.mean([0.1, 0.0, 0.0]))          # 第 4 只已退市：没有开盘价，不再计
    full = B.benchmark_daily_open(base)                                  # 不给 U 时用 default_universe
    assert full.shape == (5,)


def test_stats_matches_engine_metrics():
    from vinf.alpha.portfolio_engine import metrics
    rng = np.random.default_rng(1)
    nav = 1e6 * np.cumprod(1 + rng.normal(0.0005, 0.01, 500))
    m = metrics(nav, 1e6, start=10, end=480)
    s = B.stats(nav[11:480] / nav[10:479] - 1)
    for k in ("ann_return", "sharpe", "max_dd"):
        assert abs(m[k] - s[k]) < 1e-9, k
    assert s["days"] == m["days"] - 1


def test_portfolio_daily_matches_default_portfolio(world):
    base, feats, cats = world
    U = C.E.default_universe(base)
    X, _ = C.build_tensor(feats, U)
    cfg = C.Config("t", "ridge", 0.1, 10, "none", 10, 10)
    score = C.score_config(cfg, X, list(cats.values()), C.targets(base, U), U, base["dates"])
    s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
    daily, nav, _ = B.portfolio_daily(base, score, cfg.H, cfg.K, s0, s1)
    ref = C.default_portfolio(base)(score, cfg)
    got = B.stats(daily[s0 + 1:s1])
    assert abs(got["ann_return"] - ref["ann_return"]) < 1e-9
    assert abs(got["max_dd"] - ref["max_dd"]) < 1e-9
    assert np.isnan(daily[:s0 + 1]).all() and np.isnan(daily[s1:]).all()
    with pytest.raises(ValueError, match="10 只"):
        B.portfolio_daily(base, score, 10, 11, s0, s1)


def test_excess_and_rule():
    rng = np.random.default_rng(3)
    b = rng.normal(0.0003, 0.01, 600)
    c = b + 0.001 + rng.normal(0, 0.002, 600)        # 每天稳定多 0.1%
    x = B.excess(c, b, 0, 600)
    assert x["ann_excess"] > 0.2 and x["nw_t"] > 5 and x["nw_lags"] == B.NW_LAGS and x["days"] == 599
    assert abs(x["nw_t"] - C.E.newey_west_t(c[1:] - b[1:], B.NW_LAGS)) < 1e-12
    assert B.beats_benchmark(x["candidate"], x["benchmark"])
    y = B.excess(b, c, 0, 600)
    assert y["ann_excess"] < 0 and y["nw_t"] < -5 and not B.beats_benchmark(y["candidate"], y["benchmark"])
    assert not B.beats_benchmark({"ann_return": np.nan}, {"ann_return": 0.0})
    dates = [f"2022{m:02d}{d:02d}" for m in range(1, 13) for d in range(1, 26)][:300] + \
            [f"2023{m:02d}{d:02d}" for m in range(1, 13) for d in range(1, 26)][:300]
    by = B.excess_by_period(c, b, dates, 0, 600, lambda s: s[:4])
    assert set(by) == {"2022", "2023"} and by["2022"]["days"] == 299 and by["2023"]["days"] == 300
    assert all(v["excess"] > 0 for v in by.values())


def test_compare_checks_ledger_and_combo(world, tmp_path):
    import combo_benchmark as CB
    base, feats, cats = world
    cfgs = [c for c in C.grid() if c.cid in {"ridge_0.1|h10|none|H10K10", "ew|h10|none|H10K10"}]
    p = str(tmp_path / "t.jsonl")
    res = C.run_combo(base, feats, cats, trials_path=p, configs=cfgs, prereg="abc")
    with open(p, encoding="utf-8") as fh:
        n_before = sum(1 for _ in fh)
    combo_res = json.loads(json.dumps(C._clean(res) if hasattr(C, "_clean") else res, default=float))
    from vinf.alpha import longrun
    ledger = C.ledger_rank_ic(p, longrun.family("combo"))
    cids = [c.cid for c in cfgs]
    out = CB.compare(base, feats, cats, combo_res, ledger, cids)
    with open(p, encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == n_before                      # 不登记试验
    assert set(out["candidates"]) == set(cids) and out["window"] == [C.FIRST_TEST, C.LAST_TEST]
    for cid, x in out["candidates"].items():
        assert abs(x["candidate"]["ann_return"] - res["configs"][cid]["portfolio"]["ann_return"]) < 1e-9
        assert abs(x["benchmark"]["ann_return"] - out["benchmark"]["ann_return"]) < 1e-12
        assert set(x["by_year"]) == {"2022", "2023"}
        assert x["send_to_holdout"] == (x["candidate"]["ann_return"] > out["benchmark"]["ann_return"])
    md = CB.to_markdown(out)
    assert "主板等权" in md and "超额 NW t" in md and "显著" not in md and "有效" not in md
    for cid in cids:
        assert f"| {cid} |" in md
    bad = dict(ledger)
    bad[cids[0]] += 1e-6
    with pytest.raises(RuntimeError, match="台账"):
        CB.compare(base, feats, cats, combo_res, bad, cids)
    combo_res["configs"][cids[1]]["portfolio"]["ann_return"] += 1e-6
    with pytest.raises(RuntimeError, match="combo.json"):
        CB.compare(base, feats, cats, combo_res, ledger, cids[1:])
