# -*- coding: utf-8 -*-
"""第五阶段组合网格：预登记的网格、线性模型、季度滚动的 purge、各方法与状态处理能跑、试验登记与上限、PBO / DSR / 候选（合成数据）。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import combo as C  # noqa: E402
from vinf.alpha import trials  # noqa: E402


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
    feats = {"a": s, "b": s + rng.normal(0, 2, s.shape), "c": rng.normal(size=s.shape), "d": -s + rng.normal(0, 3, s.shape)}
    feats["d"] = -feats["d"]                                   # 方向已乘好
    cats = {"a": "x", "b": "x", "c": "y", "d": "y"}
    labels = np.array(["risk_on", "neutral", "risk_off", "unknown"])[rng.integers(0, 4, k)]
    return base, feats, cats, labels


def test_grid_matches_prereg():
    g = C.grid()
    assert len(g) == 103 and len({c.cid for c in g}) == 103 and len(g) <= 120
    assert all(c.K <= 10 for c in g)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "COMBO_PREREG.md"), encoding="utf-8") as fh:
        pre = fh.read()
    assert "共 **103** 个配置" in pre
    for c in g:
        assert f"`{c.cid}`" in pre, c.cid


def test_linear_models_match_closed_forms():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5))
    y = X @ np.array([1.0, 0.0, -0.5, 0.0, 0.2]) + rng.normal(0, 0.5, 3000)
    r = C.Linear("ridge", 1e-6).fit(X, y)
    ols = np.linalg.lstsq(np.c_[X, np.ones(3000)], y, rcond=None)[0]
    np.testing.assert_allclose(r.w, ols[:5], atol=1e-3)
    la = C.Linear("lasso", 0.1).fit(X, y)
    assert la.w[1] == 0 and la.w[3] == 0 and la.w[0] > 0.5             # L1 把无关系数压到 0
    en = C.Linear("enet", 0.1).fit(X, y)
    assert abs(en.w[0]) < abs(r.w[0]) and np.isfinite(en.predict(X)).all()
    # 坐标下降的 KKT 条件
    Xc = X - X.mean(0)
    g = Xc.T @ (y - y.mean() - Xc @ la.w) / len(y)
    nz = la.w != 0
    np.testing.assert_allclose(g[nz], 0.1 * np.sign(la.w[nz]), atol=1e-6)
    assert np.all(np.abs(g[~nz]) <= 0.1 + 1e-6)


def test_quarter_blocks_and_purge(world):
    base = world[0]
    q = C.quarter_blocks(base["dates"])
    assert len(q) == 8 and q[0][0] == "2022Q1" and q[-1][0] == "2023Q4"


def test_scores_only_use_past_labels(world):
    """改动测试季度及以后的价格，不改变该季度的分数（训练标签止于 purge 之前）。"""
    base, feats, cats, _ = world
    U = C.E.default_universe(base)
    X, _ = C.build_tensor(feats, U)
    cfg = C.Config("t", "ridge", 0.1, 10, "none", 10, 10)
    Y = C.targets(base, U)
    s1 = C.score_config(cfg, X, list(cats.values()), Y, U, base["dates"])
    _, a, b = C.quarter_blocks(base["dates"])[2]
    o = base["ohfq"].copy()
    o[a:] *= np.exp(np.random.default_rng(3).normal(0, 0.3, o[a:].shape))
    b2 = dict(base, ohfq=o)
    s2 = C.score_config(cfg, X, list(cats.values()), C.targets(b2, U), U, base["dates"])
    np.testing.assert_allclose(s1[a:b], s2[a:b], equal_nan=True)


def test_run_combo_subset(world, tmp_path):
    pytest.importorskip("lightgbm", reason="LightGBM 没装：组合里的 LightGBM 配置会直接报错（不降级），这里跳过")
    base, feats, cats, labels = world
    cfgs = [c for c in C.grid() if c.cid in {
        "ew|h10|none|H10K10", "icw|h5|none|H5K10", "ridge_0.1|h10|none|H10K10", "lasso_0.001|h20|none|H20K10",
        "enet_0.001|hmulti|none|H10K10", "lgbm_shallow|h1|none|H5K10", "hier_ew|h10|none|H10K10",
        "hier_ridge_0.1|h10|none|H10K10", "ridge_0.1|h10|feature|H10K10", "ridge_0.1|h10|split|H10K10",
        "ew|h10|none|H5K5"}]
    assert len(cfgs) == 11
    p = str(tmp_path / "t.jsonl")
    res = C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=cfgs, prereg="abc")
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert len(recs) == 11 and {r["params"]["family"] for r in recs} == {"combo_grid_2022_2023"}
    for c, r in res["configs"].items():
        assert np.isfinite(r["rank_ic_mean"]), c
        assert r["portfolio"]["days"] > 400 and r["portfolio"]["max_dd"] <= 0
        assert 0 <= r["portfolio"]["turnover"] <= 1.0001
        assert 0 <= r["portfolio"]["size_pctl_mean"] <= 1 and np.isfinite(r["rank_ic_size_neutral"])
        assert set(r["by_regime"]) == set(C.STATES)
    assert res["configs"]["ridge_0.1|h10|none|H10K10"]["rank_ic_mean"] > 0.05      # 合成信号能找回
    assert 0 <= res["pbo"]["pbo"] <= 1 and res["dsr_n"] == 11
    assert 1 <= len(res["candidates"]) <= 3
    fams = [("lgbm" if res["configs"][c]["config"]["method"] == "lgbm" else
             "hier" if res["configs"][c]["config"]["method"].startswith("hier") else "lin") for c in res["candidates"]]
    assert len(set(fams)) == len(fams)
    assert res["cost_model"]["commission"] > 0 and res["cost_model"]["slippage_each_side"] > 0
    md = C.to_markdown(res)
    assert "交易成本" in md and "持仓市值分位" in md and "市值中性 rank IC" in md
    assert "不是独立证据" in md and "显著" not in md and "有效" not in md
    C.save(res, str(tmp_path / "o"))
    assert json.loads((tmp_path / "o" / "combo.json").read_text(encoding="utf-8"))["n_configs"] == 11


def test_cap_and_guards(world, tmp_path):
    base, feats, cats, _ = world
    p = str(tmp_path / "t.jsonl")
    for _ in range(115):
        trials.register("combo", "combo_grid_2022_2023", "x", {}, "a", "b", {}, _fallback_path=p)
    with pytest.raises(RuntimeError, match="上限 120"):
        C.run_combo(base, feats, cats, trials_path=p, configs=C.grid()[:6])
    cfg = C.Config("x", "ridge", 0.1, 10, "split", 10, 10)
    U = C.E.default_universe(base)
    X, _ = C.build_tensor(feats, U)
    with pytest.raises(ValueError, match="R3"):
        C.score_config(cfg, X, list(cats.values()), C.targets(base, U), U, base["dates"])


def test_lgbm_missing_raises(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "lightgbm":
            raise ImportError("no lightgbm")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError):
        C.LGB("medium")


def test_size_exposure_and_size_neutral_ic(world):
    """分数 = log 市值：持仓集中在大市值（平均分位高），市值中性后的 rank IC 接近 0。"""
    base, _, _, _ = world
    U = C.E.default_universe(base)
    d = np.asarray(base["dates"], dtype=object)
    test = (d >= C.FIRST_TEST) & (d <= C.LAST_TEST)
    score = np.where(test[:, None], np.log(np.asarray(base["total_mv"], float)), np.nan)
    cfg = C.Config("mv", "ew", None, 10, "none", 10, 10)
    fwd = {h: C.E.forward_returns(base, h, seal_to=C.LAST_TEST) for h in (1, 5, 10, 20)}
    r = C.evaluate_config(cfg, score, base, U, fwd, fwd[1], None, C.default_portfolio(base))
    assert r["portfolio"]["size_pctl_mean"] > 0.85
    assert abs(r["rank_ic_size_neutral"]) < 0.02


def test_cost_model_reports_and_stops_without_costs(monkeypatch):
    cm = C.cost_model()
    assert cm["commission"] == 0.00025 and cm["slippage_each_side"] == 0.001 and cm["commission_min_yuan"] == 5.0
    from vinf.bt import engine2 as EG
    monkeypatch.setattr(EG, "FEE", 0.0)
    with pytest.raises(RuntimeError, match="停下报告"):
        C.cost_model()
