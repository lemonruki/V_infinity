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
    assert "## 封存段候选" in md and "e10_seal_ratio" in md
    for c in res["candidates"]:
        assert f"| {c} |" in md.split("## 封存段候选")[1]
    assert "不是独立证据" in md and "显著" not in md and "有效" not in md
    C.save(res, str(tmp_path / "o"))
    assert json.loads((tmp_path / "o" / "combo.json").read_text(encoding="utf-8"))["n_configs"] == 11


def test_cap_and_guards(world, tmp_path):
    base, feats, cats, _ = world
    p = str(tmp_path / "t.jsonl")
    g = C.grid()
    trials.register("combo", "combo_grid_2022_2023", g[0].cid, {}, "a", "b", {"rank_ic_mean": 0.0},
                    n_configs=116, _fallback_path=p)                       # 已用 116（台账前缀 = 第 1 个配置）
    with pytest.raises(RuntimeError, match="上限 120"):
        C.run_combo(base, feats, cats, trials_path=p, configs=g[:6])        # 新增 5 → 121 > 120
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


# ---------------- D-SO2-5：交互项按行构建，与旧路径（整张设计张量）逐项等价；复算核对；逐个写出 ----------------

def _eval_all(cfg, base, feats, cats, labels, materialize):
    U = C.E.default_universe(base)
    names = list(feats)
    X, _ = C.build_tensor(feats, U)
    Y = C.targets(base, U)
    st = C.state_codes(labels, base["T"])
    fwd = {h: C.E.forward_returns(base, h, seal_to=C.LAST_TEST) for h in (1, 5, 10, 20)}
    s = C.score_config(cfg, X, [cats[n] for n in names], Y, U, base["dates"], st, materialize=materialize)
    r = C.evaluate_config(cfg, s, base, U, fwd, fwd[1], st, C.default_portfolio(base))
    return s, r


def _flat(r):
    out = {}
    for k, v in r.items():
        if k == "config":
            continue
        if isinstance(v, dict):
            for k2, v2 in _flat(v).items():
                out[f"{k}.{k2}"] = v2
        elif isinstance(v, np.ndarray):
            out[k] = v
        else:
            out[k] = v
    return out


@pytest.mark.parametrize("cid", ["ridge_0.1|h10|none|H10K10", "ridge_0.1|h10|feature|H10K10",
                                 "enet_0.001|h10|feature|H10K10", "hier_ridge_0.1|h10|feature|H10K10",
                                 "lgbm_medium|h10|feature|H10K10"])
def test_row_design_equals_materialized_tensor(world, cid):
    if "lgbm" in cid:
        pytest.importorskip("lightgbm")
    base, feats, cats, labels = world
    cfg = next(c for c in C.grid() if c.cid == cid)
    s_old, r_old = _eval_all(cfg, base, feats, cats, labels, materialize=True)
    s_new, r_new = _eval_all(cfg, base, feats, cats, labels, materialize=False)
    assert np.isfinite(s_new).any()
    np.testing.assert_allclose(s_new, s_old, rtol=0, atol=1e-9, equal_nan=True)
    fo, fn = _flat(r_old), _flat(r_new)
    assert fo.keys() == fn.keys()
    for k in fo:
        a, b = np.asarray(fo[k], float), np.asarray(fn[k], float)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9, equal_nan=True, err_msg=k)


def test_row_design_matches_tensor_slices(world):
    base, feats, cats, labels = world
    U = C.E.default_universe(base)
    X, _ = C.build_tensor(feats, U)
    st = C.state_codes(labels, base["T"])
    for method in ("ridge", "lgbm"):
        cfg = C.Config("x", method, 0.1 if method == "ridge" else "medium", 10, "feature", 10, 10)
        full = C._design(X, cfg, st)
        for t in (100, 500, 900):
            m = U[t]
            np.testing.assert_array_equal(C._row_design(X[t, m], cfg, int(st[t])), full[t, m])


def test_recheck_logged_configs_and_progress_file(world, tmp_path):
    base, feats, cats, labels = world
    cfgs = [c for c in C.grid() if c.cid in {"ew|h10|none|H10K10", "icw|h5|none|H5K10", "ridge_0.1|h10|feature|H10K10"}]
    cfgs = [c for c in C.grid() if c in cfgs]
    p = str(tmp_path / "t.jsonl")
    C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=cfgs[:2])      # 中断前登记了前 2 个
    n_before = trials.family_total(p, "combo_grid_2022_2023")
    prog = tmp_path / "prog.jsonl"
    res = C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=cfgs, progress_path=str(prog))
    assert res["rechecked"] == [c.cid for c in cfgs[:2]] and res["registered"] == [cfgs[2].cid]
    assert trials.family_total(p, "combo_grid_2022_2023") == n_before + 1           # 复算不另计
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    marks = [r for r in recs if r.get("source") == "recheck"]
    assert [m["factor"] for m in marks] == [c.cid for c in cfgs[:2]]
    assert all(m["note"].startswith("已复算、结果一致") and m["metrics"]["abs_diff"] < 1e-9 for m in marks)
    lines = prog.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["cid"] for x in lines] == [c.cid for c in cfgs]
    # 台账值被改动 → 复算对不上，报错停下
    bad = [dict(r) for r in recs]
    for r in bad:
        if r.get("source", "research") == "research" and r["factor"] == cfgs[0].cid:
            r["metrics"] = dict(r["metrics"], rank_ic_mean=r["metrics"]["rank_ic_mean"] + 1e-6)
    p2 = tmp_path / "t2.jsonl"
    p2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad
                            if r.get("source", "research") == "research" and r["factor"] != cfgs[2].cid) + "\n",
                  encoding="utf-8")
    with pytest.raises(RuntimeError, match="复算不一致"):
        C.run_combo(base, feats, cats, trials_path=str(p2), regime_labels=labels, configs=cfgs)


def test_logged_configs_must_be_grid_prefix(world, tmp_path):
    base, feats, cats, labels = world
    g = C.grid()
    p = str(tmp_path / "t.jsonl")
    trials.register("combo", "combo_grid_2022_2023", g[1].cid, {}, "a", "b", {"rank_ic_mean": 0.1}, _fallback_path=p)
    with pytest.raises(RuntimeError, match="前缀"):
        C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=g[:3])


def test_memprobe_reports_only_peak_memory(world, tmp_path, capsys):
    """D-SO2-5 的内存探测：只训练第一个窗口，只输出峰值内存，不登记试验、不写结果。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import combo_memprobe
    base, _, _, labels = world
    import vinf.alpha.features_basic  # noqa: F401
    from vinf.alpha import regime
    w3j = {"features": {"mom_20": {"verdict": "存活", "direction": -1}, "vol_20": {"verdict": "存活", "direction": -1}}}
    lj = {"features": {}}
    for k, v in (("w3", w3j), ("lib", lj)):
        (tmp_path / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    orig = regime.regime_labels
    import pandas as pd
    regime.regime_labels = lambda b, family: pd.DataFrame({"regime": labels})
    try:
        rc = combo_memprobe.main(["--data", "snapshot:/x", "--w3", str(tmp_path / "w3.json"),
                                  "--lib-w3", str(tmp_path / "lib.json")], loader=lambda s, f: base)
    finally:
        regime.regime_labels = orig
    out = capsys.readouterr().out
    assert rc == 0 and "峰值内存" in out and "IC" not in out and "收益" not in out



# ---------------- D-SO2-6：NaN 核对规则、分数恒定的机械判定、从中断处接着跑 ----------------

def test_constant_diag_and_exclusion(world, tmp_path):
    """lasso 正则极强 → 系数全为 0 → 分数恒定：标注、计入 PBO、不当候选；非零系数个数作为诊断输出。"""
    base, feats, cats, labels = world
    strong = C.Config("lasso_strong", "lasso", 10.0, 10, "none", 10, 10)
    normal = next(c for c in C.grid() if c.cid == "ridge_0.1|h10|none|H10K10")
    ew = next(c for c in C.grid() if c.cid == "ew|h10|none|H10K10")
    res = C.run_combo(base, feats, cats, trials_path=str(tmp_path / "t.jsonl"), regime_labels=labels,
                      configs=[strong, normal, ew])
    d = res["configs"]["lasso_strong"]["diag"]
    assert d["constant_score"] and d["nonzero_max"] == 0 and d["note"] == C.CONST_NOTE
    assert res["configs"]["ridge_0.1|h10|none|H10K10"]["diag"]["nonzero_min"] == len(feats)
    assert not res["configs"]["ridge_0.1|h10|none|H10K10"]["diag"]["constant_score"]
    assert res["constant_configs"] == ["lasso_strong"]
    assert "lasso_strong" not in res["candidates"] and res["best"] != "lasso_strong"
    assert res["pbo"]["days"] > 0                                     # 仍计入 PBO
    md = C.to_markdown(res)
    assert C.CONST_NOTE in md and "非零系数" in md


def test_constant_by_zero_std_days():
    U = np.ones((10, 5), bool)
    s = np.ones((10, 5))
    s[0] = np.arange(5)                                              # 10 天里 1 天有截面差异 → 90% 为 0，不到 99%
    cfg = C.Config("x", "ew", None, 10, "none", 10, 10)
    assert not C.constant_diag(cfg, s, U, [])["constant_score"]
    s[0] = 1.0
    assert C.constant_diag(cfg, s, U, [])["constant_score"]


def test_nan_recheck_rule_and_resume(world, tmp_path):
    base, feats, cats, labels = world
    strong = C.Config("lasso_strong", "lasso", 10.0, 10, "none", 10, 10)
    ew = next(c for c in C.grid() if c.cid == "ew|h10|none|H10K10")
    ridge = next(c for c in C.grid() if c.cid == "ridge_0.1|h10|none|H10K10")
    p = str(tmp_path / "t.jsonl")
    prog = tmp_path / "prog.jsonl"
    C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=[ew, strong],
                progress_path=str(prog))                               # 登记 2 个（strong 的 rank IC 是 NaN）
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert np.isnan(recs[1]["metrics"]["rank_ic_mean"])
    resume = {json.loads(x)["cid"]: json.loads(x) for x in prog.read_text(encoding="utf-8").splitlines()[:1]}
    res = C.run_combo(base, feats, cats, trials_path=p, regime_labels=labels, configs=[ew, strong, ridge],
                      resume=resume)
    assert res["resumed"] == [ew.cid] and res["rechecked"] == ["lasso_strong"] and res["registered"] == [ridge.cid]
    with open(p, encoding="utf-8") as fh:
        marks = [json.loads(x) for x in fh if '"recheck"' in x]
    assert [m["factor"] for m in marks] == ["lasso_strong"] and "ls_sharpe_ann" in marks[0]["metrics"]["compared"]
    assert res["configs"][ew.cid]["diag"]["resumed_without_recompute"]
    # 台账的 Sharpe 被改动 → NaN 规则下对不上 → 停下
    bad = []
    with open(p, encoding="utf-8") as fh:
        for x in fh:
            r = json.loads(x)
            if r.get("source", "research") != "research" or r["factor"] == ridge.cid:
                continue
            if r["factor"] == "lasso_strong":
                r["metrics"]["ls_sharpe_ann"] += 1e-6
            bad.append(r)
    p2 = tmp_path / "t2.jsonl"
    p2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="两边都是 NaN"):
        C.run_combo(base, feats, cats, trials_path=str(p2), regime_labels=labels, configs=[ew, strong, ridge],
                    resume=resume)
