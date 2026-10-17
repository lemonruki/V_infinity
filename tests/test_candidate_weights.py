# -*- coding: utf-8 -*-
"""候选因子权重描述（scripts/candidate_weights.py）：记录到的模型就是打分用的模型、分层的等效因子系数、gain 占比、
类别汇总、不登记试验、核对不一致时停下（合成数据）。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import combo as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
CIDS = ("enet_0.0001|h20|none|H20K10", "lgbm_shallow|hmulti|none|H10K10", "hier_ridge_0.1|hmulti|none|H10K10")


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
    feats = {"a": s, "b": s + rng.normal(0, 2, s.shape), "c": rng.normal(size=s.shape), "d": rng.normal(size=s.shape)}
    cats = {"a": "x", "b": "x", "c": "y", "d": "z"}
    econ = {"a": "price_volume", "b": "price_volume", "c": "event", "d": "price_volume"}
    return base, feats, cats, econ


def test_capture_restores_and_is_transparent():
    import candidate_weights as CW
    before = (C._fit_predict, C.Linear.fit, C.LGB.fit)
    with pytest.raises(ZeroDivisionError):
        with CW.capture_models():
            assert C.Linear.fit is not before[1]
            1 / 0
    assert (C._fit_predict, C.Linear.fit, C.LGB.fit) == before


def test_weights_on_synthetic(world, tmp_path):
    pytest.importorskip("lightgbm", reason="LightGBM 没装：第 2 个候选会直接报错（不降级），这里跳过")
    import candidate_weights as CW
    from vinf.alpha import longrun
    base, feats, cats, econ = world
    p = str(tmp_path / "t.jsonl")
    cfgs = [c for c in C.grid() if c.cid in CIDS]
    C.run_combo(base, dict(feats), cats, trials_path=p, configs=cfgs, prereg="abc")
    with open(p, encoding="utf-8") as fh:
        n0 = sum(1 for _ in fh)
    ledger = C.ledger_rank_ic(p, longrun.family("combo"))
    out = CW.weights(base, dict(feats), cats, econ, ledger, list(CIDS))
    with open(p, encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == n0                                        # 不登记试验
    names = out["features"]
    assert names == list(feats)
    for cid, c in out["candidates"].items():
        assert c["windows"] == ["2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2", "2023Q3", "2023Q4"]
        assert abs(c["rank_ic_check"] - ledger[cid]) < 1e-9
        W = CW.per_factor(c, names, out["cats"])
        assert W.shape == (8, len(names))
        sh = CW.shares(W, out["cats"])
        assert abs(sum(sh.values()) - 1) < 1e-9
    g = out["candidates"][CIDS[1]]
    Wg = CW.per_factor(g, names, out["cats"])
    assert g["kind"] == "gain" and np.allclose(Wg.sum(axis=1), 1) and (Wg >= 0).all()
    assert np.argmax(Wg.mean(axis=0)) in (0, 1)                               # 信号在 a、b 上
    lin = out["candidates"][CIDS[0]]
    assert lin["kind"] == "linear" and np.asarray(lin["raw"]).shape == (8, 4)
    assert np.asarray(lin["raw"])[:, 0].mean() > 0                            # 方向一致的信号得到正系数
    # 分层：等效因子系数 · 原始特征 = 类间系数 · 类分数（类分数 = 类内等权平均）
    h = out["candidates"][CIDS[2]]
    assert h["kind"] == "hier" and h["columns"] == ["x", "y", "z"]
    U = C.E.default_universe(base)
    X, _ = C.build_tensor(feats, U)
    Xm = C._hier(X, list(cats.values()))[0]
    Wh = CW.per_factor(h, names, out["cats"])
    t = int(np.flatnonzero(U.any(axis=1))[-1])
    m = U[t]
    np.testing.assert_allclose(X[t, m].astype(float) @ Wh[3], Xm[t, m].astype(float) @ np.asarray(h["raw"])[3],
                               rtol=1e-5, atol=1e-6)
    md = CW.to_markdown(out, {"data": "synthetic", "trials": "t.jsonl"})
    for cid in CIDS:
        assert f"## {cid}" in md
    assert md.count("### 前 15 个因子") == 3 and "按模型分组汇总" in md and "按经济类别汇总" in md
    assert "各窗口的类间系数" in md and "并列" in md and "偏效应" in md and "显著" not in md and "有效" not in md
    bad = dict(ledger)
    bad[CIDS[0]] += 1e-6
    with pytest.raises(RuntimeError, match="台账"):
        CW.weights(base, dict(feats), cats, econ, bad, [CIDS[0]])


def test_main_end_to_end(world, tmp_path):
    pytest.importorskip("lightgbm")
    import candidate_weights as CW
    import vinf.alpha.features_basic  # noqa: F401
    from vinf.alpha import longrun
    base = world[0]
    w3j = {"features": {"mom_20": {"verdict": "存活", "direction": -1}, "vol_20": {"verdict": "存活", "direction": -1},
                        "skew_20": {"verdict": "淘汰", "direction": -1}}, "events": {}}
    (tmp_path / "w3.json").write_text(json.dumps(w3j, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "lib.json").write_text(json.dumps({"features": {}}), encoding="utf-8")
    import combo_benchmark as CB
    feats, cats = CB.build_features(base, str(tmp_path / "w3.json"), str(tmp_path / "lib.json"))
    p = str(tmp_path / "t.jsonl")
    cid = "enet_0.0001|h20|none|H20K10"
    res = C.run_combo(base, feats, cats, trials_path=p, configs=[c for c in C.grid() if c.cid == cid], prereg="abc")
    (tmp_path / "combo.json").write_text(json.dumps({"candidates": [cid]}), encoding="utf-8")
    out = tmp_path / "w.md"
    rc = CW.main(["--data", "snapshot:/x", "--trials", p, "--w3", str(tmp_path / "w3.json"), "--lib-w3",
                  str(tmp_path / "lib.json"), "--combo", str(tmp_path / "combo.json"), "--out", str(out)],
                 loader=lambda s, f: base)
    assert rc == 0 and res["candidates"] == [cid]
    md = out.read_text(encoding="utf-8")
    assert "| mom_20 |" in md or "mom_20 |" in md
    assert len(C.ledger_rank_ic(p, longrun.family("combo"))) == 1
