# -*- coding: utf-8 -*-
"""候选分组收益（scripts/candidate_deciles.py）：成本口径、分组与前列分段、基准、调仓日与持有期、不登记试验（合成数据）。"""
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


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=1060, N=220, seed=51, ext=False)
    d = base["dates"]
    k = sum(1 for x in d if x <= C.LAST_TEST)
    base = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v)
            for key, v in base.items()}
    base["dates"], base["T"] = list(d[:k]), k
    return base, s[:k]


def test_after_cost_matches_engine2_terms():
    import candidate_deciles as CD
    from vinf.bt import engine2 as EG
    # 2022-01 买、2022-02 卖：印花税 0.001、过户费 0.00002（2022-04-29 前）
    got = CD.after_cost(0.10, "20220104", "20220210")
    want = 1.10 * (1 - EG.FEE - 0.001 - 0.00002 - 0.001) / (1 + EG.FEE + 0.00002 + 0.001) - 1
    assert abs(got - want) < 1e-15
    # 2023-09 卖：印花税 0.0005、过户费 0.00001
    got2 = CD.after_cost(0.0, "20230901", "20230915")
    assert abs(got2 - ((1 - EG.FEE - 0.0005 - 0.00001 - 0.001) / (1 + EG.FEE + 0.00001 + 0.001) - 1)) < 1e-15
    assert -0.004 < got2 < -0.003                                              # 一次往返约 0.3%
    np.testing.assert_allclose(CD.after_cost(np.array([0.0, 0.1]), "20230901", "20230915")[1],
                               CD.after_cost(0.1, "20230901", "20230915"))


def test_groups_with_oracle_score(world):
    """分数 = 未来持有期收益本身（只为测分组逻辑）：D10 > … > D1，前 10 名最高，十组平均 ≈ 基准。"""
    import candidate_deciles as CD
    base, _ = world
    U = C.E.default_universe(base)
    cfg = C.Config("t", "ridge", 0.1, 10, "none", 10, 10)
    fwd = C.E.forward_returns(base, 10, seal_to=C.LAST_TEST)
    out = CD.groups_for(cfg, fwd.copy(), base, U)
    g = out["groups"]
    assert out["H"] == 10 and out["periods"] > 40 and out["first"] >= C.FIRST_TEST and out["last"] <= C.LAST_TEST
    means = [g[f"D{i}"]["gross"] for i in range(1, 11)]
    assert all(a < b for a, b in zip(means, means[1:]))
    assert g["前 10 名"]["gross"] > g["第 11–30 名"]["gross"] > g["第 31–100 名"]["gross"] > g["D1"]["gross"]
    assert abs(np.mean(means) - out["benchmark"]) < 0.002                    # 十组大小几乎相同
    for k, v in g.items():
        assert v["net"] < v["gross"] and abs((v["gross"] - v["ex_gross"]) - out["benchmark"]) < 1e-12, k
        assert 0 <= v["size"] <= 1 and v["missing"] == 0                     # 分数有值 ⇒ 收益有值
    assert g["前 10 名"]["n"] == 10 and g["第 11–30 名"]["n"] == 20 and g["第 31–100 名"]["n"] == 70
    assert out["spread_gross"] > 0 and out["spread_win"] == 1.0


def test_periods_are_engine_rebalance_days(world):
    import candidate_deciles as CD
    from vinf.alpha import benchmark as B
    base, s = world
    U = C.E.default_universe(base)
    cfg = C.Config("t", "ridge", 0.1, 20, "none", 20, 10)
    out = CD.groups_for(cfg, np.asarray(s, float), base, U)
    s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
    d = C.E.norm_dates(base["dates"])
    assert out["first"] == d[s0]
    exp = [t for t in range(s0, s1, 20) if t + 1 + 20 < base["T"] and d[t + 1 + 20] <= C.LAST_TEST]
    assert out["periods"] == len(exp) and out["last"] == d[exp[-1]]


def test_run_checks_ledger_and_logs_nothing(world, tmp_path):
    import candidate_deciles as CD
    from vinf.alpha import longrun
    base, s = world
    rng = np.random.default_rng(7)
    feats = {"a": s, "b": s + rng.normal(0, 2, s.shape), "c": rng.normal(size=s.shape)}
    cats = {"a": "x", "b": "x", "c": "y"}
    cid = "ridge_0.1|h10|none|H10K10"
    p = str(tmp_path / "t.jsonl")
    C.run_combo(base, dict(feats), cats, trials_path=p, configs=[c for c in C.grid() if c.cid == cid], prereg="abc")
    with open(p, encoding="utf-8") as fh:
        n0 = sum(1 for _ in fh)
    ledger = C.ledger_rank_ic(p, longrun.family("combo"))
    out = CD.run(base, dict(feats), cats, ledger, [cid])
    with open(p, encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == n0
    x = out["candidates"][cid]
    assert abs(x["rank_ic_check"] - ledger[cid]) < 1e-9
    assert x["groups"]["D10"]["gross"] > x["groups"]["D1"]["gross"]           # 合成信号能找回
    md = CD.to_markdown(out, {"data": "synthetic", "trials": "t.jsonl"})
    assert md.splitlines()[2] == f"> **{CD.NOTE}。**"
    assert f"## {cid}" in md and "| D10 |" in md and "| 前 10 名 |" in md and "| 第 31–100 名 |" in md
    assert "显著" not in md and "有效" not in md
    bad = {cid: ledger[cid] + 1e-6}
    with pytest.raises(RuntimeError, match="台账"):
        CD.run(base, dict(feats), cats, bad, [cid])


def test_main_end_to_end(world, tmp_path):
    import candidate_deciles as CD
    import vinf.alpha.features_basic  # noqa: F401
    from vinf.alpha import longrun
    import combo_benchmark as CB
    base = world[0]
    w3j = {"features": {"mom_20": {"verdict": "存活", "direction": -1}, "vol_20": {"verdict": "存活", "direction": -1}},
           "events": {}}
    (tmp_path / "w3.json").write_text(json.dumps(w3j, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "lib.json").write_text(json.dumps({"features": {}}), encoding="utf-8")
    feats, cats = CB.build_features(base, str(tmp_path / "w3.json"), str(tmp_path / "lib.json"))
    cid = "ridge_0.1|h10|none|H10K10"
    p = str(tmp_path / "t.jsonl")
    C.run_combo(base, feats, cats, trials_path=p, configs=[c for c in C.grid() if c.cid == cid], prereg="abc")
    (tmp_path / "combo.json").write_text(json.dumps({"candidates": [cid]}), encoding="utf-8")
    out, js = tmp_path / "d.md", tmp_path / "d.json"
    rc = CD.main(["--data", "snapshot:/x", "--trials", p, "--w3", str(tmp_path / "w3.json"), "--lib-w3",
                  str(tmp_path / "lib.json"), "--combo", str(tmp_path / "combo.json"), "--out", str(out),
                  "--json", str(js)], loader=lambda s, f: base)
    assert rc == 0 and CD.NOTE in out.read_text(encoding="utf-8")
    assert cid in json.loads(js.read_text(encoding="utf-8"))["candidates"]
    assert len(C.ledger_rank_ic(p, longrun.family("combo"))) == 1
