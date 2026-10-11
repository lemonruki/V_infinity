# -*- coding: utf-8 -*-
"""R2 组合与执行层参数研究（合成数据）：
默认配置与 Engine2 逐日相同；换手缓冲区、竞价跳过、止盈止损、事件回避层、市场状态仓位、加权方式、股票池门槛各自生效且不用未来数据；
网格事先登记（先查预算、再登记、后回放），前推配置只读、前推家族拒绝；参数平原与随机对照；报告与命令行。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import param_study as PS  # noqa: E402
from vinf.alpha.portfolio_engine import PortfolioConfig, PortfolioEngine, metrics, regime_exposure  # noqa: E402
from vinf.bt.engine2 import Engine2, ExecConfig  # noqa: E402

FAMILY = "synthetic_pf_test"
ORDER = "REVIEW_999"


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=700, N=150, seed=23, ext=False)          # 20200102..约 2022-10
    return base, s


def _run(base, s, H=10, K=5, cfg=None, **pc):
    eng = PortfolioEngine(base, cfg or ExecConfig(), PortfolioConfig(**pc))
    r, nav, tr = eng.run(s, H, K, "main")
    return eng, nav, tr


def test_default_equals_engine2(world):
    base, s = world
    _, nav, tr = _run(base, s)
    _, nav2, tr2 = Engine2(base, ExecConfig()).run(s, 10, 5, "main")
    np.testing.assert_array_equal(nav, nav2)
    assert tr == tr2


def test_buffer_one_with_extension_matches_full_rebalance_turnover(world):
    """buffer 越大，调仓时保留的越多、买入越少（换手下降）；成交都在决策日之后。"""
    base, s = world
    e1, nav1, _ = _run(base, s, buffer=1.0, gap_skip=0.5)          # gap 50%：几乎不触发，只是走扩展路径
    e3, nav3, tr3 = _run(base, s, buffer=3.0, gap_skip=0.5)
    b1 = np.mean([x["bought"] for x in e1.rebalances[1:]])
    b3 = np.mean([x["bought"] for x in e3.rebalances[1:]])
    assert b3 < b1 and sum(x["kept"] for x in e3.rebalances) > 0
    assert all(x["kept"] == 0 for x in e1.rebalances)
    assert all(t["sell_t"] > t["buy_t"] for t in tr3 if t["kind"] == "sell")


def test_gap_skip_never_buys_gapped_open(world):
    base, s = world
    e, _, tr = _run(base, s, gap_skip=0.01)
    for t in tr:
        if t["kind"] != "buy":
            continue
        j = list(base["codes"]).index(t["code"])
        dec = t["buy_t"]
        assert base["raw_open"][dec + 1, j] < base["raw_close"][dec, j] * 1.01


def test_take_profit_stop_loss_exit_next_open(world):
    base, s = world
    e, nav, tr = _run(base, s, H=30, K=5, take_profit=0.05, stop_loss=0.05)
    early = [t for t in tr if t["kind"] == "sell" and (t["sell_t"] - t["buy_t"] - 1) % 30 != 0]
    assert early                                                    # 有不在调仓日的卖出
    for t in early:
        j = list(base["codes"]).index(t["code"])
        buy_px = base["raw_open"][t["buy_t"] + 1, j]
        k = t["sell_t"] - 1                                         # 前一个交易日收盘触发
        r = base["raw_close"][k, j] / buy_px - 1
        assert r >= 0.05 - 1e-12 or r <= -0.05 + 1e-12 or not base["traded"][k, j]


def test_avoid_layer_and_exit(world):
    base, s = world
    b = dict(base)
    avoid = np.zeros((b["T"], b["N"]), bool)
    top = np.argsort(-np.nan_to_num(s, nan=-np.inf), axis=1)[:, :3]
    for t in range(b["T"]):
        avoid[t, top[t]] = True                                     # 每天分数最高的 3 只都被回避
    b["avoid_x"] = avoid
    e, _, tr = _run(b, s, avoid_key="avoid_x", avoid_exit=True)
    for t in tr:
        if t["kind"] == "buy":
            j = list(b["codes"]).index(t["code"])
            assert not avoid[t["buy_t"], j]
    with pytest.raises(KeyError):
        _run(b, s, avoid_key="no_such")


def test_regime_exposure_limits_investment(world):
    base, s = world
    b = dict(base)
    b["half"] = np.full(b["T"], 0.5)
    e, nav, _ = _run(b, s, regime_key="half")
    eng = PortfolioEngine(b, ExecConfig(), PortfolioConfig(regime_key="half"))
    eng.run(s, 10, 5, "main")
    assert eng.cash > 0.3 * nav[-1]                                 # 大约一半是现金
    x = regime_exposure(base)
    assert x.shape == (base["T"],) and set(np.unique(x)) <= {0.5, 1.0}
    b2 = dict(base)
    b2["chfq"] = base["chfq"].copy()
    b2["chfq"][400:] *= 3.0                                         # 改未来：此前的仓位序列不变
    np.testing.assert_array_equal(regime_exposure(b2)[:400], x[:400])


def test_weightings_and_universe_threshold(world):
    base, s = world
    for w in ("score", "inv_vol"):
        e, nav, tr = _run(base, s, weighting=w, gap_skip=0.5)
        assert np.isfinite(nav[-1]) and any(t["kind"] == "buy" for t in tr)
    cfg = ExecConfig(risk_px_min=15.0)
    e, nav, tr = _run(base, s, cfg=cfg, gap_skip=0.5)
    for t in tr:
        if t["kind"] == "buy":
            j = list(base["codes"]).index(t["code"])
            assert base["raw_close"][t["buy_t"], j] >= 15.0
    with pytest.raises(ValueError):
        PortfolioConfig(weighting="cap")
    with pytest.raises(ValueError):
        PortfolioConfig(buffer=0.5)


def test_metrics():
    nav = np.array([1.0, 1.1, 1.0, 1.2])
    m = metrics(nav, 1.0, [{"dec": 0, "bought": 5}, {"dec": 2, "bought": 2}], 5)
    assert m["max_dd"] == pytest.approx(1.0 / 1.1 - 1) and m["turnover"] == pytest.approx(0.7)


# ---------- 研究流程 ----------

SPEC = {"grid": {"K": [5, 8], "buffer": [1.0, 2.0], "gap_skip": [None, 0.05]}, "fixed": {"H": 10}}


def test_spec_guards(tmp_path):
    fp = str(tmp_path / "fs.json")
    assert len(PS.check_spec(SPEC, FAMILY, fp)) == 8
    for fam in ("A1016", "A1016_main_300k"):
        with pytest.raises(PermissionError, match="前推"):
            PS.check_spec(SPEC, fam, fp)
    from vinf.alpha.family_registry import register_forward_start
    register_forward_start("fwd_x", "20261012", path=fp)
    with pytest.raises(PermissionError, match="前推"):
        PS.check_spec(SPEC, "fwd_x", fp)
    with pytest.raises(ValueError, match="family"):
        PS.check_spec(SPEC, "", fp)
    with pytest.raises(ValueError, match="前推账户的配置本身"):
        PS.check_spec({"grid": {"H": [30, 20]}}, FAMILY, fp)          # 网格里含 H30K10 默认配置
    with pytest.raises(ValueError, match="未知参数"):
        PS.check_spec({"grid": {"alpha": [1, 2]}}, FAMILY, fp)
    with pytest.raises(ValueError, match="至少 2 个"):
        PS.check_spec({"grid": {"K": [5]}}, FAMILY, fp)


def test_plateau_on_hand_results():
    grid = {"a": [1, 2, 3], "b": [0, 1]}
    sh = {(1, 0): 1.0, (2, 0): 2.0, (3, 0): 1.9, (1, 1): 0.5, (2, 1): 1.8, (3, 1): 0.1}
    res = [{"config": {"a": a, "b": b}, "select": {"sharpe": v}} for (a, b), v in sh.items()]
    p = PS.plateau(res, grid)
    assert p["best"]["config"] == {"a": 2, "b": 0} and p["n_neighbors"] == 3
    assert p["neighbor_ratio"] == pytest.approx(np.median([1.0, 1.9, 1.8]) / 2.0)
    assert p["plateau_share"] == pytest.approx(3 / 6)                # 2.0、1.9、1.8 ≥ 1.6
    assert p["marginal"]["a"]["2"]["median"] == pytest.approx(1.9)


def test_run_study_preregisters_and_reports(world, tmp_path):
    base, s = world
    tp = tmp_path / "trials.jsonl"
    seen = []
    real = PS.run_config

    def spy(*a, **k):
        seen.append(len(tp.read_text(encoding="utf-8").splitlines()) if tp.exists() else 0)
        return real(*a, **k)
    import unittest.mock as um
    with um.patch.object(PS, "run_config", spy):
        rep = PS.run_study(base, s, SPEC, family=FAMILY, start_order=ORDER, trials_path=str(tp),
                           forward_path=str(tmp_path / "fs.json"), n_random=4)
    rec = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines()]
    assert len(rec) == 1 and rec[0]["params"]["n_configs"] == 8 and rec[0]["params"]["family"] == FAMILY
    assert rec[0]["params"]["grid"] == SPEC["grid"] and all(x == 1 for x in seen)   # 登记先于任何回放
    assert len(rep["results"]) == 8 and rep["prod_baseline"]["config"] == PS.PROD
    assert rep["segments"]["select"][1] <= PS.SELECT_END < rep["segments"]["check"][0]
    assert set(rep["random"]) == {"best_select", "prod_baseline"}
    assert 0 <= rep["random"]["best_select"]["select"]["percentile"] <= 1
    md = PS.to_markdown(rep)
    for k in ("## 1 全部配置", "## 2 参数平原", "## 3 与随机组合对照", "只读对照基线", "不构成显著性结论"):
        assert k in md
    assert "统计显著" not in md


def test_run_study_guards(world, tmp_path):
    base, s = world
    tp = tmp_path / "trials.jsonl"
    from vinf.timeutil import now_cn
    tp.write_text(json.dumps({"ts": now_cn().strftime("%F %T"), "study": "x", "factor": "x", "source": "research",
                              "params": {"family": FAMILY, "n_configs": 45}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="预算"):
        PS.run_study(base, s, SPEC, family=FAMILY, start_order=ORDER, trials_path=str(tp),
                     forward_path=str(tmp_path / "fs.json"), n_random=2)
    assert len(tp.read_text(encoding="utf-8").splitlines()) == 1
    with pytest.raises(ValueError, match="开工令"):
        PS.run_study(base, s, SPEC, family=FAMILY, start_order="x", trials_path=str(tmp_path / "t2"))
    long_base, s2 = make_base(T=1100, N=40, seed=2, ext=False)
    with pytest.raises(PermissionError, match="设计期"):
        PS.run_study(long_base, s2, SPEC, family=FAMILY, start_order=ORDER, trials_path=str(tmp_path / "t3"),
                     forward_path=str(tmp_path / "fs.json"))


def test_add_layers(world):
    base, _ = world
    b = dict(base)
    b["unlock_ahead_ratio"] = np.zeros((b["T"], b["N"]))
    b["unlock_ahead_ratio"][100, 3] = 6.0
    added = PS.add_layers(b)
    assert "avoid_e8_unlock" in added and "regime_ma60" in added and "avoid_e13_block" not in added
    assert b["avoid_e8_unlock"][100, 3] and b["avoid_e8_unlock"].sum() == 1


def test_cli(world, tmp_path):
    import param_study as CLI
    base, s = world
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"grid": {"K": [5, 8]}, "fixed": {"H": 20}}), encoding="utf-8")
    out = tmp_path / "out"
    rc = CLI.main(["--family", FAMILY, "--start-order", ORDER, "--spec", str(spec), "--score", "feature:rev_1",
                   "--n-random", "2", "--out", str(out)], loader=lambda f: dict(base),
                  trials_path=str(tmp_path / "t.jsonl"), forward_path=str(tmp_path / "fs.json"))
    assert rc == 0 and (out / "REPORT.md").exists() and (out / "result.json").exists()
    with pytest.raises(SystemExit, match="前推"):
        CLI.main(["--family", "A1016", "--start-order", ORDER, "--spec", str(spec), "--score", "feature:rev_1"],
                 loader=lambda f: pytest.fail("不应读数据"))
