# -*- coding: utf-8 -*-
"""R1 研究流水线（vinf/alpha/research_pipeline.py + scripts/research_run.py），全部用合成数据：
完整跑通并找回植入信号；integrity 不过就停、不算收益；W2 无幸存就停；守卫（family、开工令、设计期、预算）
在任何计算之前生效；试验逐次登记且总数与事先计划一致；报告和 JSON 格式。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import research_pipeline as P  # noqa: E402
from vinf.alpha import trials  # noqa: E402
from vinf.alpha.registry import Feature  # noqa: E402

FAMILY = "synthetic_test"
ORDER = "REVIEW_999"


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=980, N=300, seed=17, ext=False)          # 20200102..20231004
    rng = np.random.default_rng(1717)
    noise = [rng.standard_normal(s.shape) for _ in range(2)]
    return base, s, noise


def _feat(name, arr, sign=0):
    return Feature(name, "price_volume", "合成测试", ("chfq",), 0,
                   lambda v, a=arr: a[: v["T"]], sign)


def _leaky(name="leaky_next_ret"):
    def fn(v):
        c = v["chfq"]
        out = np.full(c.shape, np.nan)
        out[:-1] = c[1:] / c[:-1] - 1                              # 用到 t+1 的价格：未来函数
        return out
    return Feature(name, "price_volume", "故意的未来函数", ("chfq",), 0, fn, 1)


def _records(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


@pytest.fixture(scope="module")
def complete(world, tmp_path_factory):
    base, s, noise = world
    tp = tmp_path_factory.mktemp("rr") / "trials.jsonl"
    feats = {"planted": _feat("planted", s, 1), "noise_a": _feat("noise_a", noise[0]),
             "noise_b": _feat("noise_b", noise[1], -1)}
    res = P.run(base, feats, family=FAMILY, start_order=ORDER, trials_path=str(tp), n_points=3)
    return res, tp, feats


def test_complete_run_recovers_planted_signal(complete):
    res, _, _ = complete
    assert res["status"] == "complete"
    assert all(v["ok"] for v in res["integrity"].values())
    assert res["w2"]["status"]["planted"] == "keep"
    assert res["w2"]["status"]["noise_a"] != "keep" and res["w2"]["status"]["noise_b"] != "keep"
    assert res["w3"]["keep"] == ["planted"]
    assert res["w3"]["oos_ic"]["ic_mean"] > 0.05
    assert all(b["test"] >= P.FIRST_TEST for b in res["w3"]["blocks"])
    assert 0.0 <= res["pbo"]["pbo"] <= 1.0 and res["pbo"]["n_periods"] >= 2 * P.PBO_BLOCKS
    assert set(res["pbo"]["configs"]) == {"equal_weight", *(f"ridge_{a:g}" for a in P.M.RIDGE_ALPHAS)}
    # 只有 1 个特征进入 W3：5 个候选配置的排名完全相同，PBO 被标记为无信息
    assert res["pbo"]["detail"]["degenerate"] is True
    assert 0.0 <= res["dsr"]["dsr"] <= 1.0
    assert set(res["gates"]) == {"pbo_ok", "dsr_ok"}


def test_every_step_registers_trials_and_total_matches_plan(complete):
    res, tp, feats = complete
    rec = _records(tp)
    assert all(r["params"]["family"] == FAMILY for r in rec)
    studies = [r["study"] for r in rec]
    assert studies.count("research_run_W2") == 1 and studies.count("walk_forward") == 2 + len(P.M.RIDGE_ALPHAS)
    total = sum(r["params"]["n_configs"] for r in rec)
    # 只有 1 个特征进入 W3，所以实际登记数 = 计划上限（按全部特征都进 W3 估算）里 W2 部分照计
    assert total == P.planned_configs(len(feats))
    assert res["dsr"]["n_trials"] == trials.family_total(str(tp), FAMILY) == total
    assert next(r for r in rec if r["study"] == "research_run_W2")["params"]["start_order"] == ORDER


def test_w2_window_does_not_see_test_segment(world, tmp_path):
    """把 W3 测试段（以及标签会伸进去的几天）的价格全改掉，W2 的结果一字不变。"""
    base, s, noise = world
    feats = {"planted": _feat("planted", s, 1), "noise_a": _feat("noise_a", noise[0])}
    d = base["dates"]
    k = next(i for i, x in enumerate(d) if x > P.SCREEN_END)
    b2 = dict(base)
    for key in ("ohfq", "chfq"):
        g = b2[key].copy()
        g[k:] *= np.exp(np.random.default_rng(3).normal(0, 0.2, g[k:].shape))
        b2[key] = g
    from vinf.alpha import evaluate as E
    U, U2 = E.default_universe(base), E.default_universe(b2)
    r1 = E.evaluate_feature("planted", s, base, U, sign_prior=1, end=P.SCREEN_END)
    r2 = E.evaluate_feature("planted", s, b2, U2, sign_prior=1, end=P.SCREEN_END)
    assert r1["decay"][10]["ic_mean"] == r2["decay"][10]["ic_mean"]
    assert r1["decay"][10]["t_nw"] == r2["decay"][10]["t_nw"]


def test_report_and_json(complete, tmp_path):
    res, _, _ = complete
    md, js = P.write_outputs(res, str(tmp_path / "out"))
    with open(md, encoding="utf-8") as fh:
        text = fh.read()
    for k in ("## 1 integrity", "## 2 W2 淘汰", "## 3 W3 滚动组合", "## 4 PBO", "## 5 DSR", "## 6 门槛核对",
              "不构成显著性结论", ORDER, FAMILY):
        assert k in text
    assert "统计显著" not in text
    assert "没有信息量" in text
    with open(js, encoding="utf-8") as fh:
        j = json.loads(fh.read(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert j["status"] == "complete" and j["start_order"] == ORDER


def test_integrity_failure_stops_before_any_return(world, tmp_path, monkeypatch):
    base, s, _ = world
    tp = tmp_path / "trials.jsonl"
    called = []
    monkeypatch.setattr(P.E, "forward_returns", lambda *a, **k: called.append(1))
    res = P.run(base, {"planted": _feat("planted", s, 1), "leaky": _leaky()}, family=FAMILY,
                start_order=ORDER, trials_path=str(tp), n_points=3)
    assert res["status"] == "integrity_failed" and not res["integrity"]["leaky"]["ok"]
    assert "w2" not in res and not called and not tp.exists()
    assert "未计算任何收益" in P.to_markdown(res)


def test_no_survivors_stops_after_w2(world, tmp_path):
    base, _, noise = world
    tp = tmp_path / "trials.jsonl"
    res = P.run(base, {"noise_a": _feat("noise_a", noise[0]), "noise_b": _feat("noise_b", noise[1])},
                family=FAMILY, start_order=ORDER, trials_path=str(tp), n_points=2)
    assert res["status"] == "no_survivors" and "w3" not in res
    assert [r["study"] for r in _records(tp)] == ["research_run_W2"]


def test_guards_fire_before_any_computation(world, tmp_path, monkeypatch):
    base, s, _ = world
    feats = {"planted": _feat("planted", s, 1)}
    tp = tmp_path / "trials.jsonl"
    monkeypatch.setattr(P.truncation, "check_all", lambda *a, **k: pytest.fail("不应开始计算"))
    with pytest.raises(ValueError, match="family"):
        P.run(base, feats, family="", start_order=ORDER, trials_path=str(tp))
    for bad in ("", "REVIEW_1xx", "review_106", "106"):
        with pytest.raises(ValueError, match="开工令"):
            P.run(base, feats, family=FAMILY, start_order=bad, trials_path=str(tp))
    long_base, s2 = make_base(T=1100, N=40, seed=2, ext=False)      # 越过 20231229
    with pytest.raises(PermissionError, match="设计期"):
        P.run(long_base, {"p": _feat("p", s2, 1)}, family=FAMILY, start_order=ORDER,
              trials_path=str(tp))
    # 本周预算只剩不到计划数 → 直接报错
    from vinf.timeutil import now_cn
    ts = now_cn().strftime("%F %T")
    tp.write_text(json.dumps({"ts": ts, "study": "x", "factor": "x", "source": "research",
                              "params": {"family": FAMILY, "n_configs": 45}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="预算"):
        P.run(base, feats, family=FAMILY, start_order=ORDER, trials_path=str(tp))
    assert len(_records(tp)) == 1                                     # 什么也没多登记


def test_cli_requires_family_and_start_order(world, tmp_path):
    import research_run as RR
    for argv in (["--start-order", ORDER], ["--family", FAMILY], []):
        with pytest.raises(SystemExit) as e:
            RR.main(argv, loader=lambda f: pytest.fail("不应读数据"))
        assert e.value.code == 2
    with pytest.raises(SystemExit, match="开工令"):
        RR.main(["--family", FAMILY, "--start-order", "REVIEW_x"],
                loader=lambda f: pytest.fail("不应读数据"))
    with pytest.raises(SystemExit, match="未登记"):
        RR.main(["--family", FAMILY, "--start-order", ORDER, "--features", "no_such_feature"],
                loader=lambda f: pytest.fail("不应读数据"))


def test_cli_end_to_end_on_synthetic_loader(world, tmp_path):
    import research_run as RR
    base, _, _ = world
    out = tmp_path / "run"
    seen = []
    rc = RR.main(["--family", FAMILY, "--start-order", ORDER, "--features", "rev_1,vol_20",
                  "--out", str(out)], loader=lambda f: (seen.append(f), base)[1],
                 trials_path=str(tmp_path / "trials.jsonl"))
    assert seen == [FAMILY] and rc in (0, 1)
    assert (out / "REPORT.md").exists() and (out / "result.json").exists()
