# -*- coding: utf-8 -*-
"""只做 W2 的流水线（SO-20261012-01，合成数据）：开工令新格式；预算授权；先逐个特征登记试验再计算；
sign_prior = 0 的方向写进 frozen_signs 但不另记试验（本机冻结的特征跳过）；PBO、DSR 只在 W2 窗口、N 事先固定；
任何特征出错就停、不重跑不另记；报告措辞只用淘汰 / 存活。"""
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

FAMILY = "synthetic_w2"
ORDER = "SO-20261012-99"


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=980, N=250, seed=29, ext=False)
    rng = np.random.default_rng(2929)
    noise = [rng.standard_normal(s.shape).astype(np.float32) for _ in range(3)]
    return base, s, noise


def _feat(name, arr, sign=0):
    return Feature(name, "price_volume", "合成测试", ("chfq",), 0, lambda v, a=arr: a[: v["T"]], sign)


def _feats(world):
    base, s, noise = world
    return {"planted": _feat("planted", s, 1), "planted_neg": _feat("planted_neg", -s, 0),
            "noise_a": _feat("noise_a", noise[0], -1), "noise_b": _feat("noise_b", noise[1], 0),
            "noise_c": _feat("noise_c", noise[2], 0)}


def _records(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


@pytest.fixture(scope="module")
def done(world, tmp_path_factory):
    base = world[0]
    d = tmp_path_factory.mktemp("w2")
    tp, fp = d / "trials.jsonl", d / "frozen.json"
    trials.register("regime_calibrate", "regime_test", "r", {}, "20200102", "20211231", {}, _fallback_path=str(tp))
    res = P.run_w2(base, _feats(world), family=FAMILY, start_order=ORDER, trials_path=str(tp), budget=6,
                   budget_auth="AUTH:TEST", prereg="abc1234", dsr_n=5, frozen_path=str(fp),
                   freeze_skip=("noise_c",), n_points=3)
    return res, tp, fp


def test_start_order_formats():
    assert P.check_start_order("SO-20261012-01") == "SO-20261012-01"
    assert P.check_start_order("REVIEW_106") == "REVIEW_106"
    for bad in ("SO-2026101-01", "SO-20261012-1", "so-20261012-01", "REVIEW_1", ""):
        with pytest.raises(ValueError, match="开工令"):
            P.check_start_order(bad)


def test_one_trial_per_feature_in_order_and_budget_counts_all_families(done):
    res, tp, _ = done
    assert res["status"] == "w2_complete" and res["trials_registered"] == 5
    recs = _records(tp)
    w2 = [r for r in recs if r["study"] == "W2"]
    assert len(recs) == 6 and len(w2) == 5                                   # 1 条别的家族 + 每个特征 1 条
    assert [r["factor"] for r in w2] == list(res["features"])
    assert all(r["params"]["n_configs"] == 1 and r["params"]["family"] == FAMILY and
               r["params"]["budget_auth"] == "AUTH:TEST" and r["params"]["prereg"] == "abc1234" and
               r["range"] == [res["window"][0], P.SCREEN_END] for r in w2)
    assert res["budget"] == {"weekly": 6, "auth": "AUTH:TEST", "used_before": 1, "planned": 5}


def test_budget_needs_authorization_and_is_enforced(world, tmp_path):
    base = world[0]
    f = _feats(world)
    with pytest.raises(PermissionError, match="授权"):
        P.run_w2(base, f, family=FAMILY, start_order=ORDER, trials_path=str(tmp_path / "t"), budget=59)
    tp = tmp_path / "t2"
    trials.register("x", "other", "r", {}, "20200102", "20211231", {}, _fallback_path=str(tp))
    with pytest.raises(RuntimeError, match="预算不足"):                          # 1 + 5 > 5
        P.run_w2(base, f, family=FAMILY, start_order=ORDER, trials_path=str(tp), budget=5, budget_auth="A")
    assert len(_records(tp)) == 1
    with pytest.raises(ValueError, match="trials_path"):
        P.run_w2(base, f, family=FAMILY, start_order=ORDER, trials_path=None)


def test_sign_zero_frozen_without_extra_trials_and_skip_list(done):
    res, tp, fp = done
    fz = json.loads(fp.read_text(encoding="utf-8"))
    assert set(fz) == {"planted_neg", "noise_b"}                           # noise_c 在跳过清单里
    assert fz["planted_neg"]["sign"] == -1 and "W2 试验" in fz["planted_neg"]["trial"]
    assert not [r for r in _records(tp) if r["study"] == "sign_freeze"]    # 不另记试验
    w = res["w2"]
    assert w["frozen_signs"]["noise_c"]["written"] is False and w["direction"]["planted_neg"] == -1
    assert w["direction"]["planted"] == 1 and w["direction"]["noise_a"] == -1


def test_elimination_pbo_dsr_on_w2_window_only(done, world):
    res, _, _ = done
    n_screen = sum(1 for d in world[0]["dates"] if d <= P.SCREEN_END)
    w = res["w2"]
    assert w["status"]["planted"] == "keep" and "planted" in w["survivors"]
    assert set(w["survivors"]) | set(w["eliminated"]) == set(res["features"])
    assert all(r["window_end"] == P.SCREEN_END for r in w["reports"])
    assert np.isfinite(res["pbo"]["pbo"]) and res["pbo"]["n_configs"] == 5
    assert 0 < res["pbo"]["n_periods"] <= n_screen
    assert res["dsr"]["n_trials"] == 5 and res["dsr"]["best"] in ("planted", "planted_neg")
    assert all(np.isfinite(v["dsr"]) for v in w["ls"].values())


def test_feature_error_stops_without_rerun_or_new_trials(world, tmp_path, monkeypatch):
    base = world[0]
    tp = tmp_path / "t.jsonl"
    real = P.E.evaluate_feature
    seen = []

    def boom(name, *a, **k):
        seen.append(name)
        if name == "noise_a":
            raise FloatingPointError("合成的计算错误")
        return real(name, *a, **k)
    monkeypatch.setattr(P.E, "evaluate_feature", boom)
    res = P.run_w2(base, _feats(world), family=FAMILY, start_order=ORDER, trials_path=str(tp), budget=50,
                   frozen_path=str(tmp_path / "f.json"), n_points=2)
    assert res["status"] == "error" and "noise_a" in res["stopped_at"] and "合成的计算错误" in res["error"]
    assert seen == ["planted", "planted_neg", "noise_a"]                   # 出错即停，不再往下算、不重跑
    assert len(_records(tp)) == 5                                          # 事先登记的 5 条，没有另记
    assert "合成的计算错误" in P.w2_markdown(res)


def test_integrity_failure_registers_nothing(world, tmp_path):
    base, s, _ = world

    def fn(v):
        c = v["chfq"]
        out = np.full(c.shape, np.nan)
        out[:-1] = c[1:] / c[:-1] - 1
        return out
    leaky = Feature("leaky", "price_volume", "未来函数", ("chfq",), 0, fn, 1)
    tp = tmp_path / "t.jsonl"
    res = P.run_w2(base, {"planted": _feat("planted", s, 1), "leaky": leaky}, family=FAMILY,
                   start_order=ORDER, trials_path=str(tp), n_points=3)
    assert res["status"] == "integrity_failed" and not tp.exists()


def test_report_wording(done):
    md = P.w2_markdown(done[0], {})
    assert "淘汰" in md and "存活" in md and "abc1234" in md
    assert "有效" not in md and "显著" not in md


def test_cli_stage_w2(world, tmp_path):
    import research_run as RR
    base = world[0]
    tp = tmp_path / "t.jsonl"
    with pytest.raises(SystemExit, match="prereg"):
        RR.main(["--family", FAMILY, "--start-order", ORDER, "--stage", "w2", "--features", "rev_1"],
                loader=lambda fam: base, trials_path=str(tp))
    rc = RR.main(["--family", FAMILY, "--start-order", ORDER, "--stage", "w2", "--features", "rev_1,vol_20",
                  "--prereg", "abc1234", "--out", str(tmp_path / "o")], loader=lambda fam: base,
                 trials_path=str(tp))
    assert rc == 0 and (tmp_path / "o" / "W2_REPORT.md").exists()
    assert len([r for r in _records(tp) if r["study"] == "W2"]) == 2


def test_snapshot_without_pre_close_still_loads(world, tmp_path, capsys):
    """导出代码 65ddaff 的快照 daily 没有 pre_close 列：研究加载照常（不补 pre_close 网格），并提示；有这一列时照常补。"""
    import sqlite3
    import research_run as RR
    from synth_base import make_synth_base
    from synth_tables import load_into, make_synth_tables
    b, truth = make_synth_base(T=260, N=40, seed=3)
    t = make_synth_tables(b, seed=3, truth=truth)
    for drop in (True, False):
        tables = dict(t, daily=t["daily"].drop(columns=["pre_close"])) if drop else t
        con = load_into(sqlite3.connect(":memory:"), tables)
        try:
            base = RR.add_pit_grids(dict(b), con, "synthetic_test")
        finally:
            con.close()
        assert ("pre_close" in base) is (not drop)
        assert "raw_high" in base
    assert "gap_skip 不可用" in capsys.readouterr().out
