# -*- coding: utf-8 -*-
"""W3（第三阶段）：季度块、purge、方向、判定、试验上限与登记、只用 2022–2023 的标签（合成数据）。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import trials, w3  # noqa: E402


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=1060, N=300, seed=41, ext=False)        # 工作日历，截到 20231229
    d = base["dates"]
    k = sum(1 for x in d if x <= w3.LAST_TEST)
    base = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for key, v in base.items()}
    base["dates"], base["T"] = list(d[:k]), k
    noise = np.random.default_rng(9999).normal(size=(k, base["N"]))
    return base, s[:k], noise


def test_quarters(world):
    base = world[0]
    q = w3.quarters(base["dates"])
    assert q[0][0] == "2022Q1" and base["dates"][q[0][1]] >= w3.FIRST_TEST
    assert all(q[i][2] == q[i + 1][1] for i in range(len(q) - 1))
    assert all(lab[:4] in ("2022", "2023") for lab, _, _ in q)


def test_run_w3_verdicts_direction_and_trials(world, tmp_path):
    base, s, noise = world
    p = str(tmp_path / "t.jsonl")
    out = w3.run_w3(base, {"sig": (s, 1), "sig_wrong": (s, -1), "noise": (noise, 1)}, trials_path=p, prereg="abc")
    f = out["features"]
    assert f["sig"]["verdict"] == "存活" and f["sig"]["t_cons"] >= w3.T_MIN
    assert f["sig_wrong"]["verdict"] == "淘汰" and f["noise"]["verdict"] == "淘汰"
    assert f["sig"]["ic_mean"] == pytest.approx(-f["sig_wrong"]["ic_mean"])
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert len(recs) == 3 and {r["params"]["family"] for r in recs} == {"w3_rolling_2022_2023"}
    assert out["dsr_n"] == 3 and all(np.isfinite(r["dsr"]) for r in f.values())
    md = w3.to_markdown(out)
    assert "存活" in md and "淘汰" in md and "显著" not in md and "有效" not in md


def test_only_test_window_labels_used(world, tmp_path):
    """改动 2022 年以前的价格（只影响训练段与 W2 窗口），测试段统计不变；季度块训练段有 purge。"""
    base, s, _ = world
    o = base["ohfq"].copy()
    d = np.asarray(base["dates"])
    k = int(np.searchsorted(d, w3.FIRST_TEST))
    o[: k - w3.H - 2] *= np.exp(np.random.default_rng(1).normal(0, 0.2, o[: k - w3.H - 2].shape))
    b2 = dict(base, ohfq=o)
    a = w3.run_w3(base, {"sig": (s, 1)}, trials_path=str(tmp_path / "a"))["features"]["sig"]
    b = w3.run_w3(b2, {"sig": (s, 1)}, trials_path=str(tmp_path / "b"))["features"]["sig"]
    assert a["ic_mean"] == pytest.approx(b["ic_mean"]) and a["t_cons"] == pytest.approx(b["t_cons"])
    assert [q["ic_mean"] for q in a["quarters"]] == pytest.approx([q["ic_mean"] for q in b["quarters"]], nan_ok=True)


def test_window_guards_and_cap(world, tmp_path):
    base, s, _ = world
    p = str(tmp_path / "t.jsonl")
    for _ in range(29):
        trials.register("w3", "w3_rolling_2022_2023", "x", {}, "a", "b", {}, _fallback_path=p)
    with pytest.raises(RuntimeError, match="上限 30"):
        w3.run_w3(base, {"a": (s, 1), "b": (s, 1)}, trials_path=p)
    late = dict(base, dates=list(base["dates"][:-1]) + ["20240102"])
    with pytest.raises(PermissionError):
        w3.run_w3(late, {"a": (s, 1)}, trials_path=str(tmp_path / "x"))


def test_verdict_rules():
    q = lambda n: [{"ic_mean": 0.01}] * n + [{"ic_mean": -0.01}] * (8 - n)     # noqa: E731
    assert w3.verdict({"t_cons": 2.0, "n_days": 400, "pos_quarters": 5, "quarters": q(5)}) == ("存活", "keep")
    assert w3.verdict({"t_cons": 2.0, "n_days": 400, "pos_quarters": 4, "quarters": q(4)}) == ("淘汰", "unstable_quarters")
    assert w3.verdict({"t_cons": 1.4, "n_days": 400, "pos_quarters": 8, "quarters": q(8)}) == ("淘汰", "weak_t")
    assert w3.verdict({"t_cons": np.nan, "n_days": 0, "pos_quarters": 0, "quarters": []})[0] == "无法评估"


def test_subjects_match_prereg():
    import vinf.alpha.features_basic, vinf.alpha.features_daily  # noqa: F401,E401
    assert len(w3.SUBJECTS) == 22 and "lu_seal_5" not in w3.SUBJECTS
    assert w3.SUBJECTS["lu_seal_5_neg"] == ("lu_seal_5", -1) and w3.SUBJECTS["top10_conc_chg"][1] == 1
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "W3_PREREG.md"),
              encoding="utf-8") as fh:
        prereg = fh.read()
    for n, (_, d) in w3.SUBJECTS.items():
        assert f"| {n} | {'+1' if d > 0 else '−1'} |" in prereg, n


def test_longrun_summary(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import longrun_summary as LS
    w2e = {"features": {"e6_fcst_upgrade_60": {"verdict": "淘汰", "reason": "weak"}}}
    w3j = {"features": {"mom_20": {"verdict": "存活", "reason": "keep"}}, "events": {}}
    for k, v in (("w2e", w2e), ("w3", w3j)):
        (tmp_path / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "s.md"
    assert LS.main(["--trials", str(tmp_path / "t.jsonl"), "--w2e", str(tmp_path / "w2e.json"),
                    "--w3", str(tmp_path / "w3.json"), "--out", str(out)]) == 0
    md = out.read_text(encoding="utf-8")
    assert "| mom_20 | 存活 | — | 存活（keep） |" in md and "淘汰（weak）" in md and "| 合计 | — | 700 | 0 |" in md
    assert "显著" not in md and "有效" not in md


def test_longrun_summary_bench_filter(tmp_path):
    """--bench 过滤（D-SO2-7，D-SO2-8 已撤回、不启用）：只减少候选；不给 --bench 时候选不变。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import longrun_summary as LS
    combo = {"candidates": ["a", "b", "c"], "best": "a"}
    bench = {"candidates": {"a": {"send_to_holdout": True}, "b": {"send_to_holdout": True},
                            "c": {"send_to_holdout": False}, "d": {"send_to_holdout": True}}}
    for k, v in (("combo", combo), ("bench", bench)):
        (tmp_path / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "s.md"
    assert LS.main(["--trials", str(tmp_path / "t.jsonl"), "--combo", str(tmp_path / "combo.json"),
                    "--bench", str(tmp_path / "bench.json"), "--out", str(out)]) == 0
    md = out.read_text(encoding="utf-8")
    assert "未超过同期主板等权基准的候选）：a, b\n" in md
    assert LS.main(["--trials", str(tmp_path / "t.jsonl"), "--combo", str(tmp_path / "combo.json"), "--out", str(out)]) == 0
    assert "（只在本机由 Zcode 检验）：a, b, c\n" in out.read_text(encoding="utf-8")
