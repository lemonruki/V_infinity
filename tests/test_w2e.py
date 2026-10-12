# -*- coding: utf-8 -*-
"""W2E（第二阶段）：试验上限、事件定义、窗口、判定规则（合成数据）。"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import longrun, trials, w2e  # noqa: E402
from vinf.alpha import event_study as ES  # noqa: E402
from vinf.alpha.evaluate import default_universe  # noqa: E402


@pytest.fixture(scope="module")
def world():
    base, _ = make_base(T=560, N=300, seed=31, ext=False)       # 20200102..约 20220225
    rng = np.random.default_rng(31)
    U = default_universe(base)
    rows = []
    while len(rows) < 120:
        t, j = int(rng.integers(30, 520)), int(rng.integers(0, base["N"]))
        if U[t, j]:
            rows.append((base["codes"][j], base["dates"][t - 1]))
    e6 = pd.DataFrame(rows, columns=["code", "ann_date"])
    base = dict(base)
    base["close_lu"] = (rng.random((base["T"], base["N"])) < 0.04) & np.asarray(base["traded"], bool)   # 合成涨停偏少，加密
    seal = np.where(base["close_lu"], rng.uniform(0, 0.1, (base["T"], base["N"])), np.nan)
    return base, e6, seal


def test_stage_caps_and_total(tmp_path):
    assert sum(c for _, c in longrun.STAGES.values()) == longrun.TOTAL == 700
    p = str(tmp_path / "t.jsonl")
    for _ in range(14):
        trials.register("x", longrun.family("w2e"), "f", {}, "20200102", "20211231", {}, _fallback_path=p)
    assert longrun.check_stage(p, "w2e", 1) == 14
    with pytest.raises(RuntimeError, match="上限 15"):
        longrun.check_stage(p, "w2e", 2)
    s, tot = longrun.ledger_summary(p)
    assert s["w2e"]["used"] == 14 and tot == 14


def test_run_w2e_window_trials_and_verdicts(world, tmp_path):
    base, e6, seal = world
    p = str(tmp_path / "t.jsonl")
    out = w2e.run_w2e(base, trials_path=p, e6_events=e6, e10_seal=seal)
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert len(recs) == 2 and all(r["params"]["family"] == "w2e_events_2020_2021" for r in recs)
    assert {r["factor"] for r in recs} == set(w2e.FEATURES)
    for name, x in out["features"].items():
        r = x["result"]
        assert x["verdict"] in ("淘汰", "存活", "无法评估")
        ev = r["events"]
        assert len(ev) == 0 or ev["date"].max() <= "20211231"           # 决策日在窗口内
        assert r["seal_to"] == "20211231" and r["horizons"] == [1, 5, 10, 20]
    assert out["features"]["e10_seal_ratio"]["result"]["control"] == "size_only"
    assert out["features"]["e6_fcst_upgrade_60"]["result"]["control"] == "size_only+momentum"
    md = w2e.to_markdown(out)
    assert "淘汰" in md or "存活" in md or "无法评估" in md
    assert "显著" not in md.replace("不构成显著性结论", "") and "有效" not in md
    with pytest.raises(RuntimeError):                                      # 2 + 2 + ... 超上限即停
        for _ in range(7):
            w2e.run_w2e(base, trials_path=p, e6_events=e6, e10_seal=seal)
    assert trials.family_total(p, "w2e_events_2020_2021") <= 15


def test_e10_events_top_third_and_pool(world):
    base, _, seal = world
    ev, pool = w2e.e10_seal_events(base, seal)
    j, td = ES.align_events(base["dates"], base["codes"], ev)
    assert len(ev) and pool[td, j].all()
    for t in np.unique(td)[:20]:
        js = np.flatnonzero(pool[t])
        top = j[td == t]
        assert len(js) >= w2e.E10_MIN_PER_DAY
        assert seal[t, top].min() >= np.max(np.delete(seal[t], top)[np.isin(np.delete(np.arange(base["N"]), top), js)],
                                            initial=-np.inf) - 1e-12 or len(top) == 0


def test_verdict_rules():
    mk = lambda n, t: {"curve": {10: {"n_events": n, "t": t}}}         # noqa: E731
    assert w2e.verdict(mk(20, 3.0), 1) == ("无法评估", "few_events")
    assert w2e.verdict(mk(50, 1.2), 1) == ("淘汰", "weak")
    assert w2e.verdict(mk(50, 2.0), 1) == ("存活", "keep")
    assert w2e.verdict(mk(50, -2.0), 1) == ("存活", "sign_flip")
    assert w2e.verdict(mk(50, np.nan), 1)[0] == "无法评估"


def test_cli_writes_report(world, tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import w2e_run
    base, e6, seal = world
    out = tmp_path / "o"
    assert w2e_run.main(["--data", "snapshot:/nowhere", "--trials", str(tmp_path / "t.jsonl"), "--prereg", "abc",
                         "--out", str(out)], loader=lambda spec, fam: (base, e6, seal)) == 0
    md = (out / "W2E.md").read_text(encoding="utf-8")
    assert md.startswith("预登记：abc") and "e10_seal_ratio" in md
    js = json.loads((out / "w2e.json").read_text(encoding="utf-8"))
    assert set(js["features"]) == set(w2e.FEATURES) and "result" not in js["features"]["e6_fcst_upgrade_60"]
