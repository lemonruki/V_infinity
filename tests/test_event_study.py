# -*- coding: utf-8 -*-
"""C4 事件研究框架：植入已知效应能找回、安慰剂不显著；对照组口径；入场不可行剔除；
退市记 −1；封存线；按日期聚类的 t；试验登记；报告。"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402
from synth_base import make_synth_base  # noqa: E402

from vinf.alpha import event_study as ES  # noqa: E402
from vinf.alpha.evaluate import default_universe  # noqa: E402

FAMILY = "c4_test"


@pytest.fixture(scope="module")
def world():
    base, _ = make_base(T=700, N=300, seed=12, ext=False)
    rng = np.random.default_rng(12)
    industry = rng.integers(0, 3, base["N"])
    return base, industry


def _events(base, n, seed, lo=60, hi=600):
    rng = np.random.default_rng(seed)
    U = default_universe(base)
    rows = []
    while len(rows) < n:
        t, j = int(rng.integers(lo, hi)), int(rng.integers(0, base["N"]))
        if U[t, j]:
            rows.append((base["codes"][j], base["dates"][t - 1]))   # 公告日 = t 的前一个交易日 → td = t
    return pd.DataFrame(rows, columns=["code", "ann_date"])


def _plant(base, events, per_day=0.003, days=10):
    b = dict(base)
    o = b["ohfq"].copy()
    j, td = ES.align_events(b["dates"], b["codes"], events)
    for jj, t in zip(j, td):
        entry = t + 1
        for k in range(1, b["T"] - entry):
            o[entry + k, jj] *= 1 + per_day * min(k, days)       # 入场后累计多涨 per_day×min(k, days)
    b["ohfq"] = o
    return b


def test_planted_effect_recovered(world, tmp_path):
    base, ind = world
    ev = _events(base, 160, seed=1)
    b = _plant(base, ev)
    res = ES.event_study(b, ev, family=FAMILY, industry=ind, _trials_path=str(tmp_path / "t.jsonl"))
    c10, c1 = res["curve"][10], res["curve"][1]
    assert res["n_used"] > 100
    assert c10["mean"] == pytest.approx(0.03, abs=0.01) and c10["t"] > 3
    assert c1["mean"] == pytest.approx(0.003, abs=0.004)
    assert abs(res["curve"][-5]["mean"]) < 0.01                  # 事件前没有植入走势
    assert res["control"] == "industry+size"


def test_placebo_not_significant(world, tmp_path):
    base, ind = world
    res = ES.event_study(base, _events(base, 160, seed=2), family=FAMILY, industry=ind,
                         _trials_path=str(tmp_path / "t.jsonl"))
    assert abs(res["curve"][10]["t"]) < 3


def test_alignment_next_trading_day():
    dates = ["20200102", "20200103", "20200106", "20200107"]
    ev = pd.DataFrame({"code": ["000001", "000001", "000002"],
                       "ann_date": ["20200103", "20200104", "20200105"]})   # 周五盘后 / 周六 / 周日
    j, td = ES.align_events(dates, ["000001", "000002"], ev)
    assert list(j) == [0, 0, 1] and list(td) == [2, 2, 2]                   # 都是下周一


def test_controls_same_industry_and_size_bucket_excluding_event_stocks(world, tmp_path):
    base, ind = world
    U = default_universe(base)
    t = 300
    js = np.flatnonzero(U[t])
    j0, j1 = int(js[0]), int(js[1])
    ev = pd.DataFrame({"code": [base["codes"][j0], base["codes"][j1]],
                       "ann_date": [base["dates"][t - 1]] * 2})
    res = ES.event_study(base, ev, family=FAMILY, industry=ind, min_controls=1,
                         _trials_path=str(tmp_path / "t.jsonl"))
    bucket = ES._size_bucket(base["total_mv"][t], U[t], 5)
    tr, lu, dl = base["traded"][t + 1], base["limit_up_open"][t + 1], base["delist"][t + 1]
    for j in (j0, j1):
        if not (tr[j] and not lu[j] and not dl[j]):
            continue
        exp = (U[t] & (ind == ind[j]) & (bucket == bucket[j]) & tr & ~lu & ~dl)
        exp[[j0, j1]] = False                                       # 事件股互相不当对照
        got = res["events"].set_index("j").loc[j, "n_controls"]
        assert got == exp.sum()


def test_entry_infeasible_dropped(tmp_path):
    base, _ = make_synth_base(T=400, N=80, seed=3)
    ts, js = np.where(base["limit_up_open"][2:])
    assert len(ts)
    t, j = int(ts[0]) + 2, int(js[0])                               # 第 t 行开盘涨停
    ev = pd.DataFrame({"code": [base["codes"][j]], "ann_date": [base["dates"][t - 2]]})
    res = ES.event_study(base, ev, family=FAMILY, _trials_path=str(tmp_path / "t.jsonl"))
    assert res["drops"]["entry_infeasible"] == 1 and res["n_used"] == 0
    assert res["control"] == "size_only"


def test_delisting_in_window_counts_as_minus_one(tmp_path):
    base, truth = make_synth_base(T=600, N=120, seed=5)
    for j in truth["delisted"]:
        k = int(truth["delist_t"][j])
        entry = k - 3
        if entry < 30 or not base["traded"][entry, j] or base["limit_up_open"][entry, j]:
            continue
        ev = pd.DataFrame({"code": [base["codes"][j]], "ann_date": [base["dates"][entry - 2]]})
        res = ES.event_study(base, ev, family=FAMILY, min_controls=1, horizons=(1, 5),
                             _trials_path=str(tmp_path / "t.jsonl"))
        if res["n_used"]:
            assert res["curve"][5]["mean"] < -0.8                   # −1 减去对照组的小幅收益
            return
    pytest.skip("合成数据里没有合适的退市样本")


def test_seal_line_masks_and_drops(tmp_path):
    base, _ = make_base(T=1100, N=60, seed=7, ext=False)
    d = base["dates"]
    s = d.index(max(x for x in d if x <= ES.SEAL3_TO))
    U = default_universe(base)
    j = int(np.flatnonzero(U[s - 3] & U[s + 5])[0])
    ev = pd.DataFrame({"code": [base["codes"][j]] * 2,
                       "ann_date": [d[s - 4], d[s + 3]]})           # 一个在封存线前 3 天，一个在线后
    res = ES.event_study(base, ev, family=FAMILY, min_controls=1, horizons=(1, 10),
                         _trials_path=str(tmp_path / "t.jsonl"))
    assert res["drops"]["sealed"] == 1
    e = res["events"].iloc[0]
    assert np.isfinite(e[1]) and np.isnan(e[10])                    # 出场日越线 → 缺失


def test_guards(world):
    base, _ = world
    ev = _events(base, 3, seed=9)
    with pytest.raises(ValueError, match="family"):
        ES.event_study(base, ev, family="")
    with pytest.raises(PermissionError, match="封存线"):
        ES.event_study(base, ev, family=FAMILY, seal_to="20241231")


def test_date_clustering_stats():
    df = pd.DataFrame({"td": [10, 10, 20, 30], 5: [0.02, 0.04, 0.01, 0.03]})
    s = ES._stats(df, 5, 100, 5)
    by = np.array([0.03, 0.01, 0.03])
    assert s["n_dates"] == 3 and s["n_events"] == 4
    assert s["t_date"] == pytest.approx(by.mean() / (by.std(ddof=1) / np.sqrt(3)))
    assert s["mean"] == pytest.approx(0.025)
    assert abs(s["t"]) <= abs(s["t_date"]) + 1e-12


def test_trials_registered_and_report(world, tmp_path):
    base, ind = world
    p = tmp_path / "t.jsonl"
    res = ES.event_study(base, _events(base, 40, seed=4), family=FAMILY, name="E_test",
                         industry=ind, _trials_path=str(p))
    rec = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert rec[-1]["params"]["family"] == FAMILY and rec[-1]["factor"] == "E_test"
    md = ES.to_markdown(res)
    assert "CAR 曲线" in md and "按年份" in md and "不构成显著性结论" in md
