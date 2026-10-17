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


# ---------- SO-20261012-02 第一阶段：市值 + 动量匹配、双向聚类稳健 t、开工令口径入口 ----------

def test_controls_same_size_and_momentum_bucket(world, tmp_path):
    base, ind = world
    U = default_universe(base)
    t = 300
    js = np.flatnonzero(U[t])
    j0, j1 = int(js[2]), int(js[5])
    ev = pd.DataFrame({"code": [base["codes"][j0], base["codes"][j1]], "ann_date": [base["dates"][t - 1]] * 2})
    res = ES.event_study(base, ev, family=FAMILY, industry=ind, min_controls=1, size_buckets=3, mom_buckets=3,
                         mom_window=20, _trials_path=str(tmp_path / "t.jsonl"))
    c = base["chfq"]
    mom = c[t] / c[t - 20] - 1                                     # 只用 td 及以前
    sb, mb = ES._size_bucket(base["total_mv"][t], U[t], 3), ES._size_bucket(mom, U[t], 3)
    tr, lu, dl = base["traded"][t + 1], base["limit_up_open"][t + 1], base["delist"][t + 1]
    assert res["control"] == "industry+size+momentum"
    for j in (j0, j1):
        if not (tr[j] and not lu[j] and not dl[j]):
            continue
        exp = U[t] & (ind == ind[j]) & (sb == sb[j]) & (mb == mb[j]) & tr & ~lu & ~dl
        exp[[j0, j1]] = False
        assert res["events"].set_index("j").loc[j, "n_controls"] == exp.sum()


def test_momentum_matching_removes_spurious_car(tmp_path):
    """事件股都是近期强势股、收益有动量延续：只按市值对照会测出假的 CAR，加动量匹配后接近 0。"""
    base, _ = make_base(T=700, N=300, seed=21, ext=False)
    b = dict(base)
    o = b["ohfq"].copy()
    c = b["chfq"]
    T = b["T"]
    mom = np.full_like(c, np.nan)
    mom[20:] = c[20:] / c[:-20] - 1
    U = default_universe(b)
    for t in range(21, T - 1):                                     # 动量延续：强势股次日起开盘价多涨
        r = np.where(np.isfinite(mom[t]), np.clip(mom[t], -0.5, 0.5), 0.0)
        o[t + 1:] *= (1 + 0.004 * r)[None, :] ** (1.0 / 20)
    b["ohfq"] = o
    rows, rng = [], np.random.default_rng(21)
    for t in range(60, 600, 3):
        ok = U[t] & np.isfinite(mom[t])
        if ok.sum() < 50:
            continue
        top = np.flatnonzero(ok & (ES._size_bucket(mom[t], U[t], 5) == 4))     # 动量最高一档里随机取
        rows += [(b["codes"][j], b["dates"][t - 1]) for j in rng.choice(top, 2, replace=False)]
    ev = pd.DataFrame(rows, columns=["code", "ann_date"])
    plain = ES.event_study(b, ev, family=FAMILY, industry=None, size_buckets=3, _trials_path=str(tmp_path / "a"))
    matched = ES.event_study(b, ev, family=FAMILY, industry=None, size_buckets=3, mom_buckets=5,
                             _trials_path=str(tmp_path / "b"))
    assert abs(matched["curve"][20]["mean"]) < abs(plain["curve"][20]["mean"]) / 2


def test_cluster_t2_reduces_to_one_way_and_widens_with_date_shocks():
    rng = np.random.default_rng(3)
    n = 400
    g_date = rng.integers(0, 40, n)
    x = 0.01 + rng.normal(0, 0.05, n)
    # 每个事件一只股票：双向聚类 = 按日期单向聚类（股票维与交集维的贡献正好抵消）
    t2 = ES.cluster_t2(x, g_date, np.arange(n))
    e = x - x.mean()
    s = pd.Series(e).groupby(g_date).sum().to_numpy()
    G = len(s)
    va = G / (G - 1) * (s ** 2).sum() / n ** 2
    assert t2 == pytest.approx(x.mean() / np.sqrt(va))
    # 同日共同冲击：聚类 t 明显小于独立同分布的 t
    y = 0.01 + rng.normal(0, 0.02, n) + rng.normal(0, 0.05, 40)[g_date]
    t_iid = y.mean() / (y.std(ddof=1) / np.sqrt(n))
    assert abs(ES.cluster_t2(y, g_date, rng.integers(0, 100, n))) < abs(t_iid) / 1.5
    assert np.isnan(ES.cluster_t2([0.1], [1], [1]))


def test_event_ar_study_defaults_report_and_trials(world, tmp_path):
    base, ind = world
    ev = _events(base, 160, seed=7)
    b = _plant(base, ev)
    p = tmp_path / "t.jsonl"
    res = ES.event_ar_study(b, ev, family=FAMILY, name="E_ar", industry=ind, _trials_path=str(p))
    assert res["horizons"] == [1, 5, 10, 20] and res["cluster_t"] and res["mom_buckets"] == 3
    c10 = res["curve"][10]
    assert np.isfinite(c10["t_cluster"]) and abs(c10["t"]) <= abs(c10["t_cluster"]) + 1e-12
    assert c10["mean"] == pytest.approx(0.03, abs=0.012) and c10["t"] > 2
    rec = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["params"]["mom_buckets"] == 3 and rec["params"]["cluster_t"] is True
    md = ES.to_markdown(res)
    assert "t_cluster" in md and "双向聚类" in md and "不构成显著性结论" in md
    # 默认行业 = base["sw_l1"]（当前截面）→ 报告标注
    b2 = dict(b, sw_l1=np.broadcast_to(ind.astype(float), (b["T"], b["N"])).copy())
    r2 = ES.event_ar_study(b2, ev, family=FAMILY, _trials_path=str(p))
    assert r2["industry_note"] == ES.SW_NOTE and ES.SW_NOTE in ES.to_markdown(r2)


def test_events_from_grid_aligns_to_decision_row(world):
    base, _ = world
    g = np.full((base["T"], base["N"]), np.nan)
    g[0, 1] = 1.0                                                  # 第 0 行无法表示 → 丢弃
    g[50, 3], g[80, 7], g[90, 9] = 2.0, -1.5, 0.0                  # 0 不是事件
    ev = ES.events_from_grid(base, g)
    assert len(ev) == 2
    j, td = ES.align_events(base["dates"], base["codes"], ev)
    assert sorted(zip(td.tolist(), j.tolist())) == [(50, 3), (80, 7)]
