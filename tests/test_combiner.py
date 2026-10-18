# -*- coding: utf-8 -*-
"""合成器（三.1）与冲突矩阵（三.0）：名单解析、参数选择规则（补充十一）、相关分组、组内组间等权、排雷层、“有益”判定、
分段曲线、E35–E38 接口默认关闭，以及描述性运行脚本（合成数据；不读任何真实数据，不登记试验）。"""
import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import combiner as C  # noqa: E402
from vinf.alpha import evaluate as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="module")
def world():
    b, s = make_base(T=700, N=160, seed=21, ext=False)
    d = b["dates"]
    k = sum(1 for x in d if x <= "20231229")
    b = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v) for key, v in b.items()}
    b["dates"], b["T"] = list(d[:k]), k
    return b, np.asarray(s, float)[:k]


# ---------------- 名单 ----------------

def test_lists_parsed_from_docs():
    sel = C.parse_selectors()
    assert len(sel) == 52 and sel[0] == ("a191_095", 15) and ("a158_MAX60", 5) in sel
    dirs = C.parse_directions()
    assert dirs["a191_095"] == 1 and all(v in (-1, 1) for v in dirs.values())
    mines = C.parse_mines()
    assert len(mines) == 58 and mines[0] == ("a158_QTLU20", 10, 20, pytest.approx(0.006))
    for n, _ in sel:                                                       # 每条都能在仓库里找到实现
        C.feature(n)


def test_feature_lookup_refuses_unknown():
    with pytest.raises(KeyError, match="移植"):
        C.feature("no_such_factor")


# ---------------- 参数选择规则（补充十一） ----------------

def test_pick_param_rule():
    grid = [5, 10, 15, 20, 30, 40, 60]
    v, why = C.pick_param(grid, [0.01, 0.05, 0.06, 0.08, 0.07, 0.06, 0.02])
    assert why["peak"] == 20 and why["flat"] == [10, 40] and why["center"] == 20 and v == 30    # 右侧衰减慢 → 偏到 30
    v, _ = C.pick_param(grid, [0.02, 0.06, 0.07, 0.08, 0.07, 0.06, 0.01])
    assert v == 15                                                          # 左侧外一档 0.02 > 右侧 0.01 → 往小偏
    v, why = C.pick_param(grid, [0.0, 0.05, 0.06, 0.08, 0.07, 0.0, 0.0])
    assert why["flat"] == [10, 30] and why["center"] == [15, 20] and v == 15 and why["slow_side"] == "不偏"   # 4 档、两侧相同 → 取小的那档
    v, why = C.pick_param([5, 10, 15, 20], [0.01, 0.05, 0.08, 0.06])
    assert why["flat"] == [10, 20] and v == 15                              # 平区间到网格边界 → 不偏
    v, why = C.pick_param([5, 10, 15, 20, 30], [0.0, 0.05, 0.08, 0.07, 0.01])
    assert why["flat"] == [10, 20] and v == 20                              # 右侧外一档 0.01 > 左侧 0.0 → 往大偏
    v, why = C.pick_param([5, 10, 15, 20, 30, 40], [0.0, 0.05, 0.07, 0.08, 0.06, 0.03])
    assert why["flat"] == [10, 30] and why["center"] == [15, 20] and v == 20     # 偶数档：取慢侧那档
    assert C.pick_param(grid, [-0.1] * 7)[0] is None and C.pick_param(grid, [np.nan] * 7)[0] is None


def test_config_records_rule_before_results():
    cfg = C.load_config()
    assert "补充十一" in cfg["param_rule"]["text"] and "不选峰值" in cfg["param_rule"]["text"]
    assert cfg["combiner"]["Ks"] == [5, 10, 20, 30] and cfg["conflict_matrix"]["K"] == 10
    assert all(not v["enabled"] for k, v in cfg["hooks"].items() if not k.startswith("_"))


# ---------------- 合成层 ----------------

def test_group_by_corr_and_composite(world):
    b, s = world
    U = E.default_universe(b)
    rng = np.random.default_rng(0)
    noise = rng.normal(size=s.shape)
    scores = {"a": s, "a2": s + 0.05 * rng.normal(size=s.shape), "b": noise, "b2": noise + 0.05 * rng.normal(size=s.shape),
              "c": rng.normal(size=s.shape)}
    names, Cm = C.rank_corr(scores, U, 300, 500)
    assert Cm[names.index("a"), names.index("a2")] > 0.9 and abs(Cm[names.index("a"), names.index("c")]) < 0.2
    groups = C.group_by_corr(names, Cm, 0.6)
    assert sorted(map(sorted, groups)) == [["a", "a2"], ["b", "b2"], ["c"]]
    comp = C.composite(scores, groups, U)
    t = 400
    import warnings
    with warnings.catch_warnings():                                         # 池外的股票全是 NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        pa = np.nanmean([C.cs_pct(scores[n], U)[t] for n in ("a", "a2")], axis=0)
        pb = np.nanmean([C.cs_pct(scores[n], U)[t] for n in ("b", "b2")], axis=0)
        want = np.nanmean([pa, pb, C.cs_pct(scores["c"], U)[t]], axis=0)
    np.testing.assert_allclose(comp[t][U[t]], want[U[t]])                   # 组内等权、组间等权
    assert np.isnan(comp[~U]).all()


def test_mine_layer_bottom_cut(world):
    b, _ = world
    U = E.default_universe(b)
    m = C.mine_layer(b, U, [("a191_046", 1, 0.05)])
    t = 400
    assert m[t].sum() == int(np.floor(U[t].sum() * 0.05)) or m[t].sum() >= 1
    assert not (m & ~U).any()


# ---------------- 三.0 冲突矩阵 ----------------

def test_conflict_cell_and_beneficial(world):
    b, s = world
    U = E.default_universe(b)
    bad = C.bottom_mask(s, U, 0.03)                                         # 合成信号最差的 3%
    cell = C.conflict_cell(b, -s, 10, bad, U, 300, 500, K=10)               # 反向选股：前 10 名里一部分落在最差的 3%
    assert cell["periods"] > 10 and 0 < cell["excluded_share"] <= 1
    assert cell["excluded_excess"] < cell["kept_excess"]
    good = {"excluded_excess": -0.02, "kept_excess": 0.01, "refill_delta": 0.0}
    assert C.beneficial([good, good])
    assert not C.beneficial([good, dict(good, refill_delta=-0.001)])        # 补足后超额下降
    assert not C.beneficial([good, dict(good, excluded_excess=0.02)])       # 有一段不成立
    assert not C.beneficial([good, dict(good, kept_excess=np.nan)])


# ---------------- 分段曲线、接口 ----------------

def test_segment_curve_monotone_on_signal(world):
    b, s = world
    U = E.default_universe(b)
    seg = C.segment_curve(b, s, 10, U, 300, 600, width=20, upto=100)
    assert [x["from"] for x in seg] == [1, 21, 41, 61, 81] and all(x["periods"] > 10 for x in seg)
    assert seg[0]["mean_excess"] > seg[-1]["mean_excess"]                    # 合成信号：头部段超额更高


def test_hooks_closed_by_default():
    cfg = C.load_config()
    assert C.check_hooks(cfg["hooks"])
    on = copy.deepcopy(cfg["hooks"])
    on["E37_holding_buffer"]["enabled"] = True
    with pytest.raises(NotImplementedError, match="E35–E38"):
        C.check_hooks(on)
    with pytest.raises(NotImplementedError):
        C.exposure(10, on)
    assert (C.exposure(10, cfg["hooks"]) == 1).all()


# ---------------- 描述性运行脚本 ----------------

def test_runner_requires_pending_values():
    import combiner_run as R
    with pytest.raises(SystemExit, match="pending"):
        R.resolve(C.load_config(), {"corr_threshold": None})
    vals, used = R.resolve(C.load_config(), {"corr_threshold": 0.6})
    assert vals["corr_threshold"] == 0.6 and used["corr_threshold"]["source"].startswith("命令行")


def test_runner_end_to_end_on_synthetic(world, tmp_path):
    import combiner_run as R
    b, _ = world
    sel = [("a191_095", 10), ("a101_033", 10), ("a191_065", 10)]
    dirs = {"a191_095": 1, "a101_033": 1, "a191_065": 1, "a158_QTLU20": 1}
    mines = [("a158_QTLU20", 10, 20, 0.05)]
    cfg = C.load_config()
    cfg["windows"] = {"W2": [b["dates"][250], b["dates"][420]], "W3": [b["dates"][421], b["dates"][-1]]}
    cfg["combiner"]["composite_H_grid"] = [5, 10, 20]
    cfg["combiner"]["segment_curve"] = {"width": 20, "upto": 60}
    out = R.run(b, cfg, corr_threshold=0.6, selectors=sel, mines=mines, directions=dirs)
    assert set(out["conflict"]) == {n for n, _ in sel} and set(out["pairing"]) == {n for n, _ in sel}
    assert out["composite_H"]["grid"] == [5, 10, 20] and len(out["composite_H"]["w2_worst_excess_k10"]) == 3
    md = R.to_markdown({**out, "overrides": {"corr_threshold": {"value": 0.6}}})
    assert "样本内" in md and "显著" not in md and "有效" not in md
    if out["composite_H"]["picked"] is not None:
        assert set(out["report"]) == {"W2", "W3"} and set(out["report"]["W2"]["topk"]) == {5, 10, 20, 30}
    late = dict(b)
    late["dates"] = list(b["dates"][:-1]) + ["20240102"]
    with pytest.raises(PermissionError):
        R.run(late, cfg, corr_threshold=0.6, selectors=sel, mines=mines, directions=dirs)


def test_runner_subset_options(world, tmp_path, monkeypatch):
    import combiner_run as R
    seen = {}

    def fake_run(base, cfg, **kw):
        seen.update(kw)
        raise SystemExit("stop")
    monkeypatch.setattr(R, "run", fake_run)
    with pytest.raises(SystemExit, match="stop"):
        R.main(["--snapshot", "/x", "--family", "t", "--corr-threshold", "0.6", "--selectors", "a191_095,a101_081",
                "--mines", "a158_QTLU20"], loader=lambda p, f: world[0])
    assert [n for n, _ in seen["selectors"]] == ["a191_095", "a101_081"] and [m[0] for m in seen["mines"]] == ["a158_QTLU20"]
    with pytest.raises(SystemExit, match="名单之外"):
        R.main(["--snapshot", "/x", "--family", "t", "--corr-threshold", "0.6", "--selectors", "nope"],
               loader=lambda p, f: world[0])
