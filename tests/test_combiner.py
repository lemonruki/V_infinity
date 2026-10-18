# -*- coding: utf-8 -*-
"""合成器（三.1）与冲突矩阵（三.0）：名单解析、参数选择规则（R-20261018-02）、相关分组、组内组间等权、排雷层（L1 + 有益）、
“有益”判定、分段曲线、排名范围、E35–E38 接口，以及描述性运行脚本（合成数据；不读任何真实数据，不登记试验）。
规格：docs/review/RULINGS.md R-20261018-03。"""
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


def test_config_fixed_by_rulings_before_w3():
    """R-20261018-02/03：所有参数写进配置；只剩要 Zcode 或审查方确认的说明项是 pending。"""
    cfg = C.load_config()
    assert "R-20261018-02" in cfg["param_rule"]["text"] and "不选峰值" in cfg["param_rule"]["text"]
    assert cfg["param_rule"]["flat_frac"] == 0.5
    assert cfg["combiner"]["corr_threshold"] == 0.6 and cfg["combiner"]["corr_abs"] is True
    assert cfg["combiner"]["Ks"] == [5, 10, 20, 30] and cfg["combiner"]["composite_H_Ks"] == [10, 20, 30]
    assert cfg["conflict_matrix"]["K"] == 10 and cfg["conflict_matrix"]["rules"]["L1"]["frac"] == 0.10
    hk = cfg["hooks"]
    assert hk["E35_stratified_replication"]["control_seeds"] == list(range(20))
    assert hk["E36_preselect_then_diversify"]["preselect"] == 30 and hk["E36_preselect_then_diversify"]["max_corr"] == 0.7
    assert hk["E37_holding_buffer"]["exit_rank_grid"] == [20, 30, 50]
    assert hk["E38_defense_switch"]["mode"] == "describe"
    pend = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, path + [k])
        elif isinstance(x, str) and x.startswith("pending"):
            pend.append(".".join(path))
    walk(cfg, [])
    assert sorted(pend) == ["direction_audit.status"]                      # 补充二十二：方向核对未结束
    assert hk["E38_defense_switch"]["trigger"] == "R3_risk_off"                # R-20261018-05


def test_selector_lists_agree_and_l1_list():
    sel = C.parse_selectors()
    assert C.check_selectors_match(sel) and len(C.survivor_selectors()) == 52
    with pytest.raises(ValueError, match="不一致"):
        C.check_selectors_match(sel[:-1])
    assert C.parse_l1() == C.L1_FACTORS and len(C.L1_FACTORS) == 11
    for n in C.L1_FACTORS:
        C.feature(n)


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
    neg = dict(scores, an=-s)                                               # 强负相关也算同一组（用 |相关|）
    n2, C2 = C.rank_corr(neg, U, 300, 500)
    assert sorted(map(sorted, C.group_by_corr(n2, C2, 0.6)))[0] == ["a", "a2", "an"]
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


def test_hooks_rules():
    cfg = C.load_config()
    assert C.check_hooks(cfg["hooks"])
    bad = copy.deepcopy(cfg["hooks"])
    bad["E38_defense_switch"]["mode"] = "switch"
    with pytest.raises(NotImplementedError, match="E38"):
        C.check_hooks(bad)
    with pytest.raises(NotImplementedError):
        C.exposure(10, bad)
    with pytest.raises(NotImplementedError, match="认不出"):
        C.check_hooks({"E39_x": {"enabled": True}})
    assert (C.exposure(10, cfg["hooks"]) == 1).all()


def test_rank_universe_full_a_without_bse(world):
    b, _ = world
    b = dict(b)
    board = np.full(b["N"], 2)
    board[:10], board[10:20], board[20:30] = 1, 0, 3                          # 创业板、科创板、北交所
    b["board"] = board
    U, RU = E.default_universe(b), C.rank_universe(b)
    t = 400
    assert not U[t, :30].any() and RU[t, :20].any() and not RU[t, 20:30].any()
    assert (RU[t, 30:] == U[t, 30:]).all()
    rng = np.random.default_rng(1)
    sc = {"x": rng.normal(size=U.shape)}
    comp = C.composite(sc, [["x"]], U, RU)
    assert np.isnan(comp[:, :30]).all()                                      # 只在主板交易
    assert not np.allclose(comp[t][U[t]], C.composite(sc, [["x"]], U)[t][U[t]])   # 排名范围不同，百分位不同


def test_l1_mask_union_of_bottoms(world):
    b, _ = world
    U = E.default_universe(b)
    names = ("a191_046", "a191_095")
    with pytest.raises(KeyError, match="没有方向"):
        C.l1_mask(b, U, {}, 0.10, names=names)
    m = C.l1_mask(b, U, {n: 1 for n in names}, 0.10, names=names)
    one = [C.bottom_mask(C.factor_score(b, n, 1), U, 0.10) for n in names]
    assert (m == (one[0] | one[1])).all() and not (m & ~U).any()


# ---------------- 描述性运行脚本 ----------------

def test_runner_refuses_pending_values():
    import combiner_run as R
    cfg = C.load_config()
    assert R.resolve(cfg) == {"corr_threshold": 0.6, "l1_frac": 0.1}
    bad = copy.deepcopy(cfg)
    bad["combiner"]["corr_threshold"] = "pending"
    with pytest.raises(SystemExit, match="0.6"):
        R.resolve(bad)


def _small_cfg(b):
    cfg = C.load_config()
    cfg["windows"] = {"W2": [b["dates"][250], b["dates"][420]], "W3": [b["dates"][421], b["dates"][-1]]}
    cfg["combiner"]["composite_H_grid"] = [5, 10]
    cfg["combiner"]["segment_curve"] = {"width": 20, "upto": 60}
    cfg["hooks"]["E35_stratified_replication"]["control_seeds"] = [0, 1, 2]
    cfg["hooks"]["E37_holding_buffer"]["exit_rank_grid"] = [20, 30]
    return cfg


def test_runner_stops_without_positive_h(world, monkeypatch):
    """库因子在合成数据上没有正超额：按规则不选 H，后面不算（不静默用默认值）。"""
    import combiner_run as R
    b, _ = world
    sel = [("a191_095", 10), ("a101_033", 10)]
    dirs = {"a191_095": 1, "a101_033": 1, "a158_QTLU20": 1, "a191_046": 1}
    monkeypatch.setattr(C, "parse_l1", lambda text=None: ("a191_046",))
    out = R.run(b, _small_cfg(b), selectors=sel, mines=[("a158_QTLU20", 10, 20, 0.05)], directions=dirs)
    if out["composite_H"][10]["picked"] is None:
        assert "report" not in out and "不选 H" in out["verdict_note"] and "不选 H" in R.to_markdown(out)


def test_runner_end_to_end_on_synthetic(world, monkeypatch):
    """因子分数换成合成信号加噪声（保证 W2 有正超额），走完 H 选择、排雷层、报告和 E35–E38。"""
    import combiner_run as R
    b, s = world
    b = dict(b)
    b["sw_l1"] = np.array([f"80{i % 7}" for i in range(b["N"])], dtype=object)
    names = ["f1", "f2", "f3", "m1", "l1a"]

    real_score = C.factor_score

    def fake_score(base, name, direction):
        if name not in names:                                               # 排序方向核对用的 s4_mv：真实特征
            return real_score(base, name, direction)
        rng = np.random.default_rng(names.index(name))
        sig = -s if name in ("m1", "l1a") else s                             # 排雷器：分数低 = 合成信号高
        return direction * (sig + 0.5 * rng.normal(size=s.shape))
    monkeypatch.setattr(C, "factor_score", fake_score)
    monkeypatch.setattr(C, "parse_l1", lambda text=None: ("l1a",))
    from vinf.alpha import holding_layer as HL
    bear = np.zeros(b["T"], bool)
    bear[300:360] = True
    calls = []
    monkeypatch.setattr(HL, "r3_bear_flag", lambda base, family, thresholds=None: calls.append(family) or bear)
    sel = [("f1", 10), ("f2", 10), ("f3", 10)]
    dirs = {n: 1 for n in names}
    cfg = _small_cfg(b)
    out = R.run(b, cfg, selectors=sel, mines=[("m1", 10, 20, 0.03)], directions=dirs, family="combiner_test")
    assert set(out["conflict"]) == {"f1", "f2", "f3"} and set(out["conflict"]["f1"]) == {"L1", "m1"}
    assert set(out["composite_H"]) == {10, 20, 30} and out["composite_H"][10]["picked"] in (5, 10)
    assert set(out["report"]) == {"W2", "W3"} and set(out["report"]["W2"]["topk"]) == {5, 10, 20, 30}
    assert out["report"]["W2"]["topk"][5]["H"] == out["composite_H"][10]["picked"]     # K = 5 用 K = 10 的 H
    hk = out["hooks"]
    assert {"E35", "E36", "E37", "E38"} <= set(hk)
    assert len(hk["E35"]["control_random_worst"]["W2"]) == 3
    assert set(hk["E37"]["by_exit_rank"]) == {20, 30} and hk["E37"]["picked_exit_rank"] in (None, 20, 30)
    e37 = hk["E37"]["by_exit_rank"][30]
    assert e37["gross"]["W2"]["mean"] >= e37["net"]["W2"]["mean"]                    # 扣费前不低于扣费后
    assert e37["net"]["W2"]["turnover"] <= hk["E37"]["control_no_buffer"]["net"]["W2"]["turnover"] + 1e-9
    assert calls == ["combiner_test"] and hk["E38"]["trigger"] == "R3_risk_off"
    assert hk["E38"]["trigger_days"] == {"W2": 60, "W3": 0}                  # W2 = 250..420，熊市标记在 300..359
    assert set(hk["E38"]["split"]["W2"]) == {"composite", "defense"} and hk["E38"]["split"]["W2"]["composite"]["on"]["days"] > 0
    md = R.to_markdown(out)
    assert "样本内" in md and "显著" not in md and "有效" not in md
    assert "E35 分层复制" in md and "E37 对照" in md and "当前截面" in md and "R3 熊市" in md
    late = dict(b)
    late["dates"] = list(b["dates"][:-1]) + ["20240102"]
    with pytest.raises(PermissionError):
        R.run(late, cfg, selectors=sel, mines=[("m1", 10, 20, 0.03)], directions=dirs)


def test_directions_from_spec_and_frozen_signs(tmp_path):
    """Zcode 10-18 R148：SURVIVORS_SPEC 的方向 = ZSCAN 冻结方向文件里的乘子；排雷因子的方向取冻结文件
    （没有的按 +1，与 ZSCAN 的 frozen.get(n, 1) 相同，并列出来）；两边不一致报错；冻结文件一个都没有就报错。"""
    spec = {"s1": 1, "s2": -1, "m_both": -1}
    d, dflt = C.resolve_directions(spec, {"s1": 1, "s2": -1, "m1": -1, "m_both": -1}, ["s1", "s2"], ["m1", "m2", "m_both"])
    assert d == {"s1": 1, "s2": -1, "m1": -1, "m2": 1, "m_both": -1} and dflt == ["m2"]
    with pytest.raises(ValueError, match="不在 ZSCAN 冻结方向文件里"):        # 补充二十二：选股因子不能默认 +1
        C.resolve_directions(spec, {"s1": 1}, ["s1", "s2"], [])
    with pytest.raises(ValueError, match="不一致"):
        C.resolve_directions(spec, {"s2": 1}, ["s1", "s2"], [])
    with pytest.raises(ValueError, match="不一致"):
        C.resolve_directions(spec, {"m_both": 1}, ["s1"], ["m_both"])
    with pytest.raises(KeyError):
        C.resolve_directions(spec, {}, ["nope"], [])
    with pytest.raises(FileNotFoundError, match="不能默认"):
        C.load_frozen_signs([str(tmp_path / "a.json")])
    (tmp_path / "a.json").write_text(json.dumps({"x": 1, "y": -1}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"y": 1}), encoding="utf-8")
    fr, found = C.load_frozen_signs([str(tmp_path / "a.json"), str(tmp_path / "missing.json"), str(tmp_path / "b.json")])
    assert fr == {"x": 1, "y": 1} and len(found) == 2                       # 按顺序合并，与 ZSCAN 脚本相同
    spec_all = C.parse_directions()
    sel = [n for n, _ in C.parse_selectors()]
    mn = [n for n, *_ in C.parse_mines()] + list(C.parse_l1())
    with pytest.raises(ValueError, match="s4_turn"):                       # 双向因子：冻结文件里没有就按 +1，与 spec 的 −1 冲突
        C.resolve_directions(spec_all, {}, sel, mn)
    _, dflt = C.resolve_directions(spec_all, dict(spec_all), sel, mn)      # 冻结文件与 spec 一致时没有冲突
    assert set(dflt) <= set(mn) and not set(dflt) & set(spec_all)
    # 补充二十二：ZSCAN 的 W2 判定把“事先 +1、W2 IC 显著为负”的因子冻结为 −1（sign_flip）；SURVIVORS_SPEC 却列成 +1
    # （a191_095、a191_070、a191_179 与 SO-02 LIB_W2_RESULTS 的方向 −1 不一致）——这样的冻结文件必须让运行停下
    assert spec_all["a191_095"] == 1
    fr = dict(spec_all, a191_095=-1)
    with pytest.raises(ValueError, match="a191_095"):
        C.resolve_directions(spec_all, fr, sel, mn)


def test_rank_pool_must_include_non_main(world):
    """Zcode 10-18 R148：只按主板导出的数据，排名池会比 ZSCAN 窄——这种数据直接报错。"""
    b, _ = world
    b = dict(b)
    b["board"] = np.full(b["N"], 2)
    U = E.default_universe(b)
    with pytest.raises(ValueError, match="全 A 股"):
        C.check_rank_pool(b, C.rank_universe(b), U)
    b["board"][:20] = 1
    out = C.check_rank_pool(b, C.rank_universe(b), E.default_universe(b))
    assert out["non_main_in_rank_pool"] and out["rank_pool_mean"] > out["trade_pool_mean"]
    bj = dict(b, codes=list(b["codes"][:-1]) + ["830799"])                 # 北交所代码混进来（augment_base 会记成主板）
    with pytest.raises(ValueError, match="北交所"):
        C.check_rank_pool(bj, C.rank_universe(bj), E.default_universe(bj))
    nb = {k: v for k, v in b.items() if k != "board"}                      # 没有板块信息（合成数据）：不检查
    assert "non_main_in_rank_pool" not in C.check_rank_pool(nb, C.rank_universe(nb), E.default_universe(nb))


def test_sort_direction_check(world, monkeypatch):
    """补充二十二：s4_mv（总市值百分位取反）乘 +1 后，必须与总市值负相关、前 10 名是小市值；排序反了就拒绝运行。"""
    b, _ = world
    U = E.default_universe(b)
    rep = C.check_sort_direction(b, U)
    assert rep["factor"] == "s4_mv" and all(r["ok"] and r["rank_corr_with_total_mv"] < -0.9 for r in rep["rows"])
    real_topk = C.topk
    monkeypatch.setattr(C, "topk", lambda score, U, t, K, exclude=None: real_topk(-score, U, t, K, exclude))
    with pytest.raises(ValueError, match="排序方向核对失败"):                # 选股端写反（按升序买）
        C.check_sort_direction(b, U)
    monkeypatch.setattr(C, "topk", real_topk)
    real_score = C.factor_score
    monkeypatch.setattr(C, "factor_score", lambda base, n, d: real_score(base, n, -d))
    with pytest.raises(ValueError, match="排序方向核对失败"):                # 方向乘反
        C.check_sort_direction(b, U)


def test_runner_refuses_real_data_until_direction_audit_cleared(world, monkeypatch):
    """补充二十二：方向结论出来之前，scripts/combiner_run.py 不在真实数据上运行（配置 direction_audit.status 不是 cleared）。"""
    import combiner_run as R
    assert C.load_config()["direction_audit"]["status"] == "pending"
    with pytest.raises(SystemExit, match="方向核对未结束"):
        R.main(["--family", "t"], loader=lambda p, f: world[0])


def test_runner_subset_options(world, monkeypatch, tmp_path):
    import combiner_run as R
    seen = {}
    real_cfg = C.load_config

    def cleared(path=C.CONFIG_PATH):
        cfg = real_cfg(path)
        cfg["direction_audit"] = {"status": "cleared"}
        return cfg
    monkeypatch.setattr(C, "load_config", cleared)
    fz = tmp_path / "zscan_frozen_signs.json"
    fz.write_text(json.dumps({"a158_QTLU20": 1}), encoding="utf-8")

    def fake_run(base, cfg, **kw):
        seen.update(kw)
        raise SystemExit("stop")
    monkeypatch.setattr(R, "run", fake_run)
    with pytest.raises(SystemExit, match="stop"):
        R.main(["--family", "t", "--selectors", "a191_095,a101_081", "--mines", "a158_QTLU20", "--skip-hooks",
                "--frozen-signs", str(fz)], loader=lambda p, f: world[0])
    assert [n for n, _ in seen["selectors"]] == ["a191_095", "a101_081"] and [m[0] for m in seen["mines"]] == ["a158_QTLU20"]
    assert seen["hooks"] is False and seen["frozen"] == {"a158_QTLU20": 1}
    with pytest.raises(SystemExit, match="名单之外"):
        R.main(["--family", "t", "--selectors", "nope"], loader=lambda p, f: world[0])
    with pytest.raises(FileNotFoundError, match="冻结方向"):
        R.main(["--family", "t", "--frozen-signs", str(tmp_path / "none.json")], loader=lambda p, f: world[0])
