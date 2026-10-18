# -*- coding: utf-8 -*-
"""scripts/replicate_zscan.py（ZSCAN 独立复算），全部用合成数据：标签规则（开盘涨停 / 停牌缺失、退市 −1、
卖出日停牌）、股票池规则、单相位扣费与超额的手算、参数规则、植入信号能被找回、端到端 JSON、
配置不全 / 输出目录 / 日期越界在读数据前拒绝、不导入 zscan 模块。"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from alpha_synth import make_base  # noqa: E402

import replicate_zscan as RZ  # noqa: E402

H_GRID = RZ.H_GRID
TEST_ELIM = "a158_ROC30:1:library,a158_MA60:-1:library,a158_VSTD20:1:library"   # 仅测试用的占位名，不是 Zcode 的名单


def _inside(p):
    return os.path.normcase(os.path.abspath(p)).startswith(os.path.normcase(ROOT) + os.sep)


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=1000, N=300, seed=23)          # 20200102 起 1000 个工作日，止于 2023 年内
    return base, s


def test_modules_come_from_this_checkout():
    import research_engine
    import vinf
    assert _inside(vinf.__file__), vinf.__file__
    assert _inside(research_engine.__file__), research_engine.__file__
    assert _inside(RZ.__file__), RZ.__file__


def test_script_does_not_import_zscan_code():
    with open(RZ.__file__, encoding="utf-8") as f:
        src = f.read()
    for bad in ("import zscan", "from zscan", "alpha.zscan", "alpha import zscan"):
        assert bad not in src
    assert RZ.zscan_modules() == []


# ---------------------------------------------------------------- 标签

def _hand_base():
    T, N = 8, 4
    o = np.tile(np.array([10.0, 20.0, 30.0, 40.0]), (T, 1)) * (1 + 0.01 * np.arange(T))[:, None]
    c = o * 1.005
    traded = np.ones((T, N), bool)
    lu = np.zeros((T, N), bool)
    delist = np.zeros((T, N), bool)
    lu[1, 1] = True                    # 股票 1：t+1 = 1 开盘涨停
    delist[3:, 2] = True               # 股票 2：第 3 天起退市
    traded[3, 3] = False               # 股票 3：卖出日 3 停牌
    o[3, 3] = c[3, 3] = np.nan
    return dict(T=T, N=N, ohfq=o, chfq=c, traded=traded, limit_up_open=lu, delist=delist)


def test_labels_hand():
    b = _hand_base()
    R = RZ.labels(b, 2)                                   # t=0：t+1=1 买入，t+3=3 卖出
    o, c = b["ohfq"], b["chfq"]
    assert R[0, 0] == pytest.approx(o[3, 0] / o[1, 0] - 1)
    assert np.isnan(R[0, 1])                              # 开盘涨停 → 缺失
    assert R[0, 2] == -1.0                                # 持有期内退市 → −1
    assert R[0, 3] == pytest.approx(c[2, 3] / o[1, 3] - 1)   # 卖出日停牌 → 此前最后收盘
    assert R[1, 2] == -1.0                                # 第 2 天买入、第 3 天退市 → −1
    assert np.isnan(R[2, 2])                              # 买入日（第 3 天）已退市 → 缺失
    assert R[1, 1] == pytest.approx(o[4, 1] / o[2, 1] - 1)   # 次日不再涨停 → 正常
    assert np.isnan(R[5:]).all()                          # 持有期不够的行全 NaN


def test_labels_suspended_entry_missing():
    b = _hand_base()
    b["traded"][1, 0] = False
    b["ohfq"][1, 0] = np.nan
    assert np.isnan(RZ.labels(b, 2)[0, 0])


# ---------------------------------------------------------------- 股票池

def test_pool_rule(world):
    base, _ = world
    pool = RZ.pool_mask(base)
    main = np.array([not str(c).startswith(("30", "68")) for c in base["codes"]])
    assert not pool[:, ~main].any()
    for k in ("st", "s_prefix", "delist"):
        assert not (pool & np.asarray(base[k], bool)).any(), k
    assert not (pool & ~np.asarray(base["traded"], bool)).any()
    with np.errstate(invalid="ignore"):
        assert (base["raw_close"][pool] >= 2.0).all()
        assert (base["total_mv"][pool] >= 100000.0).all()
    # 每条规则都确实剔除过本来会进池的样本（合成数据覆盖到）
    full = np.asarray(base["traded"], bool) & main[None, :]
    with np.errstate(invalid="ignore"):
        assert (full & np.asarray(base["st"], bool)).any()
        assert (full & (base["raw_close"] < 2.0)).any()
        assert (full & (base["total_mv"] < 100000.0)).any()
    assert pool.any()


# ---------------------------------------------------------------- 单相位手算

def test_run_phase_hand():
    T, N = 10, 3
    R = np.full((T, N), np.nan)
    R[0] = [0.1, 0.2, np.nan]
    R[2] = [np.nan, 0.0, 0.1]
    R[4] = [0.3, -0.1, np.nan]
    sets = [np.array([], int)] * T
    sets[0], sets[2], sets[4] = np.array([0, 1]), np.array([1, 2]), np.array([1, 2])
    pool = np.ones((T, N), bool)
    buy, sell = 0.01, 0.02
    st = RZ.run_phase(sets, R, pool, [0, 2, 4], 2, buy, sell)
    nav = (1 - buy) * 1.15
    nav *= (1 - sell * 0.5) * (1 - buy * 0.5) * 1.05
    nav *= (1 - sell * 0.5) * 0.9
    nav *= 1 - sell
    navp = 1.15 * 1.05 * 1.1
    days = (4 + 1 + 2) - (0 + 1)
    assert st["days"] == days
    assert st["ann_net"] == pytest.approx(nav ** (243 / days) - 1)
    assert st["ann_pool"] == pytest.approx(navp ** (243 / days) - 1)
    assert st["excess"] == pytest.approx(st["ann_net"] - st["ann_pool"])
    assert st["missing_rate"] == pytest.approx(1 / 6)
    assert st["ann_gross"] == pytest.approx((1.15 * 1.05 * 0.9) ** (243 / days) - 1)


def test_fees_match_research_engine():
    import research_engine as RE
    buy, sell = RZ.fees(0.001)
    assert buy == pytest.approx(RE.FEE + 0.001)
    assert sell == pytest.approx(RE.FEE + RE.STAMP + 0.001)
    assert buy + sell == pytest.approx(0.003)


def test_phase_decisions_stay_in_window():
    for h in H_GRID:
        for p in range(h):
            dec = RZ.phase_decisions(100, 400, h, p)
            assert all(t + 1 + h <= 400 for t in dec)
            assert all(b - a == h for a, b in zip(dec, dec[1:]))


# ---------------------------------------------------------------- 参数规则

@pytest.mark.parametrize("vals, want, peak", [
    ([1, 2, 5, 4, 3, 0.5, 0.1], 15, True),     # 奇数档 15–30，中心 20，左侧慢 → 15
    ([0.1, 3, 4, 0.2, 0.1, 0, 0], 15, True),   # 偶数档 10–15，右侧慢 → 15
    ([0.3, 3, 4, 0.2, 0.1, 0, 0], 10, False),  # 偶数档 10–15，左侧慢 → 10
    ([5, 4, 1, 0, 0, 0, 0], 5, True),          # 碰到左边界：不偏，偶数档取较小的 5
    ([0, 0, 5, 0, 0, 0, 0], 15, True),         # 只有一档
    ([1, 3, 4, 3.5, 3, 1, 2], 15, True),       # 偶数档 10–30（4 档），两侧外档相等 → 不偏，取较小中心 15
    ([0, 1, 3, 4, 3.5, 0.5, 0], 15, False),    # 奇数档 15–30（阈值 2），中心 20 = 峰值，左外 1 > 右外 0.5 → 偏到 15
])
def test_pick_h(vals, want, peak):
    h, tr = RZ.pick_h(H_GRID, vals)
    assert h == want, tr
    assert tr["picked_is_peak"] is peak


def test_pick_h_no_positive():
    h, tr = RZ.pick_h(H_GRID, [-1, -0.5, 0, None, -2, -3, -1])
    assert h is None and "reason" in tr


# ---------------------------------------------------------------- 植入信号

def test_planted_signal_is_recovered(world):
    base, s = world
    pool = RZ.pool_mask(base)
    R = RZ.labels(base, 5)
    good = RZ.evaluate(RZ.topk_sets(s, pool, 30), R, pool, base["dates"], RZ.WINDOWS["W2"], 5, 0.0, 0.0, 30)
    bad = RZ.evaluate(RZ.topk_sets(-s, pool, 30), R, pool, base["dates"], RZ.WINDOWS["W2"], 5, 0.0, 0.0, 30)
    assert good["status"] == bad["status"] == "OK"
    assert good["worst_phase_excess"] > 0 > bad["mean_phase_excess"]
    assert good["worst_phase_excess"] > bad["worst_phase_excess"]
    fee = RZ.evaluate(RZ.topk_sets(s, pool, 30), R, pool, base["dates"], RZ.WINDOWS["W2"], 5, *RZ.fees(), 30)
    assert fee["mean_phase_ann_net"] < good["mean_phase_ann_net"]


# ---------------------------------------------------------------- 端到端

def _write_panel(path, base, values):
    np.savez(path, values=values.astype(np.float32), dates=np.array(base["dates"]), codes=np.array(base["codes"]))


def _filled_config(tmp_path):
    with open(RZ.DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    for c in cfg["objects"]["L1"]["components"]:
        c["sign"] = 1
    cfg["objects"]["family_strata"]["components"] = [
        {"name": "strata_a", "source": "panel", "sign": 1},
        {"name": "strata_b", "source": "panel", "sign": -1}]
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return str(p)


def _no_nan(x):
    raise ValueError(f"JSON 里出现非法常量 {x}")


def test_main_end_to_end(world, tmp_path):
    base, s = world
    rng = np.random.default_rng(5)
    panels = tmp_path / "panels"
    panels.mkdir()
    for n in ("s4_turn", "s3_hnum", "s1_zha20", "strata_a", "strata_b"):
        _write_panel(panels / f"{n}.npz", base, rng.standard_normal((base["T"], base["N"])))
    seen = []

    def loader(fam):
        seen.append(fam)
        return dict(base)

    out = tmp_path / "out"
    path = RZ.main(["--out", str(out), "--config", _filled_config(tmp_path), "--panels", str(panels),
                    "--eliminated", TEST_ELIM], loader=loader)
    assert seen == ["replicate_zscan_2023"]
    with open(path, "rb") as f:
        raw = f.read()
    assert b"\r\n" not in raw
    doc = json.loads(raw.decode("utf-8"), parse_constant=_no_nan)
    import hashlib
    sha = hashlib.sha256(raw).hexdigest()
    with open(path + ".sha256", encoding="utf-8") as f:
        assert f.read().split()[0] == sha
    meta, res = doc["meta"], doc["results"]
    assert meta["family"] == "replicate_zscan_2023" and meta["zscan_modules_loaded"] == []
    assert _inside(meta["vinf_file"]) and _inside(meta["research_engine_file"])
    assert meta["fee_buy"] + meta["fee_sell"] == pytest.approx(0.003)
    assert set(meta["panels"]) == {"s4_turn", "s3_hnum", "s1_zha20", "strata_a", "strata_b"}
    want = {"a191_095", "a158_MAX60", "family_strata", "L1",
            "elim:a158_ROC30", "elim:a158_MA60", "elim:a158_VSTD20"}
    assert set(res) == want
    for name, r in res.items():
        blocks = [r["K_all"]] if name == "L1" else [r["K10"], r["K30"]]
        if name == "L1":
            assert r["K10"]["status"] == "NOT_APPLICABLE"
        for b in blocks:
            assert set(b["W2_grid"]) == {str(h) for h in H_GRID}
            h = b["H_selected"]
            assert h is None or h in H_GRID
            assert ("W3" in b) == (h is not None)          # W3 只在规则选出的 H 上算
            for wn in ("W2", "W3"):
                if wn not in b or b[wn]["status"] != "OK":
                    continue
                lo, hi = RZ.WINDOWS[wn]
                for ph in b[wn]["phases"]:
                    assert lo <= ph["first_decision"] and ph["last_exit"] <= hi
                assert b[wn]["n_phases"] == h
                assert b[wn]["worst_phase_excess"] <= b[wn]["mean_phase_excess"] + 1e-12
    assert res["a191_095"]["K10"]["W2_grid"]["5"]["status"] == "OK"


def test_incomplete_config_refused_before_loading(tmp_path):
    called = []
    with pytest.raises(SystemExit) as e:
        RZ.main(["--out", str(tmp_path / "o1")], loader=lambda fam: called.append(fam))
    assert "配置不完整" in str(e.value) and not called
    cfg = _filled_config(tmp_path)
    with pytest.raises(SystemExit) as e:
        RZ.main(["--out", str(tmp_path / "o2"), "--config", cfg, "--eliminated", "a158_ROC30:1:library"],
                loader=lambda fam: called.append(fam))
    assert "正好 3 个" in str(e.value) and not called
    with pytest.raises(SystemExit) as e:
        RZ.main(["--out", str(tmp_path / "o3"), "--config", cfg, "--objects", "nonsense"],
                loader=lambda fam: called.append(fam))
    assert "未知对象" in str(e.value) and not called


def test_out_dir_rules(tmp_path):
    called = []
    (tmp_path / "exists").mkdir()
    with pytest.raises(SystemExit) as e:
        RZ.main(["--out", str(tmp_path / "exists"), "--objects", "a191_095"], loader=lambda f: called.append(f))
    assert "已存在" in str(e.value)
    with pytest.raises(SystemExit) as e:
        RZ.main(["--out", os.path.join(RZ.PROD_DIR, "x_never"), "--objects", "a191_095"],
                loader=lambda f: called.append(f))
    assert "生产目录" in str(e.value) and not called


def test_dates_outside_design_window_rejected(world):
    base, _ = world
    b = dict(base)
    b["dates"] = list(base["dates"][:-1]) + ["20240102"]
    with pytest.raises(ValueError, match="越出"):
        RZ.check_base(b)
    b["dates"] = ["20191231"] + list(base["dates"][1:])
    with pytest.raises(ValueError, match="越出"):
        RZ.check_base(b)
