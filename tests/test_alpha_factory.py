# -*- coding: utf-8 -*-
"""Alpha 工厂 v0 的单元测试（合成数据，不连数据库）。"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import features_basic  # noqa: E402,F401  (登记首批特征)
from vinf.alpha import truncation, evaluate as E, model as M, overfit as O, monitor, trials  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    return make_base()


# ---------- W1 ----------
def test_registry_populated_and_no_duplicates():
    assert len(R.REGISTRY) >= 15
    with pytest.raises(ValueError):
        R.register("mom_5", "price_volume", "x", ("chfq",), 5)(lambda b: b["chfq"])


def test_all_basic_features_pass_truncation(synth):
    base, _ = synth
    res = truncation.check_all(R.REGISTRY, base, n_points=5)
    bad = {k: v[1]["failures"] for k, v in res.items() if not v[0]}
    assert not bad, bad


def test_truncation_catches_lookahead(synth):
    base, _ = synth
    leaky = R.Feature("leaky", "price_volume", "故意用明天的收盘", ("chfq",), 1,
                      lambda b: pd.DataFrame(b["chfq"]).shift(-1).to_numpy())
    ok, det = truncation.check_feature(leaky, base, n_points=4)
    assert not ok and det["failures"]

    centered = R.Feature("centered", "price_volume", "居中窗口", ("chfq",), 5,
                         lambda b: pd.DataFrame(b["chfq"]).rolling(5, center=True).mean().to_numpy())
    assert not truncation.check_feature(centered, base, n_points=4)[0]

    fullz = R.Feature("fullz", "price_volume", "全样本标准化", ("chfq",), 1,
                      lambda b: (b["chfq"] - b["chfq"].mean(axis=0)) / b["chfq"].std(axis=0))
    assert not truncation.check_feature(fullz, base, n_points=4)[0]


def test_export_markdown():
    md = R.export_markdown()
    assert "mom_20" in md and md.count("\n") >= 15


# ---------- W2 ----------
def test_forward_returns_alignment(synth):
    base, _ = synth
    f = E.forward_returns(base, 5)
    o = base["ohfq"]
    assert np.isclose(f[10, 3], o[16, 3] / o[11, 3] - 1)
    assert np.isnan(f[-6:]).all()


def test_planted_signal_detected_and_noise_weak(synth):
    base, s = synth
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(s.shape)
    reps = [E.evaluate_feature("planted", s, base, sign_prior=1),
            E.evaluate_feature("noise", noise, base)]
    st = E.elimination(reps)
    p = reps[0]["decay"][E.PRIMARY_HORIZON]
    assert p["ic_mean"] > 0.03 and p["t_nw"] > 3
    assert st["planted"] == "keep" and st["noise"] == "weak"
    q = reps[0]["quantiles"]
    assert q["ls_ann_gross"] > 0 and q["monotonic_rho"] > 0.8
    assert "| planted |" in E.to_markdown(reps, st)


def test_sign_flip_and_redundancy(synth):
    base, s = synth
    reps = [E.evaluate_feature("planted", s, base, sign_prior=1),
            E.evaluate_feature("planted_neg", -s, base, sign_prior=1),
            E.evaluate_feature("planted_copy", s + 1e-6, base, sign_prior=1)]
    corr = E.feature_corr({"planted": s, "planted_neg": -s, "planted_copy": s + 1e-6},
                          E.default_universe(base), every=20)
    st = E.elimination(reps, corr)
    assert st["planted"] == "keep"
    # 反号副本与原特征 |相关|=1，也按“重复”淘汰；拷贝同理
    assert st["planted_neg"] == "redundant"
    assert st["planted_copy"] == "redundant"
    # 单独评估时，方向与事先假设相反 → sign_flip（保留但须人工复核理由）
    st2 = E.elimination([E.evaluate_feature("planted_neg", -s, base, sign_prior=1)])
    assert st2["planted_neg"] == "sign_flip"


def test_universe_filters(synth):
    base, _ = synth
    b = dict(base)
    st = np.zeros_like(base["st_kind"]); st[:, 0] = 1
    b["st_kind"] = st
    u = E.default_universe(b)
    assert not u[:, 0].any() and u[:, 1].all()


# ---------- W3 ----------
def test_walk_forward_blocks_purge_and_seal(synth):
    base, _ = synth
    h = 10
    blocks = M.walk_forward_blocks(base["dates"], h, first_test="20220104")
    assert blocks
    for tr_end, s, e in blocks:
        # 训练行最大 = tr_end-1，它的标签用到 (tr_end-1)+1+h 的开盘，必须早于测试决策日 s
        assert (tr_end - 1) + 1 + h < s
        assert base["dates"][e - 1] <= M.SEAL3_TO


def test_walk_forward_recovers_signal(synth, tmp_path):
    base, s = synth
    rng = np.random.default_rng(3)
    feats = {"planted": s, "noise1": rng.standard_normal(s.shape),
             "noise2": rng.standard_normal(s.shape)}
    for factory in (lambda: M.EqualWeight(), lambda: M.Ridge()):
        score, meta = M.walk_forward_predict(base, feats, factory, h=10, family="synthetic_test",
                                             _trials_path=str(tmp_path / "trials.jsonl"))
        ic = M.oos_ic(base, score, 10)
        assert np.nanmean(ic) > 0.03, meta["blocks"][:1]
        assert np.isnan(score[: M.walk_forward_blocks(base["dates"], 10)[0][1]]).all()
    # 岭回归应给真信号最大的权重
    w = meta["blocks"][-1]["weights"]
    assert int(np.argmax(np.abs(w))) == 0


def test_holdout_guard(synth, tmp_path):
    base, s = synth
    assert base["dates"][-1] > M.SEAL3_TO
    with pytest.raises(PermissionError):
        M.walk_forward_predict(base, {"planted": s}, lambda: M.Ridge(), h=10,
                               last_test="20991231", family="synthetic_test",
                               _trials_path=str(tmp_path / "trials.jsonl"))


def test_upgrade_rule():
    rng = np.random.default_rng(0)
    lo = rng.normal(0.02, 0.05, 400)
    hi = lo + 0.02 + rng.normal(0, 0.01, 400)
    ok, d = M.upgrade_ok(lo, hi)
    assert ok
    ok2, _ = M.upgrade_ok(lo, lo + rng.normal(0, 0.01, 400))
    assert not ok2


def test_lgbm_absent_is_loud():
    try:
        import lightgbm  # noqa: F401
        pytest.skip("lightgbm 已安装")
    except ImportError:
        with pytest.raises(ImportError):
            M.LGBM()


# ---------- 过拟合度量 ----------
def test_pbo_noise_vs_signal():
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.01, (1000, 20))
    pbo_noise, _ = O.pbo_cscv(noise, n_blocks=10)
    good = noise.copy()
    good[:, 0] += 0.003
    pbo_good, _ = O.pbo_cscv(good, n_blocks=10)
    assert pbo_noise > 0.3
    assert pbo_good < 0.1


def test_deflated_sharpe():
    rng = np.random.default_rng(9)
    strong = rng.normal(0.003, 0.01, 1000)
    weak = rng.normal(0.0003, 0.01, 1000)
    d_strong, _ = O.deflated_sharpe(strong, n_trials=100, var_sr_trials=0.03 ** 2)
    d_weak, _ = O.deflated_sharpe(weak, n_trials=1000, var_sr_trials=0.03 ** 2)
    assert d_strong > 0.95 and d_weak < 0.5
    assert O.expected_max_sharpe(1000, 1.0) > O.expected_max_sharpe(10, 1.0)


# ---------- W5 ----------
def test_decay_monitor():
    rng = np.random.default_rng(2)
    good = rng.normal(0.05, 0.05, 600)
    assert not monitor.decay_status(good)["alarm"]
    decayed = np.concatenate([good, rng.normal(-0.03, 0.05, 60)])
    st = monitor.decay_status(decayed)
    assert st["alarm"], st


# ---------- 试验登记 ----------
def test_trials_family_and_budget(tmp_path):
    p = str(tmp_path / "exp.jsonl")
    with pytest.raises(ValueError):
        trials.register("s", "", "f", {}, "20200102", "20231229", {}, _fallback_path=p)
    trials.register("s", "alpha_factory_v0", "f", {}, "20200102", "20231229", {},
                    n_configs=45, _fallback_path=p)
    assert trials.week_usage(p, "alpha_factory_v0") == 45
    with pytest.raises(RuntimeError):
        trials.check_budget(p, 10, "alpha_factory_v0")
    trials.check_budget(p, 5, "alpha_factory_v0")


# ---------- 独立审查后补的测试 ----------
def test_label_seal_and_entry_exit_rules(synth):
    base, _ = synth
    b = dict(base)
    h = 10
    f = E.forward_returns(b, h, seal_to=M.SEAL3_TO)
    d = E.norm_dates(b["dates"])
    for t in range(b["T"] - h - 1):
        if d[t + 1 + h] > M.SEAL3_TO:
            assert np.isnan(f[t:]).all()
            break
    lu = np.zeros((b["T"], b["N"]), bool); lu[11, 5] = True
    dl = np.zeros((b["T"], b["N"]), bool); dl[30:, 7] = True
    b2 = dict(b, limit_up_open=lu, delist=dl)
    g = E.forward_returns(b2, 5)
    assert np.isnan(g[10, 5])                    # t+1 开盘涨停买不进
    assert g[25, 7] == -1.0                      # 入场 26、出场 31，期间 30 退市 → -1
    assert np.isfinite(g[20, 7]) and g[20, 7] != -1.0


def test_dates_normalized():
    ts = pd.bdate_range("2021-12-01", periods=400)
    blocks_ts = M.walk_forward_blocks(list(ts), 10, first_test="20220104", min_train_days=10)
    blocks_s = M.walk_forward_blocks([x.strftime("%Y%m%d") for x in ts], 10,
                                     first_test="20220104", min_train_days=10)
    assert blocks_ts == blocks_s
    with pytest.raises(ValueError):
        E.norm_dates(["2022/1/4"])


def test_conservative_t_not_larger_than_short_bandwidth():
    rng = np.random.default_rng(4)
    e = rng.standard_normal(2000)
    x = np.convolve(e, np.ones(10), "valid") / 10 + 0.01        # 重叠 10 天的 MA(9)
    assert abs(E.conservative_t(x, 10)) <= abs(E.newey_west_t(x, 9)) + 1e-12


def test_screen_window_excludes_test_period(synth):
    base, s = synth
    rep = E.evaluate_feature("planted", s, base, sign_prior=1, end="20211231")
    assert rep["window_end"] == "20211231"
    assert all(int(y) <= 2021 for y in rep["decay"][E.PRIMARY_HORIZON]["by_year"])


def test_dsr_degenerate():
    v, d = O.deflated_sharpe(np.full(100, 0.001), 10, 0.01)
    assert np.isnan(v)


# ---------- v0.1：接入方（Zcode）复核意见的回归测试 ----------
def test_quantile_direction_follows_sign_prior():
    import numpy as np
    from vinf.alpha.evaluate import quantile_returns
    rng = np.random.default_rng(1)
    T, N, h = 60, 300, 5
    feat = rng.normal(size=(T, N))
    fwd = -0.01 * feat + 0.001 * rng.normal(size=(T, N))      # 负向有效的特征
    U = np.ones((T, N), bool)
    pos = quantile_returns(feat, fwd, U, h, direction=1)
    neg = quantile_returns(feat, fwd, U, h, direction=-1)
    assert pos["ls_ann_gross"] < 0 < neg["ls_ann_gross"]
    assert neg["direction"] == -1


def test_turnover_uses_previous_long_set():
    import numpy as np
    from vinf.alpha.evaluate import quantile_returns
    T, N, h = 30, 200, 5
    feat = np.tile(np.arange(N, dtype=float), (T, 1))          # 排名永远不变 → 换手 0
    fwd = np.zeros((T, N))
    U = np.ones((T, N), bool)
    assert quantile_returns(feat, fwd, U, h)["top_turnover"] == 0.0


def test_truncate_base_rejects_ambiguous_1d_when_T_equals_N():
    import numpy as np
    import pytest
    from vinf.alpha.truncation import truncate_base
    base = {"T": 4, "N": 4, "dates": ["20200102"] * 4, "codes": np.arange(4),
            "chfq": np.ones((4, 4)), "mystery": np.arange(4.0)}
    with pytest.raises(ValueError):
        truncate_base(base, 2)
    base.pop("mystery")
    out = truncate_base(base, 2)
    assert out["chfq"].shape == (3, 4) and len(out["codes"]) == 4


def test_pbo_skips_all_nan_insample_split():
    import numpy as np
    from vinf.alpha.overfit import pbo_cscv
    rng = np.random.default_rng(0)
    M = rng.normal(size=(40, 5))
    M[:4, :] = np.nan                                           # 第一段全部缺失
    pbo, info = pbo_cscv(M, n_blocks=10)
    assert 0.0 <= pbo <= 1.0 and info["n_splits"] + info["skipped"] == 252
