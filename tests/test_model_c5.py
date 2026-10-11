# -*- coding: utf-8 -*-
"""C5 组合模型增强：特征中性化（行业、市值）、岭回归 alpha 的嵌套滚动选择（不看测试段）、
每个滚动块的特征重要性与换手。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import model as M  # noqa: E402
from vinf.alpha.evaluate import default_universe  # noqa: E402
from vinf.alpha.truncation import truncate_base  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    base, s = make_base(T=900, N=250, seed=31, ext=False)
    ind = np.random.default_rng(31).integers(0, 5, base["N"])
    return base, s, ind


# ---------- 中性化 ----------

def test_size_neutralization_removes_size_exposure(synth):
    base, _, _ = synth
    U = default_universe(base)
    lmv = np.log(base["total_mv"])
    noise = np.random.default_rng(1).standard_normal(lmv.shape)
    f = 2.0 * lmv + noise
    r = M.neutralize(f, U, how="size", mv=base["total_mv"])
    for t in (200, 500, 800):
        m = U[t] & np.isfinite(r[t])
        assert abs(np.corrcoef(r[t, m], lmv[t, m])[0, 1]) < 1e-8
        assert abs(np.corrcoef(f[t, m], lmv[t, m])[0, 1]) > 0.5      # 中性化前确有暴露


def test_industry_neutralization_zeroes_industry_means(synth):
    base, _, ind = synth
    U = default_universe(base)
    f = np.tile(ind.astype(float) * 3.0, (base["T"], 1)) + \
        np.random.default_rng(2).standard_normal((base["T"], base["N"]))
    r = M.neutralize(f, U, how="industry+size", mv=base["total_mv"], industry=ind)
    t = 400
    m = U[t] & np.isfinite(r[t])
    for g in np.unique(ind[m]):
        assert abs(r[t, m & (ind == g)].mean()) < 1e-8


def test_neutralization_is_truncation_consistent(synth):
    """只用当天截面：截断后重算，第 t 行不变。"""
    base, s, ind = synth
    U = default_universe(base)
    full = M.neutralize(s, U, how="industry+size", mv=base["total_mv"], industry=ind)
    for t in (150, 451, 899):
        b = truncate_base(dict(base), t)
        part = M.neutralize(s[: t + 1], U[: t + 1], how="industry+size",
                            mv=b["total_mv"], industry=ind)
        np.testing.assert_allclose(np.nan_to_num(full[t]), np.nan_to_num(part[t]), atol=1e-12)


def test_neutralize_requires_inputs(synth):
    base, s, _ = synth
    U = default_universe(base)
    with pytest.raises(ValueError, match="industry"):
        M.neutralize(s, U, how="industry")
    with pytest.raises(ValueError, match="mv"):
        M.neutralize(s, U, how="size")
    with pytest.raises(ValueError):
        M.neutralize(s, U, how="sector")


# ---------- 嵌套选择 alpha ----------

def _feats(base, s, seed=3):
    rng = np.random.default_rng(seed)
    return {"planted": s, "noise1": rng.standard_normal(s.shape),
            "noise2": rng.standard_normal(s.shape)}


def test_alpha_selection_never_sees_test_segment(synth):
    """把每个测试段（含之后）的标签和特征全部打乱，选出来的 alpha 必须完全不变。"""
    base, s, _ = synth
    U = default_universe(base)
    X, names = M.build_tensor(_feats(base, s), U)
    Y = M.target(base, 10, U)
    blocks = M.walk_forward_blocks(base["dates"], 10)
    assert blocks
    rng = np.random.default_rng(9)
    for tr_end, st, _ in blocks:
        a0, v0 = M.select_ridge_alpha(X, Y, U, tr_end, 10)
        X2, Y2 = X.copy(), Y.copy()
        X2[st:] = rng.permutation(X2[st:].reshape(-1, X2.shape[2])).reshape(X2[st:].shape)
        Y2[st:] = rng.permutation(Y2[st:].ravel()).reshape(Y2[st:].shape)
        X2[tr_end:st] = 0                                      # 清洗带也不应被用到
        a1, v1 = M.select_ridge_alpha(X2, Y2, U, tr_end, 10)
        assert a0 == a1 and v0 == v1


def test_inner_split_is_purged(synth, monkeypatch):
    """截获 select_ridge_alpha 实际用来训练的行：每一行的标签（t+1+h）都早于验证段起点。"""
    base, s, _ = synth
    U = default_universe(base)
    X, _ = M.build_tensor(_feats(base, s), U)
    Y = M.target(base, 10, U)
    seen = []
    real = M._stack_rows
    monkeypatch.setattr(M, "_stack_rows",
                        lambda X_, Y_, U_, rows: (seen.extend(rows), real(X_, Y_, U_, rows))[1])
    tr_end, val, h = 700, 120, 10
    M.select_ridge_alpha(X, Y, U, tr_end, h, val_days=val)
    assert seen
    assert max(seen) + 1 + h < tr_end - val


def test_walk_forward_with_alpha_selection_recovers_signal(synth, tmp_path):
    base, s, ind = synth
    p = tmp_path / "trials.jsonl"
    score, meta = M.walk_forward_predict(base, _feats(base, s), lambda alpha=0.01: M.Ridge(alpha),
                                         h=10, ridge_alphas=M.RIDGE_ALPHAS,
                                         neutralize_how="industry+size", industry=ind,
                                         family="synthetic_test", _trials_path=str(p))
    ic = M.oos_ic(base, score, 10)
    assert np.nanmean(ic) > 0.03
    for b in meta["blocks"]:
        sel = b["ridge_selection"]
        assert sel["alpha"] in M.RIDGE_ALPHAS
        imp = b["importance"]
        assert abs(sum(imp.values()) - 1) < 1e-9
        assert max(imp, key=imp.get) == "planted"
        assert 0.0 <= b["turnover"] <= 1.0
    rec = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["params"]["family"] == "synthetic_test" and rec["params"]["n_configs"] == len(M.RIDGE_ALPHAS)
    assert meta["neutralize"] == "industry+size"


def test_walk_forward_requires_family_and_registers_every_call(synth, tmp_path):
    base, s, _ = synth
    p = tmp_path / "trials.jsonl"
    with pytest.raises(ValueError, match="family"):
        M.walk_forward_predict(base, {"planted": s}, lambda: M.Ridge(), h=10, _trials_path=str(p))
    assert not p.exists()                                     # 报错发生在训练和登记之前
    for _ in range(2):
        M.walk_forward_predict(base, {"planted": s}, lambda: M.Ridge(), h=10,
                               family="synthetic_test", _trials_path=str(p))
    rec = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert len(rec) == 2 and all(r["params"]["family"] == "synthetic_test" for r in rec)


def test_alpha_selection_prefers_larger_alpha_on_ties():
    rng = np.random.default_rng(0)
    T, N, K = 400, 120, 2
    X = rng.standard_normal((T, N, K)).astype(np.float32) * 0 + 0.1   # 所有 alpha 预测相同 → 并列
    X[:, :, 1] = rng.standard_normal((T, N))
    Y = rng.standard_normal((T, N))
    U = np.ones((T, N), bool)
    a, val = M.select_ridge_alpha(X, Y, U, 380, 10)
    finite = {k: v for k, v in val.items() if np.isfinite(v)}
    best = max(finite.values())
    assert a == max(k for k, v in finite.items() if v >= best - 1e-12)


# ---------- 换手 ----------

def test_turnover_constant_score_is_zero():
    T, N = 50, 100
    score = np.tile(np.arange(N, dtype=float), (T, 1))
    assert M.top_turnover(score, np.ones((T, N), bool), list(range(0, T, 5))) == 0.0
    rnd = np.random.default_rng(1).standard_normal((T, N))
    assert 0.5 < M.top_turnover(rnd, np.ones((T, N), bool), list(range(0, T, 5))) <= 1.0
