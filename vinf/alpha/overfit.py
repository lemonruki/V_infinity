# -*- coding: utf-8 -*-
"""过拟合度量：PBO（CSCV）与 deflated Sharpe。只依赖 numpy 和标准库。

参考：
- Bailey, Borwein, López de Prado, Zhu (2017) "The Probability of Backtest Overfitting"
- Bailey & López de Prado (2014) "The Deflated Sharpe Ratio"
"""
import itertools
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def sharpe(r, periods_per_year=243):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 2 or np.std(r, ddof=1) == 0:
        return np.nan
    return float(np.mean(r) / np.std(r, ddof=1) * math.sqrt(periods_per_year))


def pbo_cscv(M, n_blocks=10, metric=None):
    """M: (T, C) 的收益矩阵（T 个时期，C 个候选配置）。
    把 T 切成 n_blocks 段（偶数），取所有一半作样本内的组合：
    在样本内选出最好的配置，看它在样本外的相对排名 ω，λ = logit(ω)。
    PBO = λ ≤ 0 的比例。返回 (pbo, 明细)。"""
    M = np.asarray(M, float)
    M = M[:, np.isfinite(M).any(axis=0)]          # 全空的配置不计入
    T, C = M.shape
    if T < 2 * n_blocks:
        raise ValueError(f"时期数 {T} 太少，至少要 {2 * n_blocks}")
    if n_blocks % 2:
        raise ValueError("n_blocks 必须是偶数")
    if C < 2:
        raise ValueError("至少需要 2 个候选配置")
    metric = metric or (lambda x: np.nanmean(x, axis=0) / (np.nanstd(x, axis=0, ddof=1) + 1e-12))
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(n_blocks)]
    lambdas = []
    for comb in itertools.combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in comb])
        perf_is, perf_oos = metric(M[is_idx]), metric(M[oos_idx])
        perf_oos = np.where(np.isfinite(perf_oos), perf_oos, -np.inf)   # 样本外缺失按最差
        if not np.isfinite(perf_is).any():
            continue                                  # 这一划分样本内全缺失：跳过，计入 skipped
        best = int(np.nanargmax(perf_is))
        rank = (perf_oos < perf_oos[best]).sum() + 0.5 * ((perf_oos == perf_oos[best]).sum() - 1)
        omega = (rank + 1) / (C + 1)          # 相对排名，避免 0 和 1
        lambdas.append(math.log(omega / (1 - omega)))
    n_total = math.comb(n_blocks, n_blocks // 2)
    if not lambdas:
        raise ValueError("所有划分的样本内表现都缺失，无法计算 PBO")
    lam = np.array(lambdas)
    return float(np.mean(lam <= 0)), {"n_splits": len(lam), "skipped": n_total - len(lam),
                                      "lambda_median": float(np.median(lam))}


def expected_max_sharpe(n_trials, var_sr):
    """N 次独立试验下，纯噪声能达到的最大 Sharpe 的期望（同一频率口径）。"""
    if n_trials < 2:
        return 0.0
    a = _N.inv_cdf(1 - 1.0 / n_trials)
    b = _N.inv_cdf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe(returns, n_trials, var_sr_trials):
    """Deflated Sharpe Ratio：观测到的 Sharpe 超过“试了 n_trials 次的噪声最大值”的概率。
    returns：被选中策略的逐期收益（不年化）；var_sr_trials：各次试验的逐期 Sharpe 的方差。
    返回 (dsr ∈ [0,1], 明细)。dsr ≥ 0.95 才算在多重检验后仍显著。"""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 10:
        return np.nan, {"reason": "样本不足"}
    if np.std(r, ddof=1) < 1e-12:
        return np.nan, {"reason": "收益序列近似常数"}
    sr = float(np.mean(r) / np.std(r, ddof=1))
    z = (r - r.mean()) / r.std(ddof=0)
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    sr0 = expected_max_sharpe(n_trials, var_sr_trials)
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2, 1e-12))
    stat = (sr - sr0) * math.sqrt(T - 1) / denom
    return float(_N.cdf(stat)), {"sr_per_period": sr, "sr0": sr0, "skew": skew,
                                 "kurt": kurt, "T": T, "n_trials": n_trials}
