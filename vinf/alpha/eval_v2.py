# -*- coding: utf-8 -*-
"""评估标准 V2（docs/EVAL_STANDARD_V2.md）：前 K 名组合扣费后相对主板等权基准的超额（全相位、最差相位）、
稳健收益（最优格 + 上下左右相邻格的最差相位最小值）、平台宽度、尖峰型，以及最低 10% 分组的超额（排雷能力）。

- 组合：PortfolioEngine（Engine2 默认执行口径与成本，主板），与第五阶段相同；K 可以取 5、10、20（20 只用于研究比较，
  超过生产的持股上限；每只资金变少时佣金最低 5 元会生效，成本按引擎原样计）。
- 基准：benchmark.benchmark_daily_open（同一股票池的主板等权，开盘到开盘，按入场前一交易日判池，退市 −1，不扣费）。
- 相位 p = 0..H−1：第一个调仓日 = 窗口起点后第 p 个交易日（Engine2 的 start_offset）。
本模块只算统计量，不登记试验；登记由调用方按预登记做。
"""
import math

import numpy as np

from . import benchmark as B
from . import evaluate as E

KS = (5, 10, 20)
NW_LAGS = B.NW_LAGS


def portfolio_returns(base, score, H, K, start, s1, engine=None):
    """前 K 名组合（第一个调仓日 = start）的逐日扣费后净值收益，长度 T，只在 (start, s1) 内有值。"""
    from .portfolio_engine import PortfolioEngine, PortfolioConfig
    from vinf.bt.engine2 import ExecConfig
    eng = engine or PortfolioEngine(base, ExecConfig(), PortfolioConfig())
    _, nav, _ = eng.run(score, int(H), int(K), "main", start_offset=int(start))
    nav = np.asarray(nav, float)
    out = np.full(len(nav), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[start + 1:s1] = nav[start + 1:s1] / nav[start:s1 - 1] - 1.0
    return out


def phase_excess(base, score, H, K, s0, s1, bench, phases=None):
    """每个相位的超额统计。返回 {"phases": [...], "worst": 最差相位的年化超额, "worst_phase": p, "mean": 平均年化超额,
    "mean_nw_t": 全部相位平均逐日超额序列的 NW t}。"""
    H = int(H)
    ps = list(range(H)) if phases is None else list(phases)
    rows, daily = [], []
    for p in ps:
        start = s0 + p
        if start + 2 >= s1:
            continue
        r = portfolio_returns(base, score, H, K, start, s1)
        ex = B.excess(r, bench, start, s1)
        rows.append({"phase": p, "ann_excess": ex["ann_excess"], "ann_return": ex["candidate"]["ann_return"],
                     "bench_ann": ex["benchmark"]["ann_return"], "nw_t": ex["nw_t"], "days": ex["days"]})
        d = np.full(len(r), np.nan)
        d[start + 1:s1] = r[start + 1:s1] - bench[start + 1:s1]
        daily.append(d)
    out = {"H": H, "K": int(K), "phases": rows}
    vals = [x["ann_excess"] for x in rows if np.isfinite(x["ann_excess"])]
    if not vals:
        out.update({"worst": np.nan, "worst_phase": None, "mean": np.nan, "mean_nw_t": np.nan})
        return out
    w = min(range(len(rows)), key=lambda i: rows[i]["ann_excess"] if np.isfinite(rows[i]["ann_excess"]) else np.inf)
    D = np.vstack(daily)
    cnt = np.isfinite(D).sum(axis=0)
    avg = np.where(cnt > 0, np.nansum(D, axis=0) / np.maximum(cnt, 1), np.nan)[s0 + 1:s1]   # 各相位平均（早期只有部分相位）
    out.update({"worst": float(rows[w]["ann_excess"]), "worst_phase": rows[w]["phase"], "mean": float(np.mean(vals)),
                "mean_nw_t": float(E.newey_west_t(avg, NW_LAGS)) if np.isfinite(avg).sum() > NW_LAGS + 2 else np.nan})
    return out


def topk_report(base, score, H, s0, s1, bench, ks=KS):
    """K = 5、10、20 各自的全相位结果。"""
    return {int(k): phase_excess(base, score, H, k, s0, s1, bench) for k in ks}


def bottom_decile(base, score, H, U, s0, s1, phase=0, frac=0.10):
    """被剔除的最低 frac 组相对同期股票池等权的持有期超额（排雷能力，不扣费）。调仓日 = s0 + phase 起每 H 天。"""
    H = int(H)
    fwd = E.forward_returns(base, H, seal_to=E.norm_dates(base["dates"])[s1 - 1])
    T = base["T"]
    ex = []
    for t in range(s0 + phase, min(s1, T - 1), H):
        if t + 1 + H >= T:
            continue
        m = U[t] & np.isfinite(score[t])
        ok = U[t] & np.isfinite(fwd[t])
        if m.sum() < 50 or not ok.any():
            continue
        idx = np.flatnonzero(m)
        order = idx[np.argsort(score[t, idx], kind="stable")]
        low = order[: max(1, int(math.floor(len(order) * frac)))]
        r = fwd[t, low]
        r = r[np.isfinite(r)]
        if not len(r):
            continue
        ex.append(float(r.mean() - fwd[t, ok].mean()))
    x = np.asarray(ex, float)
    lags = max(1, math.ceil(NW_LAGS / H))
    return {"H": H, "frac": frac, "phase": phase, "periods": int(len(x)),
            "mean_excess": float(x.mean()) if len(x) else np.nan,
            "neg_share": float((x < 0).mean()) if len(x) else np.nan,
            "nw_t": float(E.newey_west_t(x, lags)) if len(x) >= 10 else np.nan, "nw_lags": lags}


def mine_phases(base, score, H, U, s0, s1, frac):
    """排雷器的全相位结果：每个相位被剔除组的平均超额；最差相位 = 超额最高（最不负）的那个相位。"""
    rows = [bottom_decile(base, score, H, U, s0, s1, phase=p, frac=frac) for p in range(int(H))]
    vals = [x["mean_excess"] for x in rows if np.isfinite(x["mean_excess"])]
    return {"H": int(H), "frac": frac, "phases": rows, "worst": float(max(vals)) if vals else np.nan,
            "mean": float(np.mean(vals)) if vals else np.nan}


def robust(grid, sign=1):
    """grid：{(i, j): 最差相位超额}（i、j 是两条参数轴上的下标）。sign = +1：选股（越大越好）；sign = −1：排雷（越负越好，
    按 −值 计算后再还原）。返回：
    - best：最优格；best_value：最优格的值；
    - robust：最优格与上下左右相邻格（共 5 格，网格边上不足 5 格照实）的最差值（选股取最小，排雷取最大）；
    - plateau：这几格里“方向正确”（选股 > 0，排雷 < 0）的格数，cells：参与的格数；
    - neighbor_mean：相邻格（不含最优格）的平均值；
    - spike：尖峰型 = 最优格比相邻格平均值高出 50% 以上（按 sign 方向：v_best > m + 0.5·|m|）。
    缺失的格按最差处理。"""
    g = {k: (sign * v if v is not None and np.isfinite(v) else -np.inf) for k, v in grid.items()}
    fin = {k: v for k, v in g.items() if np.isfinite(v)}
    if not fin:
        return {"best": None, "best_value": np.nan, "robust": np.nan, "cells": 0, "plateau": 0,
                "neighbor_mean": np.nan, "spike": False}
    best = max(fin, key=lambda k: fin[k])
    i, j = best
    nbs = [c for c in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if c in g]
    cells = [best] + nbs
    vals = [g[c] for c in cells]
    nm = float(np.mean([g[c] for c in nbs])) if nbs else np.nan
    vb = fin[best]
    spike = bool(np.isfinite(nm) and vb > nm + 0.5 * abs(nm)) if nbs else True
    if np.isfinite(nm) and nm == 0 and vb > 0:
        spike = True
    return {"best": best, "best_value": float(sign * vb), "robust": float(sign * min(vals)), "cells": len(cells),
            "plateau": int(sum(1 for v in vals if v > 0)), "neighbor_mean": float(sign * nm) if np.isfinite(nm) else nm,
            "spike": spike}


PLATEAU_MIN = 3


def _window_ok(rob, sign, check_spike):
    if rob is None or rob.get("best") is None or not np.isfinite(rob.get("robust", np.nan)):
        return None
    good = rob["robust"] > 0 if sign > 0 else rob["robust"] < 0
    return bool(good and rob["plateau"] >= PLATEAU_MIN and not (check_spike and rob["spike"]))


def survives_selector(rob_w2, rob_w3):
    """选股（V2 第 4 节，审查方 10-18 03:35）：预登记指定的 K 下，W2 与 W3 两个窗口**分别**满足：稳健超额 > 0、
    平台宽度 ≥ 3/5、不是尖峰型。用 robust(grid, sign=+1) 的结果。"""
    a, b = _window_ok(rob_w2, +1, True), _window_ok(rob_w3, +1, True)
    if a is None or b is None:
        return "无法评估"
    return "存活" if a and b else "淘汰"


def survives_mine(rob_w2, rob_w3):
    """排雷（V2 第 4 节；审查方 10-18 补：与选股一致，不能是尖峰型）：在稳健剔除比例下，被剔除组相对股票池的最差相位超额
    在 W2 与 W3 都 < 0，平台宽度 ≥ 3/5，且不是尖峰型（最优格超额的绝对值不比相邻格平均值的绝对值高出 50% 以上）。
    用 robust(grid, sign=−1) 的结果（grid 的值是 mine_phases 的 worst；按 −值 计算，尖峰型的判定即按绝对值）。"""
    a, b = _window_ok(rob_w2, -1, True), _window_ok(rob_w3, -1, True)
    if a is None or b is None:
        return "无法评估"
    return "存活" if a and b else "淘汰"
