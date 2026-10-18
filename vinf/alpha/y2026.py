# -*- coding: utf-8 -*-
"""2026 年一次性检验（SO-20261018-01 第三节 4）：候选配置、打分、判定。**预登记延后**；只在本机由 Zcode 运行（scripts/y2026_run.py）。

- 配置：docs/Y2026_CONFIG.json。正式候选最多 3 个策略 + 2 条规则。策略名额（final_strategies）和持股上限（max_holdings）
  由用户在封存段检验和合成器结果出来后决定，留空就不运行；选中的策略必须是 frozen，conditional 的（SO-02 组合候选 ①）
  只有通过 2024–2025 封存段检验才能入选，没通过就让出名额；规则必须是 frozen；每个选中策略的 K ≤ max_holdings。
- 数据：2026-01-02..2026-10-16，只读一次（窗口前的数据一律不读：2024–2025 是封存段）。特征的回看期全部落在窗口内，
  所以第一个调仓日 = 窗口内第一个所有用到的特征都算得出来的交易日（按配置里因子的 lookback 计算，结果写进报告）。
- 策略判定（三条都满足 → 存活，否则淘汰，算不出 → 无法评估）：扣费后年化超额 > 0；逐日超额的 Newey-West t ≥ 2.0；
  任何一个季度的超额都不低于 −8%。基准 = benchmark_daily_open（同一股票池的主板等权，开盘到开盘，退市 −1，不扣费）。
- 规则判定：被规则剔除的组相对同期股票池的持有期超额 < 0，并且 NW t ≤ −2。
- “剔除头部 x% + 排雷层 + Top-K”变体：在基础分数上，先去掉股票池内分数最高的 x%（x 在配置里事先固定），再去掉
  排雷层标记的股票，剩下的按分数取前 K。
本模块只算统计量、不读数据；读数据和登记试验由运行脚本按预登记做。
"""
import hashlib
import json
import math
import os

import numpy as np

from . import benchmark as B
from . import evaluate as E

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "docs", "Y2026_CONFIG.json")
MAX_STRATEGIES, MAX_RULES = 3, 2
STATUSES = ("frozen", "pending", "conditional")


def _norm_bytes(path):
    with open(path, "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n")


def config_sha256(path=CONFIG_PATH):
    return hashlib.sha256(_norm_bytes(path)).hexdigest()


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for item in cfg["strategies"] + cfg["rules"]:
        if item.get("status") not in STATUSES:
            raise ValueError(f"{item.get('id')} 的 status {item.get('status')!r} 不在 {STATUSES} 里")
    for s in cfg["strategies"]:
        if s["kind"] == "drop_top_mine_topk":
            x = s.get("drop_top_pct")
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not 0 <= x < 100:
                raise ValueError(f"{s['id']}：drop_top_pct 必须是事先固定的一个数（0 ≤ x < 100），不能是列表或空")
    return cfg


def active(cfg, holdout_passed=False):
    """运行时用到的策略和规则（补充五第 3 条）：
    - final_strategies：用户定的最终名单（最多 3 个），留空就不运行；名单里的策略必须是 frozen，
      conditional 的（SO-02 组合候选 ①）只有封存段检验通过才能入选，没通过就拒绝（名额让出，由用户重定名单）；
    - max_holdings：用户定的持股上限，留空就不运行；每个入选策略的 K ≤ max_holdings；
    - 规则全部用上（最多 2 条），必须是 frozen。"""
    final = cfg.get("final_strategies")
    if not final:
        raise RuntimeError("最终策略名单（final_strategies）还没定：由用户在封存段检验和合成器结果出来后决定；不运行")
    cap = cfg.get("max_holdings")
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise RuntimeError("持股上限（max_holdings）还没定：由用户决定；不运行")
    if len(final) != len(set(final)) or len(final) > MAX_STRATEGIES or len(cfg["rules"]) > MAX_RULES:
        raise RuntimeError(f"正式候选最多 {MAX_STRATEGIES} 个策略 + {MAX_RULES} 条规则（现在 {len(final)} + {len(cfg['rules'])}）：不运行")
    by = {s["id"]: s for s in cfg["strategies"]}
    strat = []
    for sid in final:
        s = by.get(sid)
        if s is None:
            raise RuntimeError(f"名单里的 {sid} 不在配置里：不运行")
        if s["status"] == "pending":
            raise RuntimeError(f"名单里的 {sid} 还没冻结：不运行")
        if s["status"] == "conditional" and not holdout_passed:
            raise RuntimeError(f"{sid} 没有通过 2024–2025 封存段检验，不能入选（名额让出，由用户重定名单）：不运行")
        if int(s.get("K", 0)) > cap:
            raise RuntimeError(f"{sid} 的 K = {s.get('K')} 超过持股上限 {cap}：不运行")
        strat.append(s)
    pend = [r["id"] for r in cfg["rules"] if r["status"] != "frozen"]
    if pend:
        raise RuntimeError(f"规则 {pend} 还没冻结：不运行")
    return strat, list(cfg["rules"])


# ---------------- 打分 ----------------

def factor_score(base, name, direction):
    from . import library as L
    return direction * np.asarray(L.LIB_REGISTRY[name].compute(base), float)


def drop_top(score, U, pct):
    """每天在股票池内去掉分数最高的 pct%（向下取整只数；pct = 0 不去掉），被去掉的记 NaN。"""
    s = np.array(score, float, copy=True)
    if pct <= 0:
        return s
    for t in range(s.shape[0]):
        m = U[t] & np.isfinite(s[t])
        idx = np.flatnonzero(m)
        n = int(math.floor(len(idx) * pct / 100.0))
        if n:
            s[t, idx[np.argsort(-s[t, idx], kind="stable")[:n]]] = np.nan
    return s


def apply_mines(score, mine_mask):
    """排雷层标记的股票（T×N 布尔）记 NaN，不进入 Top-K。"""
    s = np.array(score, float, copy=True)
    s[np.asarray(mine_mask, bool)] = np.nan
    return s


def bottom_mask(score, U, frac):
    """每天股票池内分数最低的 frac（向下取整，至少 1 只）。"""
    out = np.zeros(score.shape, bool)
    for t in range(score.shape[0]):
        idx = np.flatnonzero(U[t] & np.isfinite(score[t]))
        if not len(idx):
            continue
        n = max(1, int(math.floor(len(idx) * frac)))
        out[t, idx[np.argsort(score[t, idx], kind="stable")[:n]]] = True
    return out


def mine_union(base, U, factors, frac):
    """L1：各因子（名字, 方向）最低 frac 的并集。"""
    m = np.zeros((base["T"], base["N"]), bool)
    for name, direction in factors:
        m |= bottom_mask(factor_score(base, name, direction), U, frac)
    return m


def first_usable(score, U, min_names=50):
    """第一个股票池内有至少 min_names 只股票分数有限的交易日（回看期都在窗口内，之前的日子算不出来）。"""
    for t in range(score.shape[0]):
        if (U[t] & np.isfinite(score[t])).sum() >= min_names:
            return t
    return None


# ---------------- 判定 ----------------

def _quarter(x):
    return f"{x[:4]}Q{(int(x[4:6]) - 1) // 3 + 1}"


def judge_strategy(base, score, H, K, U, bench, s0, s1, crit):
    daily, _, _ = B.portfolio_daily(base, score, int(H), int(K), s0, s1)
    ex = B.excess(daily, bench, s0, s1, crit["nw_lags"])
    q = B.excess_by_period(daily, bench, base["dates"], s0, s1, _quarter)
    vals = [ex["ann_excess"], ex["nw_t"]] + [v["excess"] for v in q.values()]
    if not q or any(v is None or not np.isfinite(v) for v in vals):
        verdict, cond = "无法评估", None
    else:
        cond = {"ann_excess_gt_0": bool(ex["ann_excess"] > crit["ann_excess_gt"]),
                "nw_t_ge_2": bool(ex["nw_t"] >= crit["nw_t_ge"]),
                "no_quarter_below_minus_8pct": bool(all(v["excess"] >= crit["quarter_excess_ge"] for v in q.values()))}
        verdict = "存活" if all(cond.values()) else "淘汰"
    return {"H": int(H), "K": int(K), "s0": int(s0), "ann_excess": ex["ann_excess"], "nw_t": ex["nw_t"],
            "candidate": ex["candidate"], "benchmark": ex["benchmark"], "by_quarter": q,
            "verdict": verdict, "conditions": cond}


def group_excess(base, mask, H, U, s0, s1, nw_lags):
    """被规则剔除的组（mask，T×N）相对同期股票池等权的持有期超额（不扣费）：调仓日从 s0 起每 H 天。"""
    H = int(H)
    fwd = E.forward_returns(base, H, seal_to=E.norm_dates(base["dates"])[s1 - 1])
    ex = []
    for t in range(s0, min(s1, base["T"] - 1), H):
        g = mask[t] & U[t] & np.isfinite(fwd[t])
        ok = U[t] & np.isfinite(fwd[t])
        if not g.any() or not ok.any():
            continue
        ex.append(float(fwd[t, g].mean() - fwd[t, ok].mean()))
    x = np.asarray(ex, float)
    lags = max(1, math.ceil(nw_lags / H))
    return {"periods": int(len(x)), "mean_excess": float(x.mean()) if len(x) else np.nan,
            "nw_t": float(E.newey_west_t(x, lags)) if len(x) >= 3 else np.nan, "nw_lags": lags}


def judge_rule(res, crit):
    m, t = res["mean_excess"], res["nw_t"]
    if not (np.isfinite(m) and np.isfinite(t)):
        return {**res, "verdict": "无法评估", "conditions": None}
    cond = {"bottom_excess_lt_0": bool(m < crit["bottom_excess_lt"]), "nw_t_le_minus_2": bool(t <= crit["nw_t_le"])}
    return {**res, "verdict": "存活" if all(cond.values()) else "淘汰", "conditions": cond}


def strategy_score(base, s, U, mines=None, composite=None):
    """一个策略的分数。single_factor：因子 × 方向；drop_top_mine_topk：基础分数去掉头部 x% 和排雷层标记的股票。"""
    if s["kind"] == "single_factor":
        return factor_score(base, s["factor"], s["direction"])
    if s["kind"] == "drop_top_mine_topk":
        if composite is None:
            raise RuntimeError(f"{s['id']}：没有基础分数 {s['base']}")
        sc = drop_top(composite, U, s["drop_top_pct"])
        return apply_mines(sc, mines) if mines is not None else sc
    raise NotImplementedError(f"{s['id']}：{s['kind']} 的打分还没写（预登记前补上）")


def run(base, cfg, strategies, rules, *, rule_masks=None, scores=None):
    """在已读入的 2026 年数据上算统计量。scores：{策略 id: 分数}（外部给的，例如合成总策略或 SO-02 候选 ①）；
    rule_masks：{规则 id: T×N 布尔}（外部给的，例如共识陷阱）。不登记试验（由运行脚本做）。"""
    d = E.norm_dates(base["dates"])
    lo, hi = cfg["window"]
    if d[0] < lo or d[-1] > hi:
        raise PermissionError(f"数据 {d[0]}..{d[-1]} 越出 {lo}..{hi}：停下")
    U = E.default_universe(base)
    bench = B.benchmark_daily_open(base, U)
    s1 = len(d)
    scores = dict(scores or {})
    masks = dict(rule_masks or {})
    for r in rules:
        if r["id"] not in masks:
            if r["kind"] != "mine_union":
                raise NotImplementedError(f"{r['id']}：{r['kind']} 的标记要由调用方给出")
            masks[r["id"]] = mine_union(base, U, [tuple(x) for x in r["factors"]], r["frac"])
    out = {"window": [lo, hi], "data": [d[0], d[-1]], "T": int(base["T"]), "N": int(base["N"]),
           "strategies": {}, "rules": {}}
    for s in strategies:
        if s["id"] not in scores:
            mines = masks.get(s.get("mine_layer")) if s.get("mine_layer") else None
            scores[s["id"]] = strategy_score(base, s, U, mines, scores.get(s.get("base")))
        sc = scores[s["id"]]
        s0 = first_usable(sc, U)
        if s0 is None or s1 - s0 < 3:
            out["strategies"][s["id"]] = {"verdict": "无法评估", "conditions": None, "s0": s0}
            continue
        out["strategies"][s["id"]] = {**judge_strategy(base, sc, s["H"], s["K"], U, bench, s0, s1,
                                                       cfg["criteria"]["strategy"]), "first_rebalance": d[s0]}
    for r in rules:
        m = masks[r["id"]]
        s0 = next((t for t in range(base["T"]) if (m[t] & U[t]).any()), None)
        if s0 is None:
            out["rules"][r["id"]] = {"verdict": "无法评估", "conditions": None}
            continue
        res = group_excess(base, m, r["H"], U, s0, s1, cfg["criteria"]["strategy"]["nw_lags"])
        out["rules"][r["id"]] = {**judge_rule(res, cfg["criteria"]["rule"]), "first_rebalance": d[s0]}
    return out
