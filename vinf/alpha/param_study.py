# -*- coding: utf-8 -*-
"""R2：组合与执行层参数研究（事先登记网格 → 逐个配置回放 → 参数平原分析 → 与随机组合对照）。

规则（审查方 2026-10-11）：
- 参数网格事先登记，计入试验次数：运行前先按网格大小检查本周预算，再用 trials.register 登记整张网格
  （n_configs = 网格大小，params 里写完整网格和规格的哈希），之后才开始回放；
- 前推账户的配置（H30K10、等权、全换仓、无止盈止损、ExecConfig 默认）**只读**：它只作为对照基线出现在报告里，
  不进网格、不参与挑选、不计入试验；family 不能是 A1016（含 A1016_*），也不能是已登记前推起始日的家族；
- 新组合必须登记成新家族：family 必填，研究结果都记在这个家族名下。
数据段（D-R2-2）：只用设计期；2020–2021 为挑选段（参数平原、排序都只看这一段），2022–2023 为检查段（只报告）。
报告只核对稳健性，不构成显著性结论。
"""
import hashlib
import itertools
import json
import math

import numpy as np

from . import trials
from .evaluate import norm_dates
from .family_registry import load_forward_starts
from .portfolio_engine import PortfolioConfig, PortfolioEngine, metrics
from vinf.bt.engine2 import ExecConfig

PROD = {"H": 30, "K": 10, "weighting": "equal", "buffer": 1.0, "gap_skip": None, "take_profit": None,
        "stop_loss": None, "avoid_key": None, "avoid_exit": False, "regime_key": None, "regime_map": None,
        "risk_px_min": 2.0, "risk_mv_min_wan": 100_000.0}
PARAMS = tuple(PROD)
DESIGN_FROM, DESIGN_TO = "20200101", "20231229"
SELECT_END = "20211231"                   # 挑选段终点；之后到 DESIGN_TO 为检查段
PLATEAU_FRAC = 0.8                        # “平原”：夏普不低于最好配置的 80%
N_RANDOM = 50


def _is_forward_family(family, forward_path=None):
    return family == "A1016" or str(family).startswith("A1016_") or \
        family in load_forward_starts(forward_path)


def check_spec(spec, family, forward_path=None):
    """规格：{"grid": {参数: [取值, …]}, "fixed": {参数: 值}}。返回展开后的配置列表。"""
    if not family:
        raise ValueError("param_study 需要显式传 family（新组合必须登记成新家族）")
    if _is_forward_family(family, forward_path):
        raise PermissionError(f"family={family} 是前推账户的家族：前推配置只读，不准作为调参对象；请登记新家族")
    grid, fixed = dict(spec.get("grid") or {}), dict(spec.get("fixed") or {})
    unknown = (set(grid) | set(fixed)) - set(PARAMS)
    if unknown:
        raise ValueError(f"未知参数 {sorted(unknown)}；可调参数 {PARAMS}")
    if set(grid) & set(fixed):
        raise ValueError(f"参数同时出现在 grid 和 fixed：{sorted(set(grid) & set(fixed))}")
    for k, v in grid.items():
        if not isinstance(v, list) or len(v) < 2 or len(set(map(json.dumps, v))) != len(v):
            raise ValueError(f"grid[{k}] 必须是至少 2 个互不相同的取值")
    keys = sorted(grid)
    configs = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        c = dict(PROD)
        c.update(fixed)
        c.update(dict(zip(keys, combo)))
        configs.append(c)
    if not configs:
        raise ValueError("网格为空")
    for c in configs:
        _check_regime_map(c)
    if any(_same(c, PROD) for c in configs):
        raise ValueError("网格里包含前推账户的配置本身：它只作为只读对照基线出现，不能作为网格里的候选")
    return configs


def _check_regime_map(c):
    """regime_map（D-R3-3）：R3 综合状态 → 仓位的映射 [risk_on, neutral, risk_off]，每个在 [0, 1]；None = 默认
    1.0 / 0.8 / 0.5。只在 regime_key = "regime_r3" 时有意义（否则不同取值是同一个配置，白占试验次数），预热期 unknown 恒为 1.0。"""
    m = c.get("regime_map")
    if m is None:
        return
    if c.get("regime_key") != "regime_r3":
        raise ValueError("regime_map 只能和 regime_key = \"regime_r3\" 一起用")
    if not (isinstance(m, list) and len(m) == 3 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in m)):
        raise ValueError(f"regime_map 必须是 [risk_on, neutral, risk_off] 三个 [0, 1] 之间的数：{m!r}")


def regime_series(base, c):
    """配置的 regime_key 对应的仓位序列所在的 base（regime_r3 按 regime_map 从状态序列重算；其余原样）。"""
    if c.get("regime_key") != "regime_r3" or c.get("regime_map") is None:
        return base
    from . import regime as RG
    on, neu, off = c["regime_map"]
    m = {"risk_on": on, "neutral": neu, "risk_off": off, "unknown": RG.SPEC["exposure"]["unknown"]}
    return dict(base, regime_r3=np.array([float(m[x]) for x in base["regime_r3_state"]]))


def _same(a, b):
    return all(a.get(k) == b.get(k) for k in PARAMS)


def spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def run_config(base, score, c, pool="main"):
    cfg = ExecConfig(risk_px_min=c["risk_px_min"], risk_mv_min_wan=c["risk_mv_min_wan"])
    pc = PortfolioConfig(weighting=c["weighting"], buffer=c["buffer"], gap_skip=c["gap_skip"],
                         take_profit=c["take_profit"], stop_loss=c["stop_loss"], avoid_key=c["avoid_key"],
                         avoid_exit=c["avoid_exit"], regime_key=c["regime_key"])
    eng = PortfolioEngine(regime_series(base, c), cfg, pc)
    _, nav, trades = eng.run(score, int(c["H"]), int(c["K"]), pool)
    return nav, eng.rebalances


def _segments(dates):
    d = np.array(norm_dates(dates))
    sel_end = int(np.searchsorted(d, SELECT_END, side="right"))
    return {"select": (0, sel_end), "check": (sel_end, len(d))}


def plateau(results, grid):
    """参数平原分析（只看挑选段的夏普）：
    - 每个参数各取值的夏普中位数、最小值（边际表）；
    - 最好配置的邻居（只改一个参数、移到相邻取值）夏普中位数 / 最好配置夏普；
    - 夏普不低于最好配置 80% 的配置占比。"""
    keys = sorted(grid)
    sh = np.array([r["select"]["sharpe"] for r in results], float)
    ok = np.isfinite(sh)
    out = {"marginal": {}, "best": None, "neighbor_ratio": np.nan, "plateau_share": np.nan}
    for k in keys:
        rows = {}
        for v in grid[k]:
            vals = sh[[i for i, r in enumerate(results) if r["config"][k] == v and ok[i]]]
            rows[json.dumps(v)] = {"median": float(np.median(vals)) if len(vals) else np.nan,
                                   "min": float(np.min(vals)) if len(vals) else np.nan, "n": int(len(vals))}
        out["marginal"][k] = rows
    if not ok.any():
        return out
    bi = int(np.nanargmax(np.where(ok, sh, -np.inf)))
    best = results[bi]["config"]
    nb = []
    for i, r in enumerate(results):
        diff = [k for k in keys if r["config"][k] != best[k]]
        if len(diff) == 1:
            k = diff[0]
            pos = [json.dumps(v) for v in grid[k]]
            if abs(pos.index(json.dumps(r["config"][k])) - pos.index(json.dumps(best[k]))) == 1 and ok[i]:
                nb.append(sh[i])
    out["best"] = {"index": bi, "config": best, "sharpe": float(sh[bi])}
    out["neighbor_ratio"] = float(np.median(nb) / sh[bi]) if nb and sh[bi] > 0 else np.nan
    out["n_neighbors"] = len(nb)
    out["plateau_share"] = float(np.mean(sh[ok] >= PLATEAU_FRAC * sh[bi])) if sh[bi] > 0 else np.nan
    return out


def random_compare(base, c, segs, n_random=N_RANDOM, seed=0, pool="main"):
    """同一配置、同一时期，用 n_random 组逐日独立的随机分数回放，得到各段夏普的分布。"""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in segs}
    for _ in range(n_random):
        sc = rng.standard_normal((base["T"], base["N"]))
        nav, reb = run_config(base, sc, c, pool)
        for k, (a, b) in segs.items():
            out[k].append(metrics(nav, ExecConfig().capital, start=a, end=b)["sharpe"])
    return {k: np.array(v, float) for k, v in out.items()}


def _pct(dist, x):
    d = dist[np.isfinite(dist)]
    return float(np.mean(d < x)) if len(d) and np.isfinite(x) else np.nan


def run_study(base, score, spec, *, family, start_order, trials_path=None, forward_path=None,
              n_random=N_RANDOM, seed=0, pool="main"):
    """完整的参数研究。score：(T, N) 分数网格（调用方事先定好，例如某个登记过的特征或模型分数）。"""
    from .research_pipeline import check_start_order
    start_order = check_start_order(start_order)
    configs = check_spec(spec, family, forward_path)
    d = norm_dates(base["dates"])
    if d[0] < DESIGN_FROM or d[-1] > DESIGN_TO:
        raise PermissionError(f"base 的日期 {d[0]}..{d[-1]} 超出设计期 {DESIGN_FROM}..{DESIGN_TO}")
    if d[0] > SELECT_END or d[-1] <= SELECT_END:
        raise ValueError("base 没有同时覆盖挑选段（≤ 20211231）和检查段")
    from vinf.research.protocol import EXPERIMENTS_P
    tpath = trials_path or EXPERIMENTS_P
    used = trials.check_budget(tpath, len(configs), family)            # 先查预算
    h = spec_hash(spec)
    trials.register("param_study", family, f"grid_{h}",                 # 再登记整张网格，之后才回放
                    {"grid": spec.get("grid"), "fixed": spec.get("fixed"), "spec_hash": h,
                     "start_order": start_order, "n_random": n_random},
                    d[0], d[-1], {"stage": "preregistered"}, n_configs=len(configs),
                    _fallback_path=trials_path)
    segs = _segments(base["dates"])
    cap = ExecConfig().capital
    results = []
    for c in configs:
        nav, reb = run_config(base, score, c, pool)
        results.append({"config": c, **{k: metrics(nav, cap, reb, c["K"], a, b) for k, (a, b) in segs.items()}})
    prod_nav, prod_reb = run_config(base, score, PROD, pool)              # 只读对照基线，不计入试验
    prod = {"config": PROD, **{k: metrics(prod_nav, cap, prod_reb, PROD["K"], a, b) for k, (a, b) in segs.items()}}
    pl = plateau(results, spec.get("grid") or {})
    compare = {}
    picks = {"best_select": pl["best"]["config"] if pl["best"] else None, "prod_baseline": PROD}
    for name, c in picks.items():
        if c is None:
            continue
        dist = random_compare(base, c, segs, n_random=n_random, seed=seed, pool=pool)
        ref = prod if name == "prod_baseline" else results[pl["best"]["index"]]
        compare[name] = {k: {"sharpe": ref[k]["sharpe"], "random_median": float(np.nanmedian(dist[k])),
                             "random_p95": float(np.nanquantile(dist[k], 0.95)),
                             "percentile": _pct(dist[k], ref[k]["sharpe"])} for k in segs}
    return {"family": family, "start_order": start_order, "spec": spec, "spec_hash": h,
            "n_configs": len(configs), "budget": {"used_before": used, "weekly": trials.WEEKLY_BUDGET},
            "segments": {k: [d[a], d[b - 1]] for k, (a, b) in segs.items()},
            "results": results, "prod_baseline": prod, "plateau": pl, "random": compare, "n_random": n_random}


BUFFER_TRUNC = 2.0      # ExecConfig().bench_mult：保留区 ceil(K × buffer) 超过候选名单长度 bench_mult × K 时被截断（补充十八）


def to_markdown(rep):
    def f(v, n=3):
        return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{n}f}"
    grid = rep["spec"].get("grid") or {}
    keys = sorted(grid)
    L = [f"# 组合与执行层参数研究（family={rep['family']}，开工令 {rep['start_order']}）", "",
         f"- 网格 {rep['n_configs']} 个配置（事先登记，规格哈希 {rep['spec_hash']}，计入试验）；"
         f"随机对照 {rep['n_random']} 组",
         f"- 挑选段 {rep['segments']['select'][0]}..{rep['segments']['select'][1]}（平原分析、排序只看这一段）；"
         f"检查段 {rep['segments']['check'][0]}..{rep['segments']['check'][1]}（只报告）",
         "- 前推账户配置（H30K10）只作只读对照基线，不进网格、不参与挑选",
         "- **本报告只检查参数稳健性，不构成显著性结论。**", ""]
    trunc = sorted({float(r["config"].get("buffer", 1.0)) for r in rep["results"]
                    if float(r["config"].get("buffer", 1.0)) > BUFFER_TRUNC})
    if trunc:
        L += [f"- **注意（补充十八）：buffer > {BUFFER_TRUNC:g} 的配置（{trunc}），缓冲区被截断到前 20 名**——Engine2 的候选名单"
              f"只有前 bench_mult × K 名（默认 2K，K = 10 时为前 20 名），保留区实际看不到候选名单以外的股票；这些结果暂不重跑。", ""]
    L += [
         "## 1 全部配置", "",
         "| " + " | ".join(keys) + " | 挑选段夏普 | 挑选段年化 | 挑选段回撤 | 换手 | 检查段夏普 | 检查段年化 |",
         "|" + "---|" * (len(keys) + 6)]
    for r in rep["results"]:
        s, c = r["select"], r["check"]
        L.append("| " + " | ".join(str(r["config"][k]) for k in keys) +
                 f" | {f(s['sharpe'], 2)} | {f(s['ann_return'])} | {f(s['max_dd'])} | {f(s.get('turnover'), 2)}"
                 f" | {f(c['sharpe'], 2)} | {f(c['ann_return'])} |")
    p = rep["prod_baseline"]
    L += ["", f"前推配置（只读基线）：挑选段夏普 {f(p['select']['sharpe'], 2)}，检查段夏普 {f(p['check']['sharpe'], 2)}",
          "", "## 2 参数平原（挑选段夏普）", ""]
    pl = rep["plateau"]
    for k in keys:
        L.append(f"- {k}：" + "；".join(f"{v} → 中位 {f(x['median'], 2)}，最低 {f(x['min'], 2)}"
                                       for v, x in pl["marginal"][k].items()))
    if pl["best"]:
        L += [f"- 挑选段最好的配置：{ {k: pl['best']['config'][k] for k in keys} }，夏普 {f(pl['best']['sharpe'], 2)}",
              f"- 相邻配置夏普中位数 / 最好配置：{f(pl['neighbor_ratio'], 2)}（{pl.get('n_neighbors', 0)} 个邻居）；"
              f"夏普不低于最好配置 {int(PLATEAU_FRAC * 100)}% 的配置占比：{f(pl['plateau_share'], 2)}",
              "- 比值接近 1、占比高说明是平原；比值低、占比低说明最好配置是孤峰，换个参数就失效。"]
    L += ["", "## 3 与随机组合对照（同一配置、同一时期，随机分数）", "",
          "| 对象 | 段 | 夏普 | 随机中位数 | 随机 95% | 分位 |", "|---|---|---|---|---|---|"]
    for name, segs in rep["random"].items():
        for k, x in segs.items():
            L.append(f"| {name} | {k} | {f(x['sharpe'], 2)} | {f(x['random_median'], 2)} | "
                     f"{f(x['random_p95'], 2)} | {f(x['percentile'], 2)} |")
    return "\n".join(L) + "\n"


# ---------------- 回避层与市场状态（事先写定，供网格引用） ----------------
AVOID_LAYERS = {
    # E8：已公告、近期解禁比例 ≥ 5%（占流通盘）
    "avoid_e8_unlock": lambda b: np.nan_to_num(np.asarray(b["unlock_ahead_ratio"], float)) >= 5.0,
    # E13：5 个交易日内深度折价大宗交易 ≥ 2 笔（与 events_market.e13_events 的条件相同）
    "avoid_e13_block": lambda b: _rsum(b["ev_block_deep_n"], 5) >= 2,
}


def _rsum(x, w):
    import pandas as pd
    return pd.DataFrame(np.nan_to_num(np.asarray(x, float))).rolling(w, min_periods=1).sum().to_numpy()


def add_layers(base, *, family=None, regime_thresholds=None):
    """按 base 里已有的网格补上回避层（布尔 (T, N)）和市场状态序列（长度 T）。缺输入的层跳过。
    R3：给了 family，且市场状态阈值已冻结（或传了 regime_thresholds）时，另补 regime_r3（R3 综合状态对应的仓位）。"""
    from .portfolio_engine import regime_exposure
    added = []
    for k, fn in AVOID_LAYERS.items():
        try:
            base[k] = np.asarray(fn(base), bool)
            added.append(k)
        except KeyError:
            continue
    base["regime_ma60"] = regime_exposure(base, ma=60, low=0.5)
    added.append("regime_ma60")
    if family:
        from . import regime as RG
        th = regime_thresholds if regime_thresholds is not None else RG.load_thresholds()
        if th:
            lab = RG.regime_labels(base, family=family, thresholds=th)
            base["regime_r3_state"] = lab["regime"].to_numpy(object)       # 状态序列（regime_map 网格用）
            base["regime_r3"] = RG.exposure(lab)                            # 默认映射 1.0 / 0.8 / 0.5
            added.append("regime_r3")
    return added
