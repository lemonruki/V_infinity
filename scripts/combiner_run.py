# -*- coding: utf-8 -*-
"""合成器（三.1）与冲突矩阵（三.0）的描述性运行。**需要 Zcode 在本机运行**（快照 v3：横截面排名用全 A 股、不含北交所，
交易只在主板）。不登记试验；ZSCAN 名单在 2020–2025 全样本上挑出，结果全部是样本内，只用来检查代码、不作为证据。

    python scripts/combiner_run.py --snapshot <快照 v3 目录> --family combiner_desc_v1 \
        [--corr-threshold 0.6] [--mine-frac-L1 x] [--out review/outbox/COMBINER_DESC.md]

配置 docs/COMBINER_CONFIG.json（在看任何 W2、W3 结果之前提交）。配置里还是 pending 的数值必须在命令行显式给出，
给出的值记进报告（不静默用默认值）。步骤：
1. 名单：选股 = EXCESS_FLOORS.md 主表，方向 = SURVIVORS_SPEC.md；排雷 = MINE_ROSTER.md v2 主列，各按自己的占池比例切；
2. 冲突矩阵（三.0）：每个选股因子（K = 10，用各自的 H*）× 每个排雷器，W2、W3 各算一次，按“有益”规则判定；
3. 合成层：W2 上的截面相关分组（average linkage，阈值事先给定），组内等权、组间等权；
4. 合成总策略的持有期 H 按补充十一的规则在 W2 上选（K = 10 的最差相位超额为指标），W3 只报告；
5. 排雷层：对合成总策略本身按“有益”规则挑选排雷器（配置里的提议，pending）；
6. 报告：W2、W3 上 K = 5、10、20、30 的全相位超额（EVAL_STANDARD_V2），分段曲线（每 50 名到 1200 名，超额口径）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "COMBINER_DESC.md")


def load_v3(path, family):
    """快照 v3（MANIFEST 校验）：含只用于排名的创业板、科创板股票（排名用），交易股票池只有主板（default_universe）。"""
    import research_run as RR
    from vinf.data import snapshot as S
    m = S.verify(path)
    if int(m.get("format", 1)) < 3:
        raise ValueError("合成器的横截面排名要用全 A 股：需要快照 v3")
    base = S.load_base(path, family, manifest=m, include_rank_only=True)
    con = S.connect(path, manifest=m)
    try:
        RR.add_pit_grids(base, con, family, skip_tables=tuple(m.get("missing_tables") or ()))
    finally:
        con.close()
    return base


def resolve(cfg, overrides):
    """配置里 pending 的数值：必须由命令行给出。返回 (取值, 记录)。"""
    vals, used = {}, {}
    for key, path, cli in (("corr_threshold", ("combiner", "corr_threshold"), "corr_threshold"),):
        v = cfg[path[0]][path[1]]
        if isinstance(v, str) and v.startswith("pending"):
            if overrides.get(cli) is None:
                raise SystemExit(f"配置里 {'.'.join(path)} 还是 pending：用 --{cli.replace('_', '-')} 显式给出（审查方确认的值）")
            v = overrides[cli]
            used[key] = {"value": v, "source": "命令行（配置 pending）"}
        vals[key] = float(v)
    return vals, used


def run(base, cfg, *, corr_threshold, selectors=None, mines=None, directions=None, progress=None):
    from vinf.alpha import benchmark as B
    from vinf.alpha import combiner as C
    from vinf.alpha import eval_v2 as V
    from vinf.alpha import evaluate as E
    C.check_hooks(cfg.get("hooks"))
    d = E.norm_dates(base["dates"])
    if d[-1] > "20231229":
        raise PermissionError("只用设计期（≤ 20231229）")
    U = E.default_universe(base)
    bench = B.benchmark_daily_open(base, U)
    win = {k: B.window_idx(base["dates"], *v) for k, v in cfg["windows"].items()}
    selectors = C.parse_selectors() if selectors is None else selectors
    directions = C.parse_directions() if directions is None else directions
    mines = C.parse_mines() if mines is None else mines
    miss = [n for n, _ in selectors if n not in directions]
    if miss:
        raise KeyError(f"SURVIVORS_SPEC 里没有这些选股因子的方向：{miss}")
    scores = {n: C.factor_score(base, n, directions[n]) for n, _ in selectors}
    mine_masks = {n: C.bottom_mask(C.factor_score(base, n, directions.get(n, 1)), U, frac) for n, _, _, frac in mines}
    out = {"windows": cfg["windows"], "n_selectors": len(selectors), "n_mines": len(mines), "conflict": {}, "pairing": {}}
    # 三.0 冲突矩阵
    Kc = cfg["conflict_matrix"]["K"]
    for n, H in selectors:
        out["conflict"][n] = {}
        for m in mine_masks:
            cells = {w: C.conflict_cell(base, scores[n], H, mine_masks[m], U, *win[w], K=Kc) for w in ("W2", "W3")}
            out["conflict"][n][m] = {**cells, "beneficial": C.beneficial(cells.values())}
        out["pairing"][n] = [m for m, v in out["conflict"][n].items() if v["beneficial"]]
        if progress:
            progress("conflict", n)
    # 三.1 合成层
    names, Cm = C.rank_corr(scores, U, *win["W2"])
    groups = C.group_by_corr(names, Cm, corr_threshold)
    comp = C.composite(scores, groups, U)
    out["groups"] = groups
    grid = cfg["combiner"]["composite_H_grid"]
    w2 = [V.phase_excess(base, comp, h, 10, *win["W2"], bench)["worst"] for h in grid]
    H, why = C.pick_param(grid, w2)
    out["composite_H"] = {"grid": grid, "w2_worst_excess_k10": w2, "picked": H, "rule": why}
    if H is None:
        out["verdict_note"] = "W2 上没有正的最差相位超额：按规则不选 H，后面不算"
        return out
    # 排雷层：对合成总策略本身按“有益”规则挑选
    comp_cells = {m: {w: C.conflict_cell(base, comp, H, mine_masks[m], U, *win[w], K=Kc) for w in ("W2", "W3")}
                  for m in mine_masks}
    chosen = [m for m, cells in comp_cells.items() if C.beneficial(cells.values())]
    out["composite_mines"] = {"chosen": chosen, "cells": comp_cells}
    layer = np.zeros(U.shape, bool)
    for m in chosen:
        layer |= mine_masks[m]
    final = C.holding_score(comp, layer if chosen else None, cfg.get("hooks"))
    C.exposure(base["T"], cfg.get("hooks"))
    out["report"] = {}
    for w in ("W2", "W3"):
        s0, s1 = win[w]
        out["report"][w] = {"topk": {int(k): V.phase_excess(base, final, H, int(k), s0, s1, bench)
                                     for k in cfg["combiner"]["Ks"]},
                            "segments": C.segment_curve(base, final, H, U, s0, s1, **cfg["combiner"]["segment_curve"])}
    return out


def _p(v):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.2f}%"


def to_markdown(out):
    L = ["# 合成器（三.1）与冲突矩阵（三.0）描述性结果（样本内，只用来检查代码，不作为证据）", "",
         f"- 选股 {out['n_selectors']} 条，排雷 {out['n_mines']} 条；窗口 {out['windows']}；不登记试验。",
         f"- 配置里 pending、由命令行给出的值：{json.dumps(out.get('overrides', {}), ensure_ascii=False)}。", "",
         "## 三.0 每个选股因子的有益排雷器（K = 10）", "", "| 选股因子 | 有益的排雷器 |", "|---|---|"]
    for n, ms in out["pairing"].items():
        L.append(f"| {n} | {', '.join(ms) or '—'} |")
    L += ["", "## 三.1 合成层", "", f"- W2 截面相关分组：{len(out['groups'])} 组。",
          f"- 合成总策略的 H：网格 {out['composite_H']['grid']}，W2 上 K = 10 的最差相位超额 "
          + ", ".join(_p(v) for v in out["composite_H"]["w2_worst_excess_k10"])
          + f"；按补充十一规则选 **{out['composite_H']['picked']}**（{out['composite_H']['rule']}）。"]
    if "report" not in out:
        L.append(f"- {out.get('verdict_note')}")
        return "\n".join(L) + "\n"
    L += [f"- 合成总策略的排雷层：{', '.join(out['composite_mines']['chosen']) or '无'}。", ""]
    for w, r in out["report"].items():
        L += [f"## {w}", "", "| K | 平均年化超额 | 最差相位年化超额 | 最差相位 |", "|---|---|---|---|"]
        for k, x in r["topk"].items():
            L.append(f"| {k} | {_p(x['mean'])} | {_p(x['worst'])} | {x['worst_phase']} |")
        L += ["", "| 名次 | 平均持有期超额 | NW t | 期数 |", "|---|---|---|---|"]
        for s in r["segments"]:
            t = "—" if not np.isfinite(s["nw_t"]) else f"{s['nw_t']:.2f}"
            L.append(f"| {s['from']}–{s['to']} | {_p(s['mean_excess'])} | {t} | {s['periods']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None, loader=None, **kw):
    ap = argparse.ArgumentParser(description="合成器描述性运行（本机，快照 v3）")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--corr-threshold", type=float, default=None)
    ap.add_argument("--selectors", default="", help="只用这些选股因子（逗号分隔，名字须在 EXCESS_FLOORS 主表里）；默认全部")
    ap.add_argument("--mines", default="", help="只用这些排雷器（逗号分隔，名字须在 MINE_ROSTER 主列里）；默认全部")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    from vinf.alpha import combiner as C
    cfg = C.load_config()
    vals, used = resolve(cfg, {"corr_threshold": a.corr_threshold})
    kw = dict(kw)
    for opt, full, key in ((a.selectors, C.parse_selectors(), "selectors"), (a.mines, C.parse_mines(), "mines")):
        want = [x.strip() for x in opt.split(",") if x.strip()]
        if want:
            have = {row[0] for row in full}
            miss = sorted(set(want) - have)
            if miss:
                raise SystemExit(f"--{key} 里有名单之外的名字：{miss}")
            kw[key] = [row for row in full if row[0] in set(want)]
            used[key] = {"value": want, "source": "命令行（只跑名单的一部分）"}
    base = (loader or load_v3)(a.snapshot, a.family)
    t0 = time.time()
    out = run(base, cfg, corr_threshold=vals["corr_threshold"],
              progress=lambda s, n: print(f"[combiner] {s} {n} {time.time() - t0:.0f}s", flush=True), **kw)
    out["overrides"] = used
    md = to_markdown(out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(out), fh, ensure_ascii=False, indent=1)
    print(md, flush=True)
    return out


if __name__ == "__main__":
    main()
    sys.exit(0)
