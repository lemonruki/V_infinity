# -*- coding: utf-8 -*-
"""合成器（三.1）与冲突矩阵（三.0）的描述性运行，按 R-20261018-03。**需要 Zcode 在本机运行**；云端只用合成数据测通。
不登记试验；ZSCAN 名单在 2020–2025 全样本上挑出，结果全部是样本内，只用来检查代码、不作为证据。

    python scripts/combiner_run.py --family combiner_desc_v1 [--source local | --snapshot <快照 v3 目录>] \
        [--out review/outbox/COMBINER_DESC.md] [--selectors a,b] [--mines x,y] [--skip-hooks]

配置 docs/COMBINER_CONFIG.json（所有参数在看 W3 结果之前写定，R-20261018-02）。数据：--source local（默认）用与 ZSCAN 相同的
本机加载路径（scripts/zscan_lib_run.load_base_grid，到 20231229），截面排名用全 A 股去北交所、交易只在主板（裁定第 8 条）；
--snapshot 用快照 v3（需要 #31 的 include_rank_only）。步骤：
1. 名单：选股 = SURVIVORS_SPEC 第一节全部 52 条（H* 取 EXCESS_FLOORS 主表，两份必须一致），方向 = frozen.get(名字, +1)（补充二十六，与 ZSCAN 相同）；
   排雷 = L1（固定）+ MINE_ROSTER v2 主列，各按自己的占池比例切；
2. 冲突矩阵（三.0）：每个选股因子（K = 10，用各自的 H*）× 每个排雷器（含 L1），W2、W3 各算一次，按“有益”规则判定；
3. 合成层：W2 上的截面相关分组（|Spearman| ≥ 0.6，average linkage），组内等权、组间等权；L1 剔除；
4. H：对 K = 10、20、30 分别按参数规则在 W2 上选（指标 = 该 K 的最差相位超额），W3 只报告；K = 5 用 K = 10 的 H；
5. 排雷层：对合成总策略本身按“有益”规则挑 MINE_ROSTER 排雷器（K = 10、H = K10 的 H）；
6. 报告：W2、W3 上 K = 5、10、20、30 的全相位超额，分段曲线（每 50 名到 1200 名）；
7. E35–E37（各带对照组）与 E38（只描述，R3 熊市状态分段），K = 10、H = K10 的 H；E37 的 N 只在 W2 上按参数规则选
   （R-20261018-05：E37 没有持有期上限；E36 买不进的按排名往下替补，前 30 名里找不到就空仓）。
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
DESIGN_END = "20231229"


def load_local(family):
    """与 ZSCAN 相同的本机加载路径（S10 守卫：research_engine.load_base 截到 20231229），含 PIT 扩展网格（sw_l1 等）。
    scripts/zscan_conc_run.load_base（Zcode d7269f5 提交的 ZSCAN 加载器）走的是同一条路径：research_engine.load_base
    （股票清单是全 A 股，只剔除 .BJ）→ engine2.augment_base（补 board：68→0、30→1、其余→2）→ research_run.add_pit_grids；
    它把 family 写死成 zscan_v1，这里用调用方给的 family，所以不直接调用它。
    批次3 的 bb_* 特征要用龙虎榜网格：load_base_grid 只在 family = zscan_v1 且 B3_ATTACH=1 时挂，这里显式传 family 挂上。"""
    import zscan_lib_run as Z
    from vinf.alpha.zscan_batch3 import attach_grids
    base = Z.load_base_grid(family=family, end=DESIGN_END, add_index=False)
    attach_grids(base, family)
    return base


def load_v3(path, family):
    """快照 v3（MANIFEST 校验）：含只用于排名的创业板、科创板股票，交易股票池只有主板。"""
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


def resolve(cfg):
    """配置里不能再有 pending 的数值（R-20261018-03 已全部裁定）；pending 的只允许是要 Zcode 或审查方确认的说明项。"""
    v = cfg["combiner"]["corr_threshold"]
    if isinstance(v, str):
        raise SystemExit(f"配置里 combiner.corr_threshold 还是 {v!r}：R-20261018-03 第 4 条已定为 0.6")
    frac = cfg["conflict_matrix"]["rules"]["L1"]["frac"]
    if isinstance(frac, str):
        raise SystemExit("配置里 L1.frac 还是 pending：R-20261018-03 第 7 条已定为 0.10")
    return {"corr_threshold": float(v), "l1_frac": float(frac)}


def _pick_H(base, score, grid, K, win, bench):
    from vinf.alpha import combiner as C
    from vinf.alpha import eval_v2 as V
    w2 = [V.phase_excess(base, score, h, K, *win, bench)["worst"] for h in grid]
    H, why = C.pick_param(grid, w2)
    return {"K": K, "grid": grid, "w2_worst_excess": w2, "picked": H, "rule": why}


def run_hooks(base, cfg, final, H, U, win, bench, progress=None, family=None):
    """E35–E37（各带对照组）、E38（只描述）。final = 排雷层之后的合成分；H = K10 选出的持有期。"""
    from vinf.alpha import combiner as C
    from vinf.alpha import holding_layer as HL
    hk = cfg["hooks"]
    C.check_hooks(hk)
    out = {"H": H, "industry_note": HL.SW_NOTE if "sw_l1" in base else "base 里没有 sw_l1：行业全记 NA"}
    windows = ("W2", "W3")
    s_min, s_max = min(win[w][0] for w in windows), max(win[w][1] for w in windows)

    def stats(score, K=10, **kw):
        return {w: HL.phase_stats(base, score, H, K, *win[w], bench, **kw) for w in windows}

    top10 = stats(final)
    e = hk.get("E35_stratified_replication", {})
    if e.get("enabled"):
        K = int(e["K"])
        buy = HL.buyable_next(base)                              # 补充十八：同层替补，找不到就空仓
        grid = HL.pick_grid(final, U, HL.e35_picks(base, final, U, s_min, s_max, K=K, mv_buckets=e["mv_buckets"],
                                                   buyable=buy), fallback=False)
        main = stats(grid, K)
        rnd = []
        for seed in e["control_seeds"]:
            rng = np.random.default_rng(int(seed))
            g = HL.pick_grid(final, U, HL.e35_picks(base, final, U, s_min, s_max, K=K, mv_buckets=e["mv_buckets"], rng=rng,
                                                    buyable=buy), fallback=False)
            rnd.append(stats(g, K))
            if progress:
                progress("E35 随机对照", seed)
        med = {w: float(np.nanmedian([r[w]["worst"] for r in rnd])) for w in windows}
        out["E35"] = {"strategy": main, "control_random_median_worst": med,
                      "control_random_worst": {w: [r[w]["worst"] for r in rnd] for w in windows},
                      "above_random_median": {w: bool(np.isfinite(main[w]["worst"]) and main[w]["worst"] > med[w])
                                              for w in windows}}
    e = hk.get("E36_preselect_then_diversify", {})
    if e.get("enabled"):
        picks = HL.e36_picks(base, final, U, s_min, s_max, preselect=e["preselect"], pick=e["pick"],
                             max_corr=e["max_corr"], corr_window=e["corr_window"],
                             max_per_industry=e["max_per_industry"], min_obs=e["corr_min_obs"],
                             buyable=HL.buyable_next(base))
        short = [t for t, v in picks.items() if len(v) < e["pick"]]
        out["E36"] = {"strategy": stats(HL.pick_grid(final, U, picks, fallback=False), e["pick"]),
                      "control_top10": top10, "control_top30_equal": stats(final, e["preselect"]),
                      "days_short_of_pick": len(short)}
        if progress:
            progress("E36", "done")
    e = hk.get("E37_holding_buffer", {})
    if e.get("enabled"):
        K = int(e["enter_rank"])
        if e.get("stack_on", "composite") != "composite":
            raise NotImplementedError("E37 目前只叠加在合成总策略的前 10 名上（stack_on = composite）")
        grid_n = list(e["exit_rank_grid"])
        net = {n: stats(final, K, buffer=n / K) for n in grid_n}
        w2 = [net[n]["W2"]["worst"] for n in grid_n]
        from vinf.alpha.combiner import pick_param
        N, why = pick_param(grid_n, w2)
        rows = {}
        for n in grid_n:
            rows[n] = {"net": net[n], "gross": stats(final, K, buffer=n / K, gross=True)}
        out["E37"] = {"grid": grid_n, "w2_net_worst": w2, "picked_exit_rank": N, "rule": why, "by_exit_rank": rows,
                      "control_no_buffer": {"net": top10, "gross": stats(final, K, gross=True)}}
        if progress:
            progress("E37", "done")
    e = hk.get("E38_defense_switch", {})
    if e.get("enabled"):
        d = HL.defense_score(base, U, e.get("vol_window", 60))
        res = {"defense_top10": stats(d)}
        key = e.get("trigger")
        flag = None
        if key == "R3_risk_off":
            flag = HL.r3_bear_flag(base, family)
        elif isinstance(key, str) and key in base:
            flag = np.asarray(base[key], bool)
        if flag is not None:
            res["trigger"] = key
            res["trigger_days"] = {w: int(flag[win[w][0]:win[w][1]].sum()) for w in windows}
            res["split"] = {w: {"composite": HL.split_by_flag(HL.daily_excess(base, final, H, 10, *win[w], bench), flag, *win[w]),
                                "defense": HL.split_by_flag(HL.daily_excess(base, d, H, 10, *win[w], bench), flag, *win[w])}
                            for w in windows}
        else:
            res["split"] = None
            res["note"] = f"触发条件 {key!r} 认不出：只报告防御风格组合的超额"
        out["E38"] = res
    return out


def run(base, cfg, *, selectors=None, mines=None, directions=None, progress=None, hooks=True, family=None,
        frozen=None, sources=None):
    from vinf.alpha import benchmark as B
    from vinf.alpha import combiner as C
    from vinf.alpha import eval_v2 as V
    from vinf.alpha import evaluate as E
    vals = resolve(cfg)
    C.check_hooks(cfg.get("hooks"))
    d = E.norm_dates(base["dates"])
    if d[-1] > DESIGN_END:
        raise PermissionError("只用设计期（≤ 20231229）")
    U = E.default_universe(base)
    RU = C.rank_universe(base)
    pools = C.check_rank_pool(base, RU, U)
    sort_check = C.check_sort_direction(base, U)                 # 补充二十二：排序约定核对，不一致就拒绝
    bench = B.benchmark_daily_open(base, U)
    win = {k: B.window_idx(base["dates"], *v) for k, v in cfg["windows"].items()}
    if selectors is None:
        selectors = C.parse_selectors()
        C.check_selectors_match(selectors)
    mines = C.parse_mines() if mines is None else mines
    if directions is None:                                       # 方向：frozen.get(名字, +1)，与 ZSCAN 相同（补充二十六）
        if frozen is None:
            raise FileNotFoundError("没有给 ZSCAN 冻结方向（--frozen-signs）")
        directions, sources = C.resolve_directions(frozen, [n for n, _ in selectors] + [n for n, *_ in mines]
                                                   + list(C.parse_l1()))
    need = [n for n, _ in selectors] + [n for n, *_ in mines] + list(C.parse_l1())
    miss = [n for n in need if n not in directions]
    if miss:
        raise KeyError(f"这些因子没有方向：{miss}")
    scores = {n: C.factor_score(base, n, directions[n]) for n, _ in selectors}
    l1 = C.l1_mask(base, U, directions, vals["l1_frac"])
    mine_masks = {n: C.bottom_mask(C.factor_score(base, n, directions[n]), U, frac) for n, _, _, frac in mines}
    out = {"windows": cfg["windows"], "n_selectors": len(selectors), "n_mines": len(mines), "conflict": {}, "pairing": {},
           "params": vals, "pools": pools,
           "directions": {n: {"direction": int(directions[n]), "source": (sources or {}).get(n, "given")} for n in need},
           "sort_check": sort_check}
    # 三.0 冲突矩阵（排雷器含 L1）
    Kc = cfg["conflict_matrix"]["K"]
    cols = {"L1": l1, **mine_masks}
    for n, H in selectors:
        out["conflict"][n] = {}
        for m, mask in cols.items():
            cells = {w: C.conflict_cell(base, scores[n], H, mask, U, *win[w], K=Kc) for w in ("W2", "W3")}
            out["conflict"][n][m] = {**cells, "beneficial": C.beneficial(cells.values())}
        out["pairing"][n] = [m for m, v in out["conflict"][n].items() if v["beneficial"]]
        if progress:
            progress("conflict", n)
    # 三.1 合成层（排名范围 RU，交易池 U），L1 固定剔除
    names, Cm = C.rank_corr(scores, RU, *win["W2"])
    groups = C.group_by_corr(names, Cm, vals["corr_threshold"])
    comp = C.composite(scores, groups, U, RU)
    out["groups"] = groups
    comp_l1 = C.holding_score(comp, l1, cfg.get("hooks"))
    grid = cfg["combiner"]["composite_H_grid"]
    Hs = {int(K): _pick_H(base, comp_l1, grid, int(K), win["W2"], bench) for K in cfg["combiner"]["composite_H_Ks"]}
    out["composite_H"] = Hs
    H10 = Hs[10]["picked"]
    if H10 is None:
        out["verdict_note"] = "W2 上 K = 10 没有正的最差相位超额：按规则不选 H，后面不算"
        return out
    # 排雷层：对合成总策略本身按“有益”规则挑选（K = 10、H = K10 的 H）
    comp_cells = {m: {w: C.conflict_cell(base, comp_l1, H10, mine_masks[m], U, *win[w], K=Kc) for w in ("W2", "W3")}
                  for m in mine_masks}
    chosen = [m for m, cells in comp_cells.items() if C.beneficial(cells.values())]
    out["composite_mines"] = {"chosen": chosen, "cells": comp_cells}
    layer = l1.copy()
    for m in chosen:
        layer |= mine_masks[m]
    final = C.holding_score(comp, layer, cfg.get("hooks"))
    C.exposure(base["T"], cfg.get("hooks"))
    out["report"] = {}
    for w in ("W2", "W3"):
        s0, s1 = win[w]
        topk = {}
        for k in cfg["combiner"]["Ks"]:
            k = int(k)
            Hk = Hs[10]["picked"] if k == 5 else (Hs[k]["picked"] if k in Hs else H10)
            topk[k] = None if Hk is None else {**V.phase_excess(base, final, Hk, k, s0, s1, bench), "H": Hk}
        out["report"][w] = {"topk": topk,
                            "segments": C.segment_curve(base, final, H10, U, s0, s1, **cfg["combiner"]["segment_curve"])}
    if hooks:
        out["hooks"] = run_hooks(base, cfg, final, H10, U, win, bench, progress=progress, family=family)
    return out


def _p(v):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.2f}%"


def _hook_rows(L, title, d):
    L.append(f"| {title} | " + " | ".join(f"{_p(d[w]['worst'])} / {_p(d[w]['mean'])} / {d[w]['turnover']:.2f}"
                                            if np.isfinite(d[w].get("turnover", np.nan)) else
                                            f"{_p(d[w]['worst'])} / {_p(d[w]['mean'])} / —" for w in ("W2", "W3")) + " |")


def to_markdown(out):
    L = ["# 合成器（三.1）与冲突矩阵（三.0）描述性结果（样本内，只用来检查代码，不作为证据）", "",
         f"- 选股 {out['n_selectors']} 条，排雷 {out['n_mines']} 条 + L1；窗口 {out['windows']}；不登记试验。",
         f"- 参数（配置写定）：{json.dumps(out.get('params', {}), ensure_ascii=False)}；命令行只跑名单一部分时：{json.dumps(out.get('overrides', {}), ensure_ascii=False)}。",
         f"- 股票池：{json.dumps(out.get('pools', {}), ensure_ascii=False)}（排名池 = 全 A 股去北交所，交易池 = 主板）。",
         f"- 方向：frozen.get(名字, +1)，与 ZSCAN 相同（补充二十六）；冻结文件 {out.get('frozen_files', [])}；"
         f"来自冻结文件 {sum(1 for v in out.get('directions', {}).values() if v['source'] == 'frozen')} 条，"
         f"默认 +1 {sum(1 for v in out.get('directions', {}).values() if v['source'] == 'default+1')} 条（逐条见文末）。",
         "", "## 三.0 每个选股因子的有益排雷器（K = 10）", "", "| 选股因子 | 有益的排雷器 |", "|---|---|"]
    for n, ms in out["pairing"].items():
        L.append(f"| {n} | {', '.join(ms) or '—'} |")
    L += ["", "## 三.1 合成层", "", f"- W2 截面相关分组（|相关| ≥ 阈值）：{len(out['groups'])} 组。"]
    for K, h in out["composite_H"].items():
        L.append(f"- K = {K} 的 H：网格 {h['grid']}，W2 最差相位超额 " + ", ".join(_p(v) for v in h["w2_worst_excess"])
                 + f"；按参数规则选 **{h['picked']}**（{h['rule']}）。")
    if "report" not in out:
        L.append(f"- {out.get('verdict_note')}")
        return "\n".join(L + [""] + _direction_table(out)) + "\n"
    L += [f"- 合成总策略的排雷层：L1 + {', '.join(out['composite_mines']['chosen']) or '无'}。", ""]
    for w, r in out["report"].items():
        L += [f"## {w}", "", "| K | H | 平均年化超额 | 最差相位年化超额 | 最差相位 |", "|---|---|---|---|---|"]
        for k, x in r["topk"].items():
            if x is None:
                L.append(f"| {k} | — | — | — | — |")
            else:
                L.append(f"| {k} | {x['H']} | {_p(x['mean'])} | {_p(x['worst'])} | {x['worst_phase']} |")
        L += ["", "| 名次 | 平均持有期超额 | NW t | 期数 |", "|---|---|---|---|"]
        for s in r["segments"]:
            t = "—" if not np.isfinite(s["nw_t"]) else f"{s['nw_t']:.2f}"
            L.append(f"| {s['from']}–{s['to']} | {_p(s['mean_excess'])} | {t} | {s['periods']} |")
        L.append("")
    hk = out.get("hooks")
    if hk:
        L += [f"## E35–E38（K = 10，H = {hk['H']}；{hk['industry_note']}）", "",
              "每格：最差相位年化超额 / 平均年化超额 / 换手（每次调仓买入只数 ÷ K）。", "",
              "| 策略 | W2 | W3 |", "|---|---|---|"]
        if "E35" in hk:
            e = hk["E35"]
            _hook_rows(L, "E35 分层复制", e["strategy"])
            L.append("| E35 对照：层内随机（20 次）最差相位超额中位数 | "
                     + " | ".join(_p(e["control_random_median_worst"][w]) for w in ("W2", "W3")) + " |")
            L.append("| E35 跟踪误差（年化） | " + " | ".join(_p(e["strategy"][w]["tracking_error"]) for w in ("W2", "W3")) + " |")
        if "E36" in hk:
            e = hk["E36"]
            _hook_rows(L, "E36 前 30 选 10", e["strategy"])
            _hook_rows(L, "E36 对照：前 10 名", e["control_top10"])
            _hook_rows(L, "E36 对照：前 30 名等权", e["control_top30_equal"])
        if "E37" in hk:
            e = hk["E37"]
            for n, r in e["by_exit_rank"].items():
                mark = "（W2 规则选中）" if n == e["picked_exit_rank"] else ""
                _hook_rows(L, f"E37 缓冲区 前 10 进 / 前 {n} 出，扣费后{mark}", r["net"])
                _hook_rows(L, f"E37 缓冲区 前 10 进 / 前 {n} 出，扣费前", r["gross"])
            _hook_rows(L, "E37 对照：不设缓冲区，扣费后", e["control_no_buffer"]["net"])
            _hook_rows(L, "E37 对照：不设缓冲区，扣费前", e["control_no_buffer"]["gross"])
        if "E38" in hk:
            _hook_rows(L, "E38 防御风格前 10 名（只描述）", hk["E38"]["defense_top10"])
            sp = hk["E38"].get("split")
            if sp:
                for side, name in (("on", "R3 熊市（risk_off）"), ("off", "其余")):
                    L.append(f"| E38 {name}：合成总策略 / 防御风格 逐日超额年化均值（天数） | " + " | ".join(
                        f"{_p(sp[w]['composite'][side]['ann_mean_excess'])} / {_p(sp[w]['defense'][side]['ann_mean_excess'])}"
                        f"（{sp[w]['composite'][side]['days']}）" for w in ("W2", "W3")) + " |")
        if "E35" in hk:
            L += ["", f"- E35 最差相位超额高于随机组中位数：{hk['E35']['above_random_median']}（描述，不作淘汰）。"]
        if "E36" in hk:
            L.append(f"- E36 满足约束不足 10 只的交易日：{hk['E36']['days_short_of_pick']} 天。")
        if "E37" in hk:
            L.append(f"- E37 的 N：网格 {hk['E37']['grid']}，W2 扣费后最差相位超额 "
                     + ", ".join(_p(v) for v in hk["E37"]["w2_net_worst"]) + f"；选 **{hk['E37']['picked_exit_rank']}**。")
        if "E38" in hk and hk["E38"].get("note"):
            L.append(f"- E38：{hk['E38']['note']}。")
        L.append("")
    return "\n".join(L + _direction_table(out)) + "\n"


def _direction_table(out):
    """补充二十六：逐条列出每个因子的方向和来源（冻结文件 / 默认 +1）。"""
    if not out.get("directions"):
        return []
    names = {"frozen": "冻结文件", "default+1": "默认 +1"}
    L = ["## 因子方向（补充二十六）", "", "| 因子 | 方向 | 来源 |", "|---|---|---|"]
    L += [f"| {n} | {v['direction']:+d} | {names.get(v['source'], '调用方给定')} |" for n, v in out["directions"].items()]
    return L + [""]


def main(argv=None, loader=None, **kw):
    ap = argparse.ArgumentParser(description="合成器描述性运行（本机）")
    ap.add_argument("--family", required=True)
    ap.add_argument("--source", choices=("local",), default="local")
    ap.add_argument("--snapshot", default=None, help="改用快照 v3（需要 #31）；默认 --source local")
    ap.add_argument("--selectors", default="", help="只用这些选股因子（逗号分隔，名字须在名单里）；默认全部")
    ap.add_argument("--mines", default="", help="只用这些排雷器（逗号分隔，名字须在 MINE_ROSTER 主列里）；默认全部")
    ap.add_argument("--skip-hooks", action="store_true", help="不跑 E35–E38")
    ap.add_argument("--frozen-signs", action="append", default=None,
                    help="ZSCAN 冻结方向文件（可重复，按顺序合并）；默认 out/research/ 下的 zscan_frozen_signs.json 和 "
                         "zscan_strata_frozen_signs.json")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    from vinf.alpha import combiner as C
    cfg = C.load_config()
    resolve(cfg)
    audit = cfg.get("direction_audit", {})
    if audit.get("status") != "cleared":                         # 补充二十二：方向核对结论出来之前不在真实数据上运行
        raise SystemExit(f"方向核对未结束（direction_audit.status = {audit.get('status')!r}）：补充二十二要求在 a191_095 等因子的"
                         f"方向结论出来之前不在真实数据上运行；审查方裁定后在配置里改为 cleared")
    used = {}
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
    if "directions" not in kw:
        paths = a.frozen_signs or [os.path.join(ROOT, "out", "research", f) for f in C.FROZEN_FILES]
        kw["frozen"], frozen_files = C.load_frozen_signs(paths)
    else:
        frozen_files = []
    if loader is None:
        base = load_v3(a.snapshot, a.family) if a.snapshot else load_local(a.family)
    else:
        base = loader(a.snapshot, a.family)
    t0 = time.time()
    out = run(base, cfg, hooks=not a.skip_hooks, family=a.family,
              progress=lambda s, n: print(f"[combiner] {s} {n} {time.time() - t0:.0f}s", flush=True), **kw)
    out["overrides"] = used
    out["frozen_files"] = frozen_files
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
