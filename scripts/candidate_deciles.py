# -*- coding: utf-8 -*-
"""三个封存段候选的分组收益（设计期快照，2022–2023 测试段；描述性分析，不用于挑选，任何新用法都只能前推验证）。

    python scripts/candidate_deciles.py --data snapshot:<v2 快照> --trials <台账> --w3 <w3.json> --lib-w3 <lib_w3.json>
                                        --combo <combo.json> --out docs/SO-20261012-02/CANDIDATE_DECILES.md

- 分数：与第五阶段相同的代码重算（combo.score_config，d039eb3 未改）；rank IC 与台账差异 < 1e-9 才继续。不登记试验。
- 调仓日：与 PortfolioEngine 相同，测试段第一天起每 H 天一次（H = 候选的持有期）；只用持有期在 20231229 以前结束的调仓日。
- 持有期收益：evaluate.forward_returns(h = H)：t 日收盘决策、t+1 开盘买入、t+1+H 开盘卖出；t+1 停牌或开盘涨停（买不进）记缺失；
  持有期内退市记 −1（红线 6）。
- 分组：每个调仓日，股票池（红线 7）里有分数的股票按分数从低到高等分 10 组（第 10 组分数最高）；另看分数前 10、第 11–30、
  第 31–100 名。组内收益 = 有收益的股票的等权平均（买不进的不计，另报占比）。
- 基准：同一调仓日、同一持有期、股票池里全部有收益的股票的等权平均（开盘到开盘、退市 −1、不扣费；与组收益同一口径）。
- 扣费后：Engine2 的成本口径逐只计：买入 = 佣金 0.025% + 过户费 + 滑点 0.1%；卖出 = 佣金 + 印花税 + 过户费 + 滑点 0.1%；
  印花税、过户费按成交日期（engine2.fees_at）。假设每期整组换仓（每只都买卖一次），是成本的上限；佣金最低 5 元不计。
  基准不扣费。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TOL = 1e-9
NOTE = "描述性分析，不用于挑选，任何新用法都只能前推验证"
SEGMENTS = (("前 10 名", 0, 10), ("第 11–30 名", 10, 30), ("第 31–100 名", 30, 100))
NG = 10


def after_cost(r, buy_date, sell_date):
    """Engine2 成本口径下，单只股票一次买卖后的净收益（佣金最低 5 元不计）。"""
    from vinf.bt import engine2 as EG
    slip = EG.ExecConfig().slip
    _, tb = EG.fees_at(buy_date, "buy")
    ss, ts = EG.fees_at(sell_date, "sell")
    return (1.0 + r) * (1.0 - EG.FEE - ss - ts - slip) / (1.0 + EG.FEE + tb + slip) - 1.0


def candidate_scores(base, X, cat_list, Y, U, ledger, cid):
    import numpy as np
    from vinf.alpha import combo as C
    cfg = next(c for c in C.grid() if c.cid == cid)
    score = C.score_config(cfg, X, cat_list, Y, U, base["dates"])
    d = np.asarray(C.E.norm_dates(base["dates"]), dtype=object)
    test = (d >= C.FIRST_TEST) & (d <= C.LAST_TEST)
    fwd = C.E.forward_returns(base, cfg.label_h(), seal_to=C.LAST_TEST)
    got = float(np.nanmean(np.where(test, C._ic_series(score, fwd, U, "spearman"), np.nan)))
    if cid not in ledger or abs(got - ledger[cid]) >= TOL:
        raise RuntimeError(f"{cid}：重算 rank IC {got} 与台账 {ledger.get(cid)} 不一致，停下")
    return cfg, score, got


def groups_for(cfg, score, base, U):
    """每个调仓日的分组收益。返回 {"periods": n, "deciles": [...], "segments": [...], "spread": ...}。"""
    import numpy as np
    from vinf.alpha import benchmark as B, combo as C
    d = C.E.norm_dates(base["dates"])
    s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
    H = int(cfg.H)
    fwd = C.E.forward_returns(base, H, seal_to=C.LAST_TEST)
    pct = C.size_pctl(base, U)
    T = base["T"]
    keys = [f"D{g}" for g in range(1, NG + 1)] + [s[0] for s in SEGMENTS]
    acc = {k: {"gross": [], "net": [], "ex_gross": [], "ex_net": [], "size": [], "n": [], "missing": []} for k in keys}
    bench, dates = [], []
    for t in range(s0, min(s1, T - 1), H):
        if t + 1 + H >= T:
            continue
        m = U[t] & np.isfinite(score[t])
        r_all = fwd[t]
        okb = U[t] & np.isfinite(r_all)
        if m.sum() < NG * 5 or not okb.any() or not np.isfinite(r_all[m]).any():
            continue
        buy, sell = d[t + 1], d[t + 1 + H]
        b = float(np.mean(r_all[okb]))
        idx = np.flatnonzero(m)
        order = idx[np.argsort(score[t, idx], kind="stable")]              # 从低到高
        n = len(order)
        sets = {f"D{g}": order[(g - 1) * n // NG: g * n // NG] for g in range(1, NG + 1)}
        desc = order[::-1]
        for name, lo, hi in SEGMENTS:
            sets[name] = desc[lo:hi]
        for k, j in sets.items():
            r = r_all[j]
            ok = np.isfinite(r)
            if not ok.any():
                continue
            g = float(np.mean(r[ok]))
            nt = float(np.mean(after_cost(r[ok], buy, sell)))
            a = acc[k]
            a["gross"].append(g)
            a["net"].append(nt)
            a["ex_gross"].append(g - b)
            a["ex_net"].append(nt - b)
            a["size"].append(float(np.nanmean(pct[t, j])))
            a["n"].append(int(ok.sum()))
            a["missing"].append(float(1 - ok.mean()))
        bench.append(b)
        dates.append(d[t])

    def summ(a):
        if not a["gross"]:
            return None
        x = {k: float(np.mean(v)) for k, v in a.items()}
        x["win_gross"] = float(np.mean(np.asarray(a["ex_gross"]) > 0))
        x["win_net"] = float(np.mean(np.asarray(a["ex_net"]) > 0))
        x["periods"] = len(a["gross"])
        return x
    out = {"H": H, "periods": len(bench), "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
           "benchmark": float(np.mean(bench)) if bench else np.nan,
           "groups": {k: summ(acc[k]) for k in keys}}
    hi, lo = acc[f"D{NG}"], acc["D1"]
    if hi["gross"] and len(hi["gross"]) == len(lo["gross"]):
        out["spread_gross"] = float(np.mean(np.asarray(hi["gross"]) - np.asarray(lo["gross"])))
        out["spread_win"] = float(np.mean(np.asarray(hi["gross"]) > np.asarray(lo["gross"])))
    return out


def run(base, feats, cats, ledger, cids, release_feats=False):
    from vinf.alpha import combo as C
    U = C.E.default_universe(base)
    names = list(feats)
    X, _ = C.build_tensor(feats, U)
    if release_feats:
        feats.clear()
    cat_list = [cats[n] for n in names]
    Y = C.targets(base, U)
    out = {"window": [C.FIRST_TEST, C.LAST_TEST], "candidates": {}}
    for cid in cids:
        cfg, score, got = candidate_scores(base, X, cat_list, Y, U, ledger, cid)
        g = groups_for(cfg, score, base, U)
        g["rank_ic_check"] = got
        out["candidates"][cid] = g
    return out


def to_markdown(out, meta):
    import numpy as np

    def p(v):
        return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.2f}%"

    def q(v):
        return "—" if v is None or not np.isfinite(v) else f"{v * 100:.0f}%"
    L = ["# 三个封存段候选的分组收益（2022–2023 测试段）", "",
         f"> **{NOTE}。**", "",
         "- **只用设计期快照**（v2）；测试段 20220104..20231229，分数与第五阶段完全相同（重算的 rank IC 与台账差异 < 1e-9）。"
         "不登记试验；combo.py 与 PR #27 的冻结文件都没改。",
         "- 调仓日：与组合引擎相同，测试段第一天起每 H 天一次（H = 候选的持有期）；只用持有期在 20231229 以前结束的调仓日"
         "（相邻调仓日的持有期不重叠）。",
         "- 持有期收益：t 日收盘决策、t+1 开盘买入、t+1+H 开盘卖出（后复权）；t+1 停牌或开盘涨停（买不进）的不计，"
         "持有期内退市记 −1。数字是**每个持有期**的平均收益，不是年化。",
         "- 分组：每个调仓日，股票池（红线 7）里有分数的股票按分数从低到高等分 10 组，**D10 = 分数最高**；另看分数前 10、"
         "第 11–30、第 31–100 名。组内等权；“买不进”= 组内没有持有期收益的股票占比。",
         "- 基准：同一调仓日、同一持有期，股票池里全部有收益的股票等权平均（开盘到开盘、退市 −1、不扣费）。超额 = 组收益 − 基准。",
         "- 扣费后：Engine2 成本口径逐只计（买入：佣金 0.025% + 过户费 + 滑点 0.1%；卖出：佣金 + 印花税 + 过户费 + 滑点 0.1%；"
         "印花税、过户费按成交日期），假设每期整组换仓，是成本的上限；佣金最低 5 元不计（每只 3 万元时不触发）。基准不扣费。",
         "- 市值分位：调仓日 log 总市值在股票池内的百分位（0 = 最小，1 = 最大），组内平均。",
         "- “超额为正”= 超额为正的持有期占比。只报原始统计量；结论由审查方裁定。", "",
         f"数据：{meta['data']}；台账：{meta['trials']}（只读）。", ""]
    for cid, x in out["candidates"].items():
        L += [f"## {cid}", "",
              f"持有期 H = {x['H']} 天；调仓日 {x['periods']} 个（{x['first']}..{x['last']}）；基准每期平均收益 {p(x['benchmark'])}。"]
        if "spread_gross" in x:
            L[-1] += f" D10 − D1（扣费前）每期平均 {p(x['spread_gross'])}，D10 高于 D1 的期数占比 {q(x['spread_win'])}。"
        L += ["", "| 组 | 扣费前收益 | 扣费前超额 | 超额为正 | 扣费后收益 | 扣费后超额 | 超额为正 | 市值分位 | 平均只数 | 买不进 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        rows = [f"D{g}" for g in range(NG, 0, -1)] + [None] + [s[0] for s in SEGMENTS]
        for k in rows:
            if k is None:
                L.append("| **分数前列** | | | | | | | | | |")
                continue
            g = x["groups"].get(k)
            if g is None:
                L.append(f"| {k} | — | — | — | — | — | — | — | — | — |")
                continue
            L.append(f"| {k} | {p(g['gross'])} | {p(g['ex_gross'])} | {q(g['win_gross'])} | {p(g['net'])} | "
                     f"{p(g['ex_net'])} | {q(g['win_net'])} | {g['size']:.3f} | {g['n']:.0f} | {q(g['missing'])} |")
        L.append("")
    return "\n".join(L)


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    for k in ("data", "trials", "w3", "lib-w3", "combo", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--json", default=None, help="另存结果（JSON，放在工作目录，不进仓库）")
    a = ap.parse_args(argv)
    from vinf.alpha import combo as C, longrun
    from vinf.alpha import library as L
    import combo_benchmark as CB
    import export_registry
    import lib_run
    export_registry.load_all_features()
    L.load_all()
    with open(a.combo, encoding="utf-8") as fh:
        cids = list(json.load(fh)["candidates"])
    ledger = C.ledger_rank_ic(a.trials, longrun.family("combo"))
    base = (loader or lib_run.load_v2)(a.data, longrun.family("combo"))
    feats, cats = CB.build_features(base, a.w3, a.lib_w3)
    out = run(base, feats, cats, ledger, cids, release_feats=True)
    if a.json:
        from vinf.alpha.research_pipeline import _clean
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(_clean(out), fh, ensure_ascii=False, indent=1)
    md = to_markdown(out, {"data": a.data, "trials": os.path.basename(a.trials)})
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"[deciles] {len(out['candidates'])} 个候选 → {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
