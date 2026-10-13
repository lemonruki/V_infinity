# -*- coding: utf-8 -*-
"""D-SO2-7：第五阶段候选与同期主板等权基准的比较（2022–2023，描述性，不登记试验）。

    python scripts/combo_benchmark.py --data snapshot:<v2 快照> --trials <台账> --w3 <w3.json> --lib-w3 <lib_w3.json>
                                      --combo <combo.json> --out <Markdown 文件>

- 对 combo.json 里的候选，用与第五阶段相同的代码重算分数（确定性），核对 rank IC 与台账一致（差异 < 1e-9）、
  Top-K 年化与 combo.json 一致（差异 < 1e-9）；任何一个对不上就报错停下；
- 输出基准（同期主板等权组合）的年化收益、Sharpe、最大回撤，每个候选相对基准的年化超额与逐日超额的 Newey-West t；
- 描述性，不用于挑选：D-SO2-7 的“挑选期跑赢基准才送封存段”已由 D-SO2-8 撤回，3 个候选都送封存段。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TOL = 1e-9


def build_features(base, w3_path, lib_w3_path):
    """与 combo_run 相同：W3 与库内 W3 的存活者，方向乘好；类别。"""
    import combo_run
    from vinf.alpha import w3
    from vinf.alpha import library as L
    from vinf.alpha import registry as R
    feats, cats = {}, {}
    for n, d in combo_run.survivors(w3_path).items():
        src = w3.SUBJECTS.get(n, (n, d))[0]
        feats[n] = d * R.get(src).compute(base)
        cats[n] = R.get(src).category
    for n, d in combo_run.survivors(lib_w3_path).items():
        feats[n] = d * L.LIB_REGISTRY[n].compute(base)
        cats[n] = next(e.origin for e in L.LIB_CATALOG if e.name == n)
    return feats, cats


def compare(base, feats, cats, combo_res, ledger, cids, release_feats=False):
    """release_feats=True：建好张量后清空 feats（与 combo_run 相同的省内存做法）。"""
    import numpy as np
    from vinf.alpha import benchmark as B, combo as C
    U = C.E.default_universe(base)
    names = list(feats)
    X, _ = C.build_tensor(feats, U)
    if release_feats:
        feats.clear()
    Y = C.targets(base, U)
    s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
    bench = B.benchmark_daily(base, U)
    out = {"benchmark": B.stats(bench[s0 + 1:s1]), "candidates": {}, "window": [C.FIRST_TEST, C.LAST_TEST]}
    for cid in cids:
        cfg = next(c for c in C.grid() if c.cid == cid)
        score = C.score_config(cfg, X, [cats[n] for n in names], Y, U, base["dates"])
        fwd = C.E.forward_returns(base, cfg.label_h(), seal_to=C.LAST_TEST)
        d = np.asarray(C.E.norm_dates(base["dates"]), dtype=object)
        test = (d >= C.FIRST_TEST) & (d <= C.LAST_TEST)
        ric = np.where(test, C._ic_series(score, fwd, U, "spearman"), np.nan)
        got = float(np.nanmean(ric))
        if abs(got - ledger[cid]) >= TOL:
            raise RuntimeError(f"{cid}：重算 rank IC {got} 与台账 {ledger[cid]} 不一致，停下")
        daily, nav, _ = B.portfolio_daily(base, score, cfg.H, cfg.K, s0, s1)
        ex = B.excess(daily, bench, s0, s1)
        logged_ann = combo_res["configs"][cid]["portfolio"]["ann_return"]
        if abs(ex["candidate"]["ann_return"] - logged_ann) >= TOL:
            raise RuntimeError(f"{cid}：重算 Top-K 年化 {ex['candidate']['ann_return']} 与 combo.json {logged_ann} 不一致，停下")
        ex["by_year"] = B.excess_by_period(daily, bench, base["dates"], s0, s1, lambda x: x[:4])
        ex["send_to_holdout"] = B.beats_benchmark(ex["candidate"], ex["benchmark"])
        out["candidates"][cid] = ex
    return out


def to_markdown(out):
    import numpy as np

    def f(v, k=4):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{k}f}"

    def pct(v):
        return "—" if v is None or not np.isfinite(v) else f"{v * 100:.2f}%"
    b = out["benchmark"]
    L = ["## 同期主板等权基准与候选的超额（D-SO2-7）", "",
         f"- 窗口：{out['window'][0]}..{out['window'][1]}（与第五阶段的测试段相同）。基准 = 前一交易日红线 7 股票池里的全部股票、"
         "收盘到收盘的后复权收益等权平均（每日再平衡，不计成本；当日停牌不计，当日退市记 −1）。",
         "- 候选的逐日收益来自 PortfolioEngine 的净值（Engine2 默认成本，扣费后）；重算的 rank IC 与台账、Top-K 年化与 combo.json "
         "都核对一致（差异 < 1e-9）。超额的 Newey-West t 滞后 " + str(next(iter(out["candidates"].values()))["nw_lags"]) + " 天。",
         "- **描述性，不用于挑选**：D-SO2-7 的“挑选期跑赢基准才送封存段”已由 D-SO2-8 撤回（COMBO_PREREG 第 8 节）。", "",
         f"| 基准 | 年化收益 | 年化 Sharpe | 最大回撤 | 天数 |", "|---|---|---|---|---|",
         f"| 主板等权 | {pct(b['ann_return'])} | {f(b['sharpe'], 2)} | {pct(b['max_dd'])} | {b['days']} |", "",
         "| 候选 | 扣费后年化 | 年化 Sharpe | 最大回撤 | 年化超额 | 逐日超额均值（年化） | 超额 NW t | 2022 超额 | 2023 超额 | 超过基准（描述性） |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for cid, x in out["candidates"].items():
        c = x["candidate"]
        y = x["by_year"]
        L.append(f"| {cid} | {pct(c['ann_return'])} | {f(c['sharpe'], 2)} | {pct(c['max_dd'])} | {pct(x['ann_excess'])} | "
                 f"{pct(x['daily_excess_mean_ann'])} | {f(x['nw_t'], 2)} | {pct(y.get('2022', {}).get('excess'))} | "
                 f"{pct(y.get('2023', {}).get('excess'))} | {'是' if x['send_to_holdout'] else '否'} |")
    return "\n".join(L) + "\n"


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    for k in ("data", "trials", "w3", "lib-w3", "combo", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    from vinf.alpha import combo as C, longrun
    from vinf.alpha import library as L
    import export_registry
    import lib_run
    export_registry.load_all_features()
    L.load_all()
    with open(a.combo, encoding="utf-8") as fh:
        combo_res = json.load(fh)
    cids = list(combo_res["candidates"])
    ledger = C.ledger_rank_ic(a.trials, longrun.family("combo"))
    base = (loader or lib_run.load_v2)(a.data, longrun.family("combo"))
    feats, cats = build_features(base, a.w3, a.lib_w3)
    out = compare(base, feats, cats, combo_res, ledger, cids, release_feats=True)
    md = to_markdown(out)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(out), fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
