# -*- coding: utf-8 -*-
"""D-SO2-10（c）：本机数据与快照 v2 的差异对三个候选 2022–2023 年结果的影响。**需要 Zcode 在本机运行**。

    python scripts/holdout_impact_2223.py --snapshot <快照 v2 目录> [--out review/outbox/HOLDOUT_IMPACT_2223.md]

- 只读 20200102..20231229（本机库经 D-SO2-9 修复后的路径；快照 v2 经 MANIFEST 校验），family = combo_universe_check_2023，
  不经过封存段守卫，不碰封存段，不登记试验。
- 三个候选各自按冻结 SPEC 的训练和打分流程（combo.score_config；测试段 = 第五阶段的 20220104..20231229，
  训练扩展窗口从 20200102 起，purge + embargo 不变），在两份数据上各算一次分数；组合与封存段检验相同
  （benchmark.portfolio_daily：PortfolioEngine 默认执行口径与成本，第一个调仓日 = 测试段第一天，候选自己的 H、K）。
- 数据指纹（D-SO2-10 补充）：top10_holders、stk_holdernumber、share_float、repurchase 的行数、max(rowid)、最新日期，
  写进报告；封存段检验运行前重新读取、逐项核对。
- 输出（口径见 HOLDOUT_PREREG.md 的 D-SO2-10 节）：
  - 每日持仓重合度 = |本机持仓 ∩ 快照持仓| ÷ max(两边持仓数)（收盘时的持仓；两边都空仓的日子不计入），均值与最小值；
  - 每日 Top-K 分数名单的重合度（描述，不参与判定）；
  - 两边 Top-K 扣费年化及其差；
  - 接受标准第 2、3 条：平均重合度 ≥ 0.95、|年化差| ≤ 0.01，三个候选都满足 → ok。第 1 条（归因）由审查方裁定，不在这里判定。
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FAMILY = "combo_universe_check_2023"
END = "20231229"
TEST_FROM, TEST_TO = "20220104", "20231229"
from vinf.alpha.holdout import DSO210_MAX_ANN_DIFF as MAX_ANN_DIFF  # noqa: E402  与封存段检验的放行条件同一组阈值
from vinf.alpha.holdout import DSO210_MIN_OVERLAP as MIN_OVERLAP  # noqa: E402
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "HOLDOUT_IMPACT_2223.md")


def portfolio(base, score, H, K, s0, s1):
    """与 benchmark.portfolio_daily 完全相同的组合（同一引擎、同一参数），另外留下引擎本身以取到最后还没卖的持仓。
    返回 (逐日收益, 成交记录, 期末持仓 [(代码, 决策日)])。"""
    from vinf.alpha.portfolio_engine import PortfolioEngine, PortfolioConfig
    from vinf.bt.engine2 import ExecConfig
    if K > 10:
        raise ValueError("最多持有 10 只")
    eng = PortfolioEngine(base, ExecConfig(), PortfolioConfig())
    _, nav, trades = eng.run(score, int(H), int(K), "main", start_offset=s0)
    nav = np.asarray(nav, float)
    out = np.full(len(nav), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[s0 + 1:s1] = nav[s0 + 1:s1] / nav[s0:s1 - 1] - 1.0
    codes = base["codes"]
    return out, trades, [(str(codes[p["j"]]), int(p["buy_t"])) for p in eng.positions]


def holdings(trades, open_pos, T):
    """每天收盘时的持仓（代码集合）。成交记录里的每一笔卖出：决策日 buy_t、t+1 开盘买入，sell_t 是卖出成交日（开盘卖出，
    当天收盘不再持有）；期末还没卖的持仓 (代码, 决策日) 持有到最后一天。买入记录（kind = buy，旧口径才有）不重复计。"""
    held = [set() for _ in range(T)]
    spans = [(str(t["code"]), int(t["buy_t"]), int(t["sell_t"])) for t in trades if t["kind"] != "buy"]
    spans += [(c, int(b), T) for c, b in open_pos]
    for c, b, z in spans:
        for d in range(b + 1, min(z, T)):
            held[d].add(c)
    return held


def topk_sets(score, U, codes, K, s0, s1):
    """每天按分数排在前 K 的股票（股票池内、分数有限）。"""
    out = {}
    for t in range(s0, s1):
        m = U[t] & np.isfinite(score[t])
        idx = np.flatnonzero(m)
        if not len(idx):
            out[t] = set()
            continue
        top = idx[np.argsort(-score[t, idx], kind="stable")[:K]]
        out[t] = {str(codes[j]) for j in top}
    return out


def side(base, spec, candidates=None, progress=None):
    """一份数据上的三个候选：每天持仓、每日 Top-K 名单、扣费年化。"""
    from vinf.alpha import benchmark as B
    from vinf.alpha import combo as C
    from vinf.alpha import holdout_data as HD
    if (C.FIRST_TEST, C.LAST_TEST, C.TRAIN_FROM) != (TEST_FROM, TEST_TO, "20200102"):
        raise RuntimeError(f"combo 的测试段被改过（{C.FIRST_TEST}..{C.LAST_TEST}）：停下")
    d = C.E.norm_dates(base["dates"])
    if d[-1] > END:
        raise PermissionError(f"数据越过 {END}：停下")
    U = C.E.default_universe(base)
    X, cats = HD.stream_tensor(base, spec, U)
    Y = C.targets(base, U)
    s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
    if s1 - s0 < 3:
        raise RuntimeError("测试段交易日不足")
    codes = np.asarray(base["codes"]).astype(str)
    out = {"s0": s0, "s1": s1, "dates": d, "candidates": {}}
    for c in spec["candidates"]:
        if candidates is not None and c["cid"] not in candidates:
            continue
        cfg = C.Config(**c)
        score = C.score_config(cfg, X, cats, Y, U, base["dates"], None)
        daily, trades, open_pos = portfolio(base, score, cfg.H, cfg.K, s0, s1)
        out["candidates"][cfg.cid] = {"K": cfg.K, "H": cfg.H, "ann_return": B.stats(daily[s0 + 1:s1])["ann_return"],
                                      "held": holdings(trades, open_pos, base["T"]),
                                      "topk": topk_sets(score, U, codes, cfg.K, s0, s1)}
        del score
        gc.collect()
        if progress:
            progress(cfg.cid)
    del X, Y
    gc.collect()
    return out


def _overlap(a, b):
    n = max(len(a), len(b))
    return None if n == 0 else len(a & b) / n


def compare(loc, snp):
    if loc["dates"] != snp["dates"] or (loc["s0"], loc["s1"]) != (snp["s0"], snp["s1"]):
        raise RuntimeError("两份数据的交易日不同：不能比对")
    s0, s1 = loc["s0"], loc["s1"]
    out = {}
    for cid, x in loc["candidates"].items():
        y = snp["candidates"][cid]
        ov = [_overlap(x["held"][t], y["held"][t]) for t in range(s0 + 1, s1)]
        ov = np.array([v for v in ov if v is not None], float)
        tk = np.array([v for v in (_overlap(x["topk"][t], y["topk"][t]) for t in range(s0, s1)) if v is not None], float)
        diff = x["ann_return"] - y["ann_return"]
        mean = float(ov.mean()) if len(ov) else np.nan
        ok_ov = bool(np.isfinite(mean) and mean >= MIN_OVERLAP)
        ok_ann = bool(np.isfinite(diff) and abs(diff) <= MAX_ANN_DIFF)
        out[cid] = {"K": x["K"], "H": x["H"], "days": int(len(ov)), "overlap_mean": mean,
                    "overlap_min": float(ov.min()) if len(ov) else np.nan,
                    "days_below_95": int((ov < MIN_OVERLAP).sum()),
                    "topk_overlap_mean": float(tk.mean()) if len(tk) else np.nan,
                    "topk_overlap_min": float(tk.min()) if len(tk) else np.nan,
                    "ann_local": x["ann_return"], "ann_snapshot": y["ann_return"], "ann_diff": diff,
                    "ok_overlap": ok_ov, "ok_ann_diff": ok_ann}
    return out


def _p(v, k=2):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.{k}f}%"


def to_markdown(rep):
    yn = {True: "是", False: "**否**"}
    L = ["# 本机数据与快照 v2 的差异对 2022–2023 年结果的影响（D-SO2-10）", "",
         f"- 接受标准第 2、3 条：**{'三个候选都满足' if rep['ok'] else '有候选不满足：停下，交用户'}**。"
         "第 1 条（差异归因于导出后的数据更新）由审查方根据 holdout_diff_detail 的输出裁定，不在这里判定。",
         f"- SPEC sha256 `{rep['spec_sha256']}`；运行时间 {rep['time']}；测试段 {rep['window'][0]}..{rep['window'][1]}"
         "（第五阶段的测试段，训练扩展窗口从 20200102 起），组合与封存段检验相同。",
         "- 只读 20200102..20231229，不经过封存段守卫，不碰封存段，不登记试验。", "",
         f"| 候选 | 天数 | 持仓重合度均值 | 最小值 | 低于 95% 的天数 | Top-K 名单重合度均值（描述） | 本机年化 | 快照年化 | 年化差 | "
         f"② 均值 ≥ {MIN_OVERLAP:.0%} | ③ 年化差 ≤ {MAX_ANN_DIFF * 100:.0f} 个百分点 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid, x in rep["candidates"].items():
        L.append(f"| {cid} | {x['days']} | {_p(x['overlap_mean'])} | {_p(x['overlap_min'])} | {x['days_below_95']} | "
                 f"{_p(x['topk_overlap_mean'])} | {_p(x['ann_local'])} | {_p(x['ann_snapshot'])} | {_p(x['ann_diff'])} | "
                 f"{yn[x['ok_overlap']]} | {yn[x['ok_ann_diff']]} |")
    L += ["", "- 重合度 = |本机持仓 ∩ 快照持仓| ÷ max(两边持仓数)，每天收盘时的持仓，两边都空仓的日子不计入。", "",
          "## 本机数据指纹（D-SO2-10 补充；封存段检验运行前逐项核对）", "",
          "| 表 | 行数 | max(rowid) | 最新日期 |", "|---|---|---|---|"]
    for t, x in (rep.get("fingerprint") or {}).items():
        if x is None:
            L.append(f"| {t} | 表不存在 | — | — |")
            continue
        ds = "，".join(f"{k[4:]} {v}" for k, v in x.items() if k.startswith("max_") and k != "max_rowid")
        L.append(f"| {t} | {x['rows']} | {x['max_rowid']} | {ds} |")
    return "\n".join(L) + "\n"


def main(argv=None, local_loader=None, snap_loader=None, spec_path=None, spec_sha=None, candidates=None,
         fingerprint=None):
    ap = argparse.ArgumentParser(description="本机数据与快照的差异对 2022–2023 年结果的影响（本机运行）")
    ap.add_argument("--snapshot", required=True, help="设计期快照 v2 的目录")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    from vinf.alpha import holdout as HO
    from vinf.alpha import holdout_data as HD
    HO.load_all()
    spec = HO.load_spec(spec_path or HO.SPEC_PATH, spec_sha)
    HO.verify_code(spec)
    sha = HO.SPEC_SHA256 if spec_sha is None else spec_sha
    if candidates is None or any(c["method"] == "lgbm" for c in spec["candidates"] if c["cid"] in candidates):
        import lightgbm  # noqa: F401   没装直接报错，不降级
    if local_loader is None:
        def local_loader(family):
            return HD.load_local(family, END, start=HO.DATA_FROM)
    if snap_loader is None:
        def snap_loader(family):
            import lib_run
            return lib_run.load_v2("snapshot:" + a.snapshot, family)
    t0 = time.time()
    fp = (fingerprint or HO.local_fingerprint)()          # D-SO2-10 补充：数据指纹，与读本机数据同时记录
    local = local_loader(FAMILY)
    HD.strip_meta(local)
    prog = lambda tag: lambda cid: print(f"[impact] {tag} {cid} {time.time() - t0:.0f}s", flush=True)  # noqa: E731
    loc = side(local, spec, candidates, prog("本机"))
    del local
    gc.collect()
    snap = snap_loader(FAMILY)
    snp = side(snap, spec, candidates, prog("快照"))
    del snap
    gc.collect()
    cand = compare(loc, snp)
    rep = {"ok": bool(cand) and all(x["ok_overlap"] and x["ok_ann_diff"] for x in cand.values()),
           "candidates": cand, "spec_sha256": sha, "window": [TEST_FROM, TEST_TO], "end": END, "family": FAMILY,
           "criteria": {"min_overlap_mean": MIN_OVERLAP, "max_abs_ann_diff": MAX_ANN_DIFF},
           "criterion_1": "由审查方根据 holdout_diff_detail 的输出裁定", "peak_gb": HD.peak_gb(), "fingerprint": fp,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    md = to_markdown(rep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(rep), fh, ensure_ascii=False, indent=1)
    print(md, flush=True)
    if not rep["ok"]:
        print("[impact] 接受标准第 2、3 条有不满足的：停下，把报告交用户", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
