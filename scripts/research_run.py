# -*- coding: utf-8 -*-
"""R1 研究流水线的真实数据入口（Zcode 在本机运行）：一条命令跑完
integrity → W2 淘汰 → W3 滚动组合 → PBO → DSR，输出 REPORT.md 和 result.json。

    python scripts/research_run.py --family <家族> --start-order REVIEW_1xx [--features a,b,c]
                                   [--neutralize size|industry+size] [--out <目录>]

- --start-order（审查方开工令）和 --family 必填，缺一个直接退出，不读数据。
- 数据只读设计期 20200102..20231229（S10）：经 research_engine.load_base（带 family 守卫）和
  vinf.data.pit_grids.PITGrids（带 s10_guard）读取，不连任何其他数据服务。
- 每次评估、训练都登记试验；运行前按计划的配置数检查本周预算，不够直接退出。
- 只核对事先固定的门槛，不构成显著性结论。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

START, END = "20200102", "20231229"
OUT_ROOT = r"D:\stockdb\vinf_factors\out\research_run"


def add_pit_grids(base, con, family, skip_tables=()):
    """在 base 上补 PIT 扩展网格（含 sw_l1）。skip_tables：数据源声明缺的表，相关网格跳过（快照的 missing_tables）。"""
    import numpy as np
    from vinf.data.pit_grids import PITGrids, FIN_HISTORY_FLOOR
    dates = [str(x) for x in base["dates"]]
    g = PITGrids(con, dates, base["codes"], family=family,
                 fin_history_start=max(FIN_HISTORY_FLOOR, str(int(dates[0][:4]) - 3) + dates[0][4:]))
    parts = ((("daily_basic",), g.daily_basic), (("moneyflow",), g.moneyflow),
             (("margin_detail",), lambda: g.margin(("rzye", "rzmre"))), (("top10_holders",), g.top10),
             (("income",), g.fin_metrics), (("daily", "stk_limit"), g.limit_touch),
             (("limit_list_d",), g.limit_list), (("index_member_all",), g.industry),
             (("forecast", "express", "stk_holdertrade"), g.info_event_grids),           # R1b（E6–E8）
             (("share_float", "daily_basic"), g.unlock_ahead),
             (("daily",), g.daily_hl), (("stk_holdernumber",), g.holder_number), (("top_inst",), g.lhb),  # R1c
             (("stk_surv",), g.survey), (("repurchase",), g.repurchase),
             (("block_trade", "daily"), g.block_trade), (("cyq_perf",), g.cyq))         # R1c2（E11–E14）
    skipped = []
    for tables, fn in parts:
        miss = set(tables) & set(skip_tables)
        if miss:
            skipped.extend(miss)
            continue
        base.update({k: np.asarray(v, float) for k, v in fn().items()})
    if skipped:
        print(f"[data] 数据源缺表，跳过相关网格：{sorted(set(skipped))}", flush=True)
    # R2 竞价跳过（D-R2-5）的 daily.pre_close 只有 R2 用（PortfolioConfig.gap_skip）。较早的快照（导出代码 65ddaff）
    # 没有这一列：不补 pre_close 网格并提示；之后若设了 gap_skip，PortfolioEngine 会因缺 pre_close 直接报错。
    if "daily" not in skip_tables:
        have = {r[1] for r in con.execute("PRAGMA table_info([daily])")}
        if "pre_close" in have:
            base.update({k: np.asarray(v, float) for k, v in g.pre_close().items()})
        else:
            print("[data] daily 没有 pre_close 列（较早的快照）：不补 pre_close 网格，R2 的 gap_skip 不可用", flush=True)
        # 因子库的成交量（raw_vol）：快照 v2 起才有 daily.vol；没有时不补，用到成交量 / vwap 的库公式会因缺网格报错
        if "vol" in have:
            base.update({k: np.asarray(v, float) for k, v in g.daily_vol().items()})
        else:
            print("[data] daily 没有 vol 列（v2 之前的快照）：不补 raw_vol 网格，因子库里用到成交量的公式不可用", flush=True)
    return base


def load_real(family):
    """真实数据（本机）：基础网格 + PIT 扩展网格（含 sw_l1）。"""
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        base = augment_base(load_base(con, start=START, end=END, family=family), con)
        add_pit_grids(base, con, family)
    finally:
        con.close()
    return base


def load_snapshot(path, family):
    """设计期快照（云端）：先按 MANIFEST 校验（sha256、日期上限），不通过就拒绝加载。"""
    from vinf.data import snapshot as S
    m = S.verify(path)
    base = S.load_base(path, family, manifest=m)
    con = S.connect(path, manifest=m)
    try:
        add_pit_grids(base, con, family, skip_tables=tuple(m.get("missing_tables") or ()))
    finally:
        con.close()
    return base


def parse(argv=None):
    ap = argparse.ArgumentParser(description="R1 研究流水线（integrity → W2 → W3 → PBO → DSR）")
    ap.add_argument("--family", required=True, help="研究家族（S10、试验登记，必填）")
    ap.add_argument("--start-order", required=True, help="审查方开工令编号，例如 REVIEW_106（必填）")
    ap.add_argument("--features", default="all", help="逗号分隔的特征名，默认 all = 登记表里全部特征")
    ap.add_argument("--neutralize", choices=["none", "size", "industry+size"], default="none")
    ap.add_argument("--data", default="local",
                    help="数据源：local（本机库，默认）或 snapshot:<快照目录>（设计期快照，只到 20231229）")
    ap.add_argument("--out", default=None, help=f"输出目录，默认 {OUT_ROOT}\\<时间戳>_<family>")
    ap.add_argument("--stage", choices=["full", "w2"], default="full",
                    help="full：integrity→W2→W3→PBO→DSR；w2：只做 integrity 和 W2 淘汰（PBO、DSR 也只在 W2 窗口）")
    ap.add_argument("--trials", default=None, help="试验登记文件（默认本机正式登记表；云端必须显式给）")
    ap.add_argument("--budget", type=int, default=None, help="本周试验预算（不是默认值时必须同时给 --budget-auth）")
    ap.add_argument("--budget-auth", default=None, help="用户签发的预算授权号，例如 AUTH:W2-BUDGET-58")
    ap.add_argument("--prereg", default=None, help="预登记文件所在的提交（--stage w2 必填）")
    ap.add_argument("--dsr-n", type=int, default=None, help="DSR 的试验次数 N（--stage w2，默认 = 特征数）")
    ap.add_argument("--freeze-skip", default="", help="sign_prior=0 但不在云端写 frozen_signs 的特征（逗号分隔）")
    return ap.parse_args(argv)


def main(argv=None, loader=None, trials_path=None):
    a = parse(argv)
    from vinf.alpha import research_pipeline as P
    from vinf.alpha import registry as R
    try:
        P.check_start_order(a.start_order)                # 先查开工令，再读数据
    except ValueError as e:
        sys.exit(str(e))
    import export_registry
    export_registry.load_all_features()
    names = list(R.REGISTRY) if a.features == "all" else [s.strip() for s in a.features.split(",") if s.strip()]
    unknown = [n for n in names if n not in R.REGISTRY]
    if unknown:
        sys.exit(f"未登记的特征：{unknown}")
    t0 = time.time()
    from vinf.data.snapshot import parse_source
    try:
        snap = parse_source(a.data)
    except ValueError as e:
        sys.exit(str(e))
    if loader is None:
        loader = (lambda fam: load_snapshot(snap, fam)) if snap else load_real
    base = loader(a.family)
    print(f"[load] T={base['T']} N={base['N']} {base['dates'][0]}..{base['dates'][-1]} "
          f"{time.time() - t0:.0f}s", flush=True)
    trials_path = trials_path or a.trials
    out = a.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S") + "_" + a.family)
    if a.stage == "w2":
        if not a.prereg:
            sys.exit("--stage w2 需要 --prereg（预登记文件所在的提交）")
        if a.neutralize != "none":
            sys.exit("--stage w2 不做中性化")
        res = P.run_w2(base, {n: R.REGISTRY[n] for n in names}, family=a.family, start_order=a.start_order,
                       trials_path=trials_path, budget=a.budget, budget_auth=a.budget_auth, prereg=a.prereg,
                       dsr_n=a.dsr_n, freeze_skip=tuple(s.strip() for s in a.freeze_skip.split(",") if s.strip()))
        os.makedirs(out, exist_ok=True)
        md = os.path.join(out, "W2_REPORT.md")
        with open(md, "w", encoding="utf-8") as fh:
            fh.write(P.w2_markdown(res, {n: R.REGISTRY[n].category for n in names}))
        with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
            json.dump(P._clean(res), fh, ensure_ascii=False, indent=1, allow_nan=False)
        print(f"[{res['status']}] {time.time() - t0:.0f}s → {md}", flush=True)
        return 0 if res["status"] == "w2_complete" else 1
    if a.budget is not None:
        sys.exit("--budget 只用于 --stage w2")
    res = P.run(base, {n: R.REGISTRY[n] for n in names}, family=a.family, start_order=a.start_order,
                trials_path=trials_path,
                neutralize_how=None if a.neutralize == "none" else a.neutralize)
    md, js = P.write_outputs(res, out)
    print(f"[{res['status']}] {time.time() - t0:.0f}s → {md}", flush=True)
    return 0 if res["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
