# -*- coding: utf-8 -*-
"""第二阶段 W2E 入口（开工令 SO-20261012-02；预登记 docs/W2E_PREREG.md）。

    python scripts/w2e_run.py --data snapshot:<快照目录> --trials <台账> --prereg <预登记提交> [--out <目录>]

- 数据：设计期快照（加载前 MANIFEST 校验）或本机库（--data local）；family 固定为 longrun.family("w2e")；
- 先核对本阶段试验上限（15），再对 2 个特征各跑一次事件研究（各登记 1 次试验）；
- 任何错误直接退出并打印原始错误，不重跑（开工令红线）。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def load(spec, family):
    """base（含 PIT 扩展网格）+ E6 事件 + e10_seal_ratio 网格。"""
    import research_run as RR
    from vinf.alpha import events_info as EI
    from vinf.alpha import registry as R
    import vinf.alpha.features_market  # noqa: F401  登记 e10_seal_ratio
    from vinf.data.pit_grids import PITGrids, FIN_HISTORY_FLOOR
    from vinf.data.snapshot import parse_source
    snap = parse_source(spec)
    if snap:
        from vinf.data import snapshot as S
        m = S.verify(snap)
        base = S.load_base(snap, family, manifest=m)
        con = S.connect(snap, manifest=m)
        skip = tuple(m.get("missing_tables") or ())
    else:
        from research_engine import load_base
        from vinf.bt.engine2 import augment_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        base = augment_base(load_base(con, start=RR.START, end=RR.END, family=family), con)
        skip = ()
    try:
        RR.add_pit_grids(base, con, family, skip_tables=skip)
        dates = [str(x) for x in base["dates"]]
        g = PITGrids(con, dates, base["codes"], family=family,
                     fin_history_start=max(FIN_HISTORY_FLOOR, str(int(dates[0][:4]) - 3) + dates[0][4:]))
        e6 = EI.e6_events(g, "fcst_upgrade")
    finally:
        con.close()
    return base, e6, R.get("e10_seal_ratio").compute(base)


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser(description="W2E：事件特征在 2020–2021 年重新评估")
    ap.add_argument("--data", required=True)
    ap.add_argument("--trials", required=True, help="试验台账（云端必须显式给）")
    ap.add_argument("--prereg", required=True, help="docs/W2E_PREREG.md 所在的提交")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from vinf.alpha import longrun, w2e
    from vinf.alpha.research_pipeline import _clean
    fam = longrun.family("w2e")
    t0 = time.time()
    base, e6, seal = (loader or load)(a.data, fam)
    out = w2e.run_w2e(base, trials_path=a.trials, e6_events=e6, e10_seal=seal)
    out["prereg"] = a.prereg
    od = a.out or os.path.join(ROOT, "out", "w2e_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "W2E.md"), "w", encoding="utf-8") as fh:
        fh.write(f"预登记：{a.prereg}\n\n" + w2e.to_markdown(out))
    slim = {k: v for k, v in out.items() if k != "features"}
    slim["features"] = {n: {**{k: v for k, v in x.items() if k != "result"},
                            "curve": x["result"]["curve"], "n_used": x["result"]["n_used"],
                            "n_input": x["result"]["n_input"], "drops": x["result"]["drops"],
                            "control": x["result"]["control"], "industry_note": x["result"]["industry_note"]}
                        for n, x in out["features"].items()}
    with open(os.path.join(od, "w2e.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean(slim), fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[w2e] {', '.join(f'{n}: {x['verdict']}（{x['reason']}）' for n, x in out['features'].items())}，"
          f"{time.time() - t0:.0f}s → {od}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
