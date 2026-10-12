# -*- coding: utf-8 -*-
"""第三阶段 W3 入口（开工令 SO-20261012-02；预登记 docs/W3_PREREG.md）。

    python scripts/w3_run.py --data snapshot:<快照目录> --trials <台账> --prereg <预登记提交> [--w2e <w2e.json>] [--out <目录>]

- 对象与方向见 vinf/alpha/w3.SUBJECTS；--w2e 给第二阶段的结果文件时，其中存活的事件特征按同一事件定义在 2022–2023 年重跑；
- 先核对本阶段试验上限（30）；任何错误直接退出并打印原始错误，不重跑。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser(description="W3：W2 存活特征在 2022–2023 年的逐季滚动检验")
    ap.add_argument("--data", required=True)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--w2e", default=None, help="第二阶段 w2e.json（有存活者时给）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from vinf.alpha import longrun, w2e, w3
    from vinf.alpha import registry as R
    from vinf.alpha.research_pipeline import _clean
    import export_registry
    export_registry.load_all_features()
    fam = longrun.family("w3")
    t0 = time.time()
    if loader is None:
        import w2e_run
        base, e6, seal = w2e_run.load(a.data, fam)
    else:
        base, e6, seal = loader(a.data, fam)
    subjects = {n: (R.get(f).compute(base), d) for n, (f, d) in w3.SUBJECTS.items()}
    events = {}
    if a.w2e:
        with open(a.w2e, encoding="utf-8") as fh:
            prev = json.load(fh)["features"]
        for name, x in prev.items():
            if x["verdict"] != "存活":
                continue
            direction = x["sign_prior"] if x["reason"] == "keep" else -x["sign_prior"]
            if name == "e6_fcst_upgrade_60":
                events[name] = (e6[["code", "ann_date"]], {}, direction)
            elif name == "e10_seal_ratio":
                ev, pool = w2e.e10_seal_events(base, seal)
                events[name] = (ev[["code", "ann_date"]], dict(universe=pool, industry=None, size_buckets=1,
                                                              mom_buckets=0, min_controls=w2e.E10_MIN_PER_DAY),
                                direction)
    out = w3.run_w3(base, subjects, trials_path=a.trials, events=events, prereg=a.prereg)
    od = a.out or os.path.join(ROOT, "out", "w3_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "W3.md"), "w", encoding="utf-8") as fh:
        fh.write(w3.to_markdown(out))
    slim = dict(out)
    slim["events"] = {n: {k: v for k, v in x.items() if k != "result"} | {"curve": x["result"]["curve"],
                                                                           "n_used": x["result"]["n_used"]}
                      for n, x in out["events"].items()}
    with open(os.path.join(od, "w3.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean(slim), fh, ensure_ascii=False, indent=1, allow_nan=False)
    keep = [n for n, r in {**out["features"], **out["events"]}.items() if r["verdict"] == "存活"]
    print(f"[w3] 存活 {len(keep)}：{', '.join(keep)}；{time.time() - t0:.0f}s → {od}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
