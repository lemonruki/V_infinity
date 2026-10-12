# -*- coding: utf-8 -*-
"""第五阶段入口：组合网格（预登记 docs/COMBO_PREREG.md）。

    python scripts/combo_run.py --data snapshot:<v2 快照目录> --trials <台账> --prereg <预登记提交>
                                --w3 <w3.json> --lib-w3 <lib_w3.json> [--out <目录>]

- 特征 = 两份 W3 结果里的存活者（方向取各自结果里的方向）；类别：主登记表特征用登记类别，库公式按来源；
- R3 状态：冻结阈值下的综合状态；LightGBM 没装直接报错（不降级）；
- 任何错误直接退出并打印原始错误，不重跑。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def survivors(path):
    with open(path, encoding="utf-8") as fh:
        js = json.load(fh)
    # 事件研究口径的存活者（js["events"]）没有逐日连续的分数，不进组合网格（COMBO_PREREG 第 2 节）
    return {n: int(r["direction"]) for n, r in js["features"].items() if r["verdict"] == "存活"}


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser(description="第五阶段：组合网格")
    ap.add_argument("--data", required=True)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--w3", required=True)
    ap.add_argument("--lib-w3", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None,
                    help="中断前写出的 combo_progress.jsonl：其中的配置已复算核对，沿用、不重算（D-SO2-6 第 3 条）")
    a = ap.parse_args(argv)
    import lightgbm  # noqa: F401  没装直接报错（开工令：不降级）
    from vinf.alpha import combo, longrun, regime, w3
    from vinf.alpha import library as L
    from vinf.alpha import registry as R
    import export_registry
    import lib_run
    export_registry.load_all_features()
    L.load_all()
    t0 = time.time()
    fam = longrun.family("combo")
    base = (loader or lib_run.load_v2)(a.data, fam)
    main_s, lib_s = survivors(a.w3), survivors(a.lib_w3)
    feats, cats = {}, {}
    for n, d in main_s.items():
        src = w3.SUBJECTS.get(n, (n, d))[0]
        feats[n] = d * R.get(src).compute(base)
        cats[n] = R.get(src).category
    for n, d in lib_s.items():
        feats[n] = d * L.LIB_REGISTRY[n].compute(base)
        cats[n] = next(e.origin for e in L.LIB_CATALOG if e.name == n)
    if len(feats) < 2:
        raise ValueError(f"存活特征只有 {len(feats)} 个，组合网格没有意义：停止，报告审查方")
    labels = regime.regime_labels(base, family=fam)["regime"].to_numpy(object)
    od = a.out or os.path.join(ROOT, "out", "combo_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(od, exist_ok=True)
    # D-SO2-5：每个配置算完立即追加写入 combo_progress.jsonl；建好张量后释放特征网格
    resume = {}
    if a.resume:
        with open(a.resume, encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    x = json.loads(ln)
                    resume[x["cid"]] = x
        print(f"[combo] 沿用中断前已复算核对的 {len(resume)} 个配置（不重算）", flush=True)
    res = combo.run_combo(base, feats, cats, trials_path=a.trials, regime_labels=labels, prereg=a.prereg,
                          progress_path=os.path.join(od, "combo_progress.jsonl"), release_feats=True,
                          resume=resume)
    combo.save(res, od)
    print(f"[combo] {res['n_configs']} 个配置；PBO {res['pbo']['pbo']}；最优 {res['best']}；候选 {res['candidates']}；"
          f"{time.time() - t0:.0f}s → {od}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
