# -*- coding: utf-8 -*-
"""D-SO2-5：组合网格的真实数据内存探测（不计算、不打印、不保存任何收益或 IC 指标，不登记试验）。

    python scripts/combo_memprobe.py --data snapshot:<v2 快照> --w3 <w3.json> --lib-w3 <lib_w3.json> [--cid <B 块配置>]

与 combo_run 相同地加载数据、构建特征与排名张量（并释放特征网格），然后对一个 B 块配置只训练第一个测试季度的模型
（标签只在内部用于训练）。只输出峰值内存（RSS）；超过 12GB 时退出码 2。
"""
import argparse
import os
import resource
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
LIMIT_GB = 12.0


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--w3", required=True)
    ap.add_argument("--lib-w3", required=True)
    ap.add_argument("--cid", default="ridge_0.1|h10|feature|H10K10")
    a = ap.parse_args(argv)
    import numpy as np
    from vinf.alpha import combo as C, longrun, regime, w3
    from vinf.alpha import library as L
    from vinf.alpha import registry as R
    import combo_run
    import export_registry
    import lib_run
    export_registry.load_all_features()
    L.load_all()
    cfg = next(c for c in C.grid() if c.cid == a.cid)
    if cfg.regime == "none":
        raise ValueError("内存探测用 B 块配置（regime = feature / split）")
    fam = longrun.family("combo")
    base = (loader or lib_run.load_v2)(a.data, fam)
    feats, cats = {}, {}
    for n, d in combo_run.survivors(a.w3).items():
        src = w3.SUBJECTS.get(n, (n, d))[0]
        feats[n] = d * R.get(src).compute(base)
        cats[n] = R.get(src).category
    for n, d in combo_run.survivors(a.lib_w3).items():
        feats[n] = d * L.LIB_REGISTRY[n].compute(base)
        cats[n] = next(e.origin for e in L.LIB_CATALOG if e.name == n)
    st = C.state_codes(regime.regime_labels(base, family=fam)["regime"].to_numpy(object), base["T"])
    U = C.E.default_universe(base)
    names = list(feats)
    X, _ = C.build_tensor(feats, U)
    feats.clear()
    Y = C.targets(base, U)
    Xm = C._hier(X, [cats[n] for n in names])[0] if cfg.method.startswith("hier") else X
    d = C.E.norm_dates(base["dates"])
    _, s, e = C.quarter_blocks(base["dates"])[0]
    hl = cfg.label_h()
    rows = C._rows(s - hl - 1 - C.EMBARGO, max(hl, 5), d)
    C._fit_predict(cfg, Xm, Y[cfg.horizon], U, rows, [],
                   st=st if cfg.regime == "feature" else None)          # 只训练第一个窗口，不打分、不评估
    pk = peak_gb()
    print(f"[memprobe] 配置 {cfg.cid}；特征 {len(names)} 个；峰值内存 {pk:.2f} GB（上限 {LIMIT_GB} GB）", flush=True)
    return 0 if pk <= LIMIT_GB else 2


if __name__ == "__main__":
    sys.exit(main())
