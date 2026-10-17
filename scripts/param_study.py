# -*- coding: utf-8 -*-
"""R2：组合与执行层参数研究入口（Zcode 在本机运行，或云端在设计期快照上运行）。

    python scripts/param_study.py --family <新家族> --start-order REVIEW_1xx --spec <网格.json>
                                  --score feature:<特征名> [--data local|snapshot:<路径>] [--n-random 50] [--out <目录>]

- 规格文件：{"grid": {参数: [取值, …]}, "fixed": {参数: 值}}；可调参数见 vinf/alpha/param_study.PARAMS；
- 网格事先登记、计入试验次数（先查预算，再登记，最后才回放）；前推账户配置（H30K10）只读，只作对照基线；
- family 不能是 A1016 或已登记前推起始日的家族——新组合必须登记成新家族；
- 分数：--score feature:<名> 用登记表里的特征 × 事先方向（方向为 0 的特征不能直接当分数）。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT_ROOT = r"D:\stockdb\vinf_factors\out\param_study"


def score_from(spec, base):
    import numpy as np
    from vinf.alpha import registry as R
    import export_registry
    export_registry.load_all_features()
    if not str(spec).startswith("feature:"):
        raise SystemExit("--score 目前只支持 feature:<特征名>")
    name = spec.split(":", 1)[1]
    if name not in R.REGISTRY:
        raise SystemExit(f"未登记的特征：{name}")
    f = R.get(name)
    if f.sign_prior == 0:
        raise SystemExit(f"{name} 的事先方向为 0，不能直接当分数")
    return f.sign_prior * np.asarray(f.compute(base), float)


def main(argv=None, loader=None, trials_path=None, forward_path=None):
    ap = argparse.ArgumentParser(description="组合与执行层参数研究")
    ap.add_argument("--family", required=True)
    ap.add_argument("--start-order", required=True)
    ap.add_argument("--spec", required=True, help="网格规格 JSON 文件")
    ap.add_argument("--score", required=True, help="feature:<特征名>")
    ap.add_argument("--data", default="local")
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from vinf.alpha import param_study as PS
    from vinf.alpha.research_pipeline import check_start_order
    from vinf.data.snapshot import parse_source
    try:
        check_start_order(a.start_order)
        snap = parse_source(a.data)
        with open(a.spec, encoding="utf-8") as fh:
            spec = json.load(fh)
        PS.check_spec(spec, a.family, forward_path)              # 读数据之前先查规格和家族
    except (ValueError, PermissionError) as e:
        sys.exit(str(e))
    import research_run as RR
    if loader is None:
        loader = (lambda fam: RR.load_snapshot(snap, fam)) if snap else RR.load_real
    t0 = time.time()
    base = loader(a.family)
    PS.add_layers(base, family=a.family)
    score = score_from(a.score, base)
    rep = PS.run_study(base, score, spec, family=a.family, start_order=a.start_order,
                       trials_path=trials_path, forward_path=forward_path, n_random=a.n_random)
    out = a.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S") + "_" + a.family)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write(PS.to_markdown(rep))
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean(rep), fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[param_study] {rep['n_configs']} 个配置，{time.time() - t0:.0f}s → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
