# -*- coding: utf-8 -*-
"""R3：市场状态阈值的校准与报告（Zcode 在本机运行，或云端在设计期快照上运行）。

    python scripts/regime_calibrate.py --family <家族> --start-order REVIEW_1xx
                                       [--data local|snapshot:<路径>] [--freeze] [--out <目录>]

- 阈值只用 2020-01-01..2021-12-31 的行设定（vinf/alpha/regime.calibrate 先切片再计算），登记一次试验；
- --freeze：写进 vinf/alpha/regime_thresholds.json 并冻结（已冻结且内容不同直接报错；冻结文件要随 PR 提交，
  由审查方核对）；不加 --freeze 只出报告，不写登记表；
- 报告：校准段与 2022–2023 报告段各状态的天数和次日等权指数收益（描述性，不构成显著性结论）。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT_ROOT = r"D:\stockdb\vinf_factors\out\regime"


def main(argv=None, loader=None, trials_path=None, thresholds_path=None):
    ap = argparse.ArgumentParser(description="市场状态阈值校准（2020–2021）与报告（2022–2023）")
    ap.add_argument("--family", required=True)
    ap.add_argument("--start-order", required=True)
    ap.add_argument("--data", default="local")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trials", default=None, help="试验登记文件（默认本机正式登记表；云端必须显式给）")
    ap.add_argument("--with-returns", action="store_true",
                    help="报告里附各状态的次日等权指数收益（默认不附：研究家族只拿标签，不拿阈值的回测表现）")
    a = ap.parse_args(argv)
    from vinf.alpha import regime as RG
    from vinf.alpha.research_pipeline import check_start_order
    from vinf.data.snapshot import parse_source
    try:
        check_start_order(a.start_order)
        snap = parse_source(a.data)
    except ValueError as e:
        sys.exit(str(e))
    import research_run as RR
    if loader is None:
        loader = (lambda fam: RR.load_snapshot(snap, fam)) if snap else RR.load_real
    t0 = time.time()
    base = loader(a.family)
    rec = RG.calibrate(base, family=a.family, _trials_path=trials_path or a.trials)
    rec["start_order"] = a.start_order
    if a.freeze:
        rec = RG.freeze(rec, thresholds_path)
    labels = RG.regime_labels(base, family=a.family, thresholds=rec)
    rep = RG.report(labels, family=a.family, thresholds=rec, with_returns=a.with_returns)
    out = a.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S") + "_" + a.family)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write(f"开工令：{a.start_order}；阈值：{json.dumps(rec['thresholds'], ensure_ascii=False)}"
                 f"（{'已冻结' if a.freeze else '未冻结'}）\n\n")
        fh.write(RG.to_markdown(rep))
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean({"calibration": rec, "report": rep}), fh, ensure_ascii=False, indent=1, allow_nan=False)
    labels.to_csv(os.path.join(out, "labels.csv"), encoding="utf-8")
    print(f"[regime] 阈值 {rec['thresholds']}，{time.time() - t0:.0f}s → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
