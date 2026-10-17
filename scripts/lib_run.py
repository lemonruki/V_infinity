# -*- coding: utf-8 -*-
"""第四阶段入口：库内 W2（2020–2021 淘汰）→ 库内 W3（2022–2023 逐季检验）。预登记 docs/LIB_PREREG.md。

    python scripts/lib_run.py --data snapshot:<v2 快照目录> --trials <台账> --prereg <预登记提交> [--out <目录>]

- 只在 v2 快照（MANIFEST format = 2，带价格预热段与 daily.vol）上运行；v1 快照直接拒绝；
- 先核对可计算清单 sha256 与本阶段上限；库内 W2 结束后，存活者（≤ 85）直接进库内 W3，各 1 次试验；
- 任何错误直接退出并打印原始错误，不重跑。
"""
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def catalog_hash():
    with open(os.path.join(ROOT, "docs", "LIB_CATALOG.md"), encoding="utf-8") as fh:
        m = re.search(r"sha256：`([0-9a-f]{64})`", fh.read())
    if not m:
        raise ValueError("docs/LIB_CATALOG.md 里没有可计算清单的 sha256")
    return m.group(1)


def load_v2(spec, family):
    import research_run as RR
    from vinf.data.snapshot import parse_source, read_manifest
    snap = parse_source(spec)
    if not snap:
        raise ValueError("第四阶段只在设计期快照 v2 上运行（--data snapshot:<目录>）")
    if int(read_manifest(snap).get("format", 1)) < 2:
        raise ValueError("快照不是 v2（没有价格预热段与 daily.vol）：拒绝")
    return RR.load_snapshot(snap, family)


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser(description="第四阶段：库内 W2 → 库内 W3")
    ap.add_argument("--data", required=True)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--from-w2", default=None,
                    help="已完成的库内 W2 结果（lib_w2.json）：不重跑 W2，只对其中的存活者跑库内 W3（D-SO2-4）")
    a = ap.parse_args(argv)
    from vinf.alpha import library as L, lib_stage as LS, longrun, w3
    from vinf.alpha.research_pipeline import _clean
    L.load_all()
    t0 = time.time()
    base = (loader or load_v2)(a.data, longrun.family("lib_w2"))
    od = a.out or os.path.join(ROOT, "out", "lib_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(od, exist_ok=True)
    if a.from_w2:
        with open(a.from_w2, encoding="utf-8") as fh:
            res = json.load(fh)
        if res.get("list_sha256") != catalog_hash():
            raise ValueError("库内 W2 结果的清单 sha256 与 docs/LIB_CATALOG.md 不一致：停止")
        if len(res["survivors"]) > LS.W3_CAP:
            raise ValueError(f"存活 {len(res['survivors'])} 个，超过库内 W3 上限 {LS.W3_CAP}：停止")
        print(f"[lib_w2] 读取已完成的结果（{a.from_w2}，状态 {res['status']}），存活 {len(res['survivors'])}；不重跑", flush=True)
    else:
        res = LS.run_lib_w2(base, dict(L.LIB_REGISTRY), trials_path=a.trials, expect_hash=catalog_hash(),
                            prereg=a.prereg)
        with open(os.path.join(od, "LIB_W2.md"), "w", encoding="utf-8") as fh:
            fh.write(LS.lib_w2_markdown(res))
        with open(os.path.join(od, "lib_w2.json"), "w", encoding="utf-8") as fh:
            json.dump(_clean({k: v for k, v in res.items() if k != "reports"}), fh, ensure_ascii=False, indent=1,
                      allow_nan=False)
        print(f"[lib_w2] {res['status']}；存活 {len(res.get('survivors', []))}；{time.time() - t0:.0f}s → {od}", flush=True)
        if res["status"] != "lib_w2_complete":
            return 1
    subjects = {n: (L.LIB_REGISTRY[n].compute(base), res["direction"][n]) for n in res["survivors"]}
    # 方向由 2020–2021 年数据决定的（D-SO2-4）：sign_flip 的，与 sign_prior = 0 的（方向取 W2 窗口 IC 的符号）
    data_dir = [n for n in res["survivors"]
                if res["elimination"][n] == "sign_flip" or L.LIB_REGISTRY[n].sign_prior == 0]
    out = w3.run_w3(base, subjects, trials_path=a.trials, prereg=a.prereg, stage="lib_w3",
                    data_direction=data_dir) if subjects else None
    if out is not None:
        with open(os.path.join(od, "LIB_W3.md"), "w", encoding="utf-8") as fh:
            fh.write(w3.to_markdown(out))
        with open(os.path.join(od, "lib_w3.json"), "w", encoding="utf-8") as fh:
            json.dump(_clean(out), fh, ensure_ascii=False, indent=1, allow_nan=False)
        keep = [n for n, r in out["features"].items() if r["verdict"] == "存活"]
        print(f"[lib_w3] 存活 {len(keep)}：{', '.join(keep)}；{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
