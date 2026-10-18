# -*- coding: utf-8 -*-
"""Alpha 工厂 v0 的真实数据入口（Zcode 在本机运行）。

两种模式：
  --mode integrity   只做截断一致性检查（不计算任何收益）。接入后即可运行，用来验证特征没有未来函数。
  --mode evaluate    W2 统一检验 + 淘汰报告（会计算远期收益）。**须审查方发开工令以后才能运行。**

数据范围：family="alpha_factory_v0"，只读到 20231229（S10）。不碰 2024 年以后的数据。
输出：D:\\stockdb\\vinf_factors\\out\\alpha_factory\\<时间戳>\\
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FAMILY = "alpha_factory_v0"
START, END = "20200102", "20231229"
# W2 淘汰只用 W3 第一个测试段（2022-01-04）之前的数据，避免“用测试期挑特征”
SCREEN_END = "20211231"
OUT_ROOT = r"D:\stockdb\vinf_factors\out\alpha_factory"


def load(family=FAMILY):
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        base = augment_base(load_base(con, start=START, end=END, family=family), con)
    finally:
        con.close()
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["integrity", "evaluate"], required=True)
    ap.add_argument("--start-order", default="",
                    help="evaluate 模式必填：审查方开工令的文件名（例如 REVIEW_1xx）")
    a = ap.parse_args()
    if a.mode == "evaluate" and not a.start_order:
        sys.exit("evaluate 模式须先有审查方开工令（--start-order）")

    from vinf.alpha import registry as R, features_basic  # noqa: F401
    from vinf.alpha import truncation, evaluate as E, trials

    out = os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S") + "_" + a.mode)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    base = load()
    print(f"[load] T={base['T']} N={base['N']} {base['dates'][0]}..{base['dates'][-1]} "
          f"{time.time() - t0:.0f}s", flush=True)
    from vinf.alpha.evaluate import norm_dates
    if norm_dates(base["dates"])[-1] > END:          # 不用 assert：python -O 下会被跳过
        raise RuntimeError(f"数据越过封存线 {END}：{norm_dates(base['dates'])[-1]}")

    if a.mode == "integrity":
        res = truncation.check_all(R.REGISTRY, base, n_points=6)
        rep = {k: {"ok": v[0], **v[1]} for k, v in res.items()}
        with open(os.path.join(out, "truncation.json"), "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=1)
        bad = [k for k, v in rep.items() if not v["ok"]]
        print(f"[integrity] {len(rep) - len(bad)}/{len(rep)} 通过；失败：{bad}")
        with open(os.path.join(out, "FEATURE_REGISTRY.md"), "w", encoding="utf-8") as fh:
            fh.write(R.export_markdown())
        if not bad:   # 通过标记：evaluate 模式要求当前特征集先通过完整性检查
            with open(os.path.join(OUT_ROOT, "INTEGRITY_PASS.json"), "w", encoding="utf-8") as fh:
                json.dump({"features": sorted(rep), "run": out}, fh, ensure_ascii=False)
        sys.exit(1 if bad else 0)

    # ---- evaluate（开工令以后）----
    import numpy as np
    from vinf.research.protocol import EXPERIMENTS_P
    passp = os.path.join(OUT_ROOT, "INTEGRITY_PASS.json")
    if not os.path.exists(passp):
        sys.exit("先运行 --mode integrity 并全部通过")
    with open(passp, encoding="utf-8") as fh:
        passed = set(json.load(fh)["features"])
    if passed != set(R.REGISTRY):
        sys.exit(f"特征集与完整性检查时不一致：{sorted(set(R.REGISTRY) ^ passed)}")
    trials.check_budget(EXPERIMENTS_P, len(R.REGISTRY), FAMILY)
    feats = {n: R.REGISTRY[n].compute(base).astype(np.float32) for n in R.REGISTRY}
    U = E.default_universe(base)
    reps = [E.evaluate_feature(n, feats[n], base, U, sign_prior=R.REGISTRY[n].sign_prior,
                               end=SCREEN_END)
            for n in feats]
    d = np.array(E.norm_dates(base["dates"]))
    corr = E.feature_corr(feats, U & (d <= SCREEN_END)[:, None])
    status = E.elimination(reps, corr)
    with open(os.path.join(out, "EVAL_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write(f"淘汰窗口：{START}..{SCREEN_END}（早于 W3 测试段）\n\n" + E.to_markdown(reps, status))
    corr.round(3).to_csv(os.path.join(out, "feature_corr.csv"))
    with open(os.path.join(out, "eval.json"), "w", encoding="utf-8") as fh:
        json.dump({"reports": reps, "status": status, "screen_end": SCREEN_END}, fh,
                  ensure_ascii=False, indent=1, default=float)
    trials.register(study="alpha_factory_W2", family=FAMILY, factor="basic_batch_v1",
                    params={"features": list(feats), "start_order": a.start_order},
                    start=START, end=SCREEN_END, n_configs=len(feats),
                    metrics={"status": status})
    print(f"[evaluate] 完成 {time.time() - t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
