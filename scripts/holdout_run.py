# -*- coding: utf-8 -*-
"""封存段（2024–2025）一次性检验（D-SO2-7）。**需要 Zcode 在本机运行**；云端没有 2024 年以后的数据，也不能运行。

    python scripts/holdout_run.py --data local [--trials <台账>] [--out review/outbox/COMBO_HOLDOUT_RESULTS.md]

运行前依次核对（任何一项不通过就停下，不读数据）：
1. docs/HOLDOUT_SPEC.json 的 sha256 与 vinf/alpha/holdout.py 里的 SPEC_SHA256 一致；
2. 计算代码（组合、特征、因子库、组合引擎）的哈希与 SPEC 里冻结的（代码基准 d039eb3，基准模块 b29929c）一致；3 个候选的配置在预登记网格里；
3. 输出文件还不存在、台账里还没有 family=combo_holdout_2425 的记录（只检验一次）；
4. unseal_registry 里有一条 family=combo_holdout_2425、purpose=holdout_2425、status=open、max_uses=2、used=0 的条目；
   D-SO2-9：review/outbox/HOLDOUT_UNIVERSE_CHECK.json 是通过的 2020–2023 一致性核对报告，且对应当前的 SPEC；
   D-SO2-10：核对没通过时，要求 --dso210-ruling <审查方裁定编号>，且 review/outbox/HOLDOUT_IMPACT_2223.json
   （scripts/holdout_impact_2223.py）对应当前 SPEC、三个候选都满足接受标准，且四张公告类表的数据指纹与报告里的相同；
   裁定编号、影响评估摘要和核对时的指纹写进结果；
5. LightGBM 已安装（没装直接报错，不降级）。
然后一次读入本机库 20200102..20251231（不读 2026；D-SO2-9：先按快照导出端的规则过滤股票），算 3 个候选，各登记 1 次试验，写出 Markdown 与同名 JSON。
出错：停下，把错误原文交审查方，不重跑。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "COMBO_HOLDOUT_RESULTS.md")


def load_local(family):
    """本机库，一次读取 20200102..20251231（D-SO2-9：先按快照导出端的规则过滤股票，再算 PIT 扩展网格与特征）。"""
    from vinf.alpha import holdout as HO
    from vinf.alpha import holdout_data as HD
    return HD.load_local(family, HO.HOLDOUT_TO, start=HO.DATA_FROM)


def main(argv=None, loader=None, registry=None, spec_path=None, spec_sha=None, check_path=None, impact_path=None,
         fingerprint=None):
    ap = argparse.ArgumentParser(description="封存段一次性检验（只在本机运行）")
    ap.add_argument("--data", required=True, help="只接受 local（本机库）")
    ap.add_argument("--trials", default=None, help="试验台账（默认本机正式登记表）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dso210-ruling", default=None,
                    help="D-SO2-10：一致性核对没通过时，审查方裁定“差异归因于导出后的数据更新”成立的编号")
    a = ap.parse_args(argv)
    if a.data != "local":
        raise SystemExit("封存段检验只读本机库（--data local）；设计期快照只到 20231229，不能用")
    from vinf.alpha import holdout as HO
    from vinf.alpha import library as L
    import export_registry
    export_registry.load_all_features()
    L.load_all()
    spec = HO.load_spec(spec_path or HO.SPEC_PATH, spec_sha)                         # 1
    HO.verify_code(spec)                                                             # 2
    if os.path.exists(a.out):                                                        # 3
        raise RuntimeError(f"{a.out} 已存在：封存段只检验一次，不重跑")
    trials_path = a.trials
    if trials_path is None:
        from vinf.research.protocol import EXPERIMENTS_P
        HO.check_ledger(EXPERIMENTS_P)
    else:
        HO.check_ledger(trials_path)
    if registry is None:                                                             # 4
        from vinf.research.protocol import _load_registry
        registry = _load_registry()
    HO.check_registry(registry)
    dso210 = None
    try:
        HO.check_universe_report(check_path or HO.UNIVERSE_CHECK, spec_sha)           # D-SO2-9
    except HO.UniverseCheckFailed as e:
        if not a.dso210_ruling:
            raise
        dso210 = HO.check_dso210(e.report, a.dso210_ruling, impact_path or HO.IMPACT_REPORT, spec_sha,
                                 fingerprint=fingerprint)                                   # D-SO2-10
    import lightgbm  # noqa: F401                                                    # 5
    base = (loader or load_local)(HO.FAMILY)
    print(f"[holdout] T={base['T']} N={base['N']} {base['dates'][0]}..{base['dates'][-1]}", flush=True)
    out = HO.run(base, spec, trials_path=trials_path)
    if dso210:
        out["dso210"] = dso210
    md = HO.to_markdown(out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(out), fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
