# -*- coding: utf-8 -*-
"""封存段（2024–2025）一次性检验（D-SO2-7）。**需要 Zcode 在本机运行**；云端没有 2024 年以后的数据，也不能运行。

    python scripts/holdout_run.py --data local [--trials <台账>] [--out review/outbox/COMBO_HOLDOUT_RESULTS.md]

运行前依次核对（任何一项不通过就停下，不读数据）：
1. docs/HOLDOUT_SPEC.json 的 sha256 与 vinf/alpha/holdout.py 里的 SPEC_SHA256 一致；
2. 计算代码（组合、特征、因子库、组合引擎）的哈希与 SPEC 里冻结的（代码基准 d039eb3，基准模块 b29929c）一致；3 个候选的配置在预登记网格里；
3. 输出文件还不存在、台账里还没有 family=combo_holdout_2425 的记录（只检验一次）；
4. unseal_registry 里有一条 family=combo_holdout_2425、purpose=holdout_2425、status=open、max_uses=2、used=0 的条目；
5. LightGBM 已安装（没装直接报错，不降级）。
然后一次读入本机库 20200102..20251231（不读 2026），算 3 个候选，各登记 1 次试验，写出 Markdown 与同名 JSON。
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
    """本机库：与 research_run.load_real 相同的读法，只是终点换成 20251231（一次读取，两道守卫各用一次条目）。"""
    from research_engine import load_base
    from research_run import add_pit_grids
    from vinf.alpha import holdout as HO
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        base = augment_base(load_base(con, start=HO.DATA_FROM, end=HO.HOLDOUT_TO, family=family), con)
        add_pit_grids(base, con, family)
    finally:
        con.close()
    return base


def main(argv=None, loader=None, registry=None, spec_path=None, spec_sha=None):
    ap = argparse.ArgumentParser(description="封存段一次性检验（只在本机运行）")
    ap.add_argument("--data", required=True, help="只接受 local（本机库）")
    ap.add_argument("--trials", default=None, help="试验台账（默认本机正式登记表）")
    ap.add_argument("--out", default=DEFAULT_OUT)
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
    import lightgbm  # noqa: F401                                                    # 5
    base = (loader or load_local)(HO.FAMILY)
    print(f"[holdout] T={base['T']} N={base['N']} {base['dates'][0]}..{base['dates'][-1]}", flush=True)
    out = HO.run(base, spec, trials_path=trials_path)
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
