# -*- coding: utf-8 -*-
"""vinf.bt 命令行（ZCODE_BRIEF_BT §六）。"""
import io, sys, os, argparse, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))


def main():
    ap = argparse.ArgumentParser(prog="python -m vinf.bt")
    sub = ap.add_subparsers(dest="cmd")
    for name, help_ in [("run", "运行回测"), ("report", "生成报告"), ("plan", "生成次日计划"),
                        ("fill", "模拟成交"), ("replay", "回放一致性检查"),
                        ("gate", "A7 标准过门（一条命令；L1 快筛 / L4 全口径）")]:
        sp = sub.add_parser(name)
        sp.add_argument("--strategy", default="A1016@v1")
        if name == "run":
            sp.add_argument("--mode", choices=["fractional", "account"], default="fractional")
            sp.add_argument("--account", default=None)
            sp.add_argument("--start", default="20200101")
            sp.add_argument("--end", default="20251231")
        if name in ("plan", "fill"):
            sp.add_argument("--account", default="300k")
            sp.add_argument("--date", required=True)
        if name == "replay":
            sp.add_argument("--start", required=True)
            sp.add_argument("--end", required=True)
        if name == "gate":
            sp.add_argument("--factor", required=True)
            sp.add_argument("--board", default="main")
            sp.add_argument("--H", default="30")
            sp.add_argument("--K", default="10")
            sp.add_argument("--capital", type=int, default=300000)
            sp.add_argument("--layer", choices=["L1", "L4"], default="L1")
            sp.add_argument("--segment", default="design",
                            choices=["design", "validation", "sealed_1619"])
            sp.add_argument("--synthetic", action="store_true",
                            help="合成数据演示（金丝雀 5 验收用，不读库）")
    a = ap.parse_args()

    if a.cmd == "run":
        _cmd_run(a)
    elif a.cmd == "gate":
        _cmd_gate(a)
    elif a.cmd == "report":
        print("report: 需先 run 产生结果")
    elif a.cmd == "plan":
        _cmd_plan(a)
    elif a.cmd == "replay":
        print("replay: 待实现（需 20 日回放一致性测试先通过）")
    else:
        ap.print_help()


def _cmd_run(a):
    import numpy as np
    from vinf.bt.strategy import get_strategy
    from vinf.bt.engine import run as bt_run
    from vinf.bt.report import generate_report
    from research_engine import load_base, load_score
    from vinf.data.core import connect_ro
    from vinf.research.protocol import register_experiment

    cfg = get_strategy(a.strategy)
    print(f"[strategy] {cfg.version} st={cfg.st_policy} exSTAR={cfg.exclude_star} "
          f"exit={cfg.exit_rule} H={cfg.hold_nights} n={cfg.n_buy}")
    con = connect_ro()
    base = load_base(con)
    con.close()
    score = load_score(base["dates"], list(base["codes"]))
    capital = int(a.account.replace("k", "000")) if a.account else None
    result = bt_run(cfg, base, score, mode=a.mode, capital=capital,
                    start=a.start, end=a.end)
    # 截取日期范围
    dates = base["dates"]
    i0 = next(i for i, d in enumerate(dates) if d >= a.start)
    i1 = next(i for i in range(len(dates) - 1, -1, -1) if dates[i] <= a.end)
    result["daily_ret"] = result["daily_ret"][i0:i1 + 1]
    result["nav"] = result["nav"][i0:i1 + 1]
    result["dates"] = dates[i0:i1 + 1]

    outdir = os.path.join(r"D:\stockdb\vinf_factors\out\bt_runs",
                          f"{cfg.version}_{a.mode}_{a.account}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(outdir, exist_ok=True)
    csv_p, md_p = generate_report(result, cfg, outdir, study_name="t1_full")

    # 登记
    rr = result["daily_ret"]
    rr = rr[~np.isnan(rr)]
    n_yr = len(rr) / 243
    cagr = float(np.prod(1 + rr) ** (1 / max(n_yr, 1e-9)) - 1)
    register_experiment(study="bt_runs", factor=cfg.version,
                        params={"mode": a.mode, "account": a.account,
                                "start": a.start, "end": a.end},
                        start=a.start, end=a.end,
                        metrics={"is_cagr": cagr})
    print(f"[done] cagr={cagr:+.2%} trades={len(result['trades'])} → {outdir}")


def _cmd_plan(a):
    from vinf.research.ledger import FrozenAccount
    acc_p = rf"D:\stockdb\vinf_factors\accounts\frozen_{a.account}.jsonl"
    capital = int(a.account.replace("k", "000"))
    acc = FrozenAccount(acc_p, capital=capital, code_version="bt_v1")
    plan = {"mode": "plan", "date": a.date, "note": "骨架——首个策略过 D1 后启用"}
    rec = acc.append("plan", a.date, plan)
    ok, _ = acc.verify_chain()
    print(f"[plan] seq={rec['seq']} hash={rec['hash'][:12]}… 链={'OK' if ok else '断'} → {acc_p}")




def _cmd_gate(a):
    import numpy as np
    from vinf.bt.gate import run_gate, FactorSpec
    if a.synthetic:
        rng = np.random.default_rng(11)
        T, N = 60, 80
        f = rng.normal(0, 1, (T, N))
        fwd = 0.01 * f + rng.normal(0, 0.02, (T, N))
        spec = FactorSpec(name=a.factor)
        rep = run_gate(spec, board=a.board, H=[int(x) for x in a.H.split(",")],
                       K=[int(x) for x in a.K.split(",")], capital=a.capital,
                       segment=a.segment, layer=a.layer,
                       factor_panel=f, fwd_ret=fwd)
    else:
        print("[gate] 生产路径待 Layer-4 接入（明日）；L1 生产数据源 = 因子仓 score_v2")
        return 4
    import json as _j
    print(_j.dumps({k: v for k, v in rep.items() if not k.startswith("_")},
                   ensure_ascii=False, indent=1, default=str))
    print(f"[gate] 报告 → {rep.get('_report', '(BLOCKED)')}")


if __name__ == "__main__":
    main()
