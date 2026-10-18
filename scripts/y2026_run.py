# -*- coding: utf-8 -*-
"""2026 年一次性检验（SO-20261018-01 第三节 4）。**需要 Zcode 在本机运行；预登记还没写，现在运行会被拒绝。**

    python scripts/y2026_run.py --data local --auth AUTH:Y2026-ONESHOT [--holdout-results <封存段结果 json>]
                                [--trials <台账>] [--out review/outbox/Y2026_RESULTS.md]

运行前依次核对（任何一项不通过就停下，不读数据）：
1. docs/Y2026_CONFIG.json 的 sha256 与预登记写死的 CONFIG_SHA256 一致（预登记之前 CONFIG_SHA256 为空 → 拒绝），
   配置里的 prereg_commit 不为空；
2. --auth 等于配置里的授权号（用户已签发 AUTH:Y2026-ONESHOT）；
3. 候选：最终名单（最多 3 个）和持股上限由用户定好；名单里没有 pending；SO-02 组合候选 ① 只在 --holdout-results 里
   它的判定为“存活”时才能入选；规则（最多 2 条）都已冻结；
4. 输出文件还不存在、台账里还没有 family = y2026_oneshot 的记录（只检验一次）；
5. 注册表（只读核对，不改）：有且只有一条 study = y2026_oneshot、purpose = oneshot_2026、status = open 的条目，
   max_uses = 本次读取的守卫调用次数、used = 0，approved_by 里带有预登记提交号（补充六第 2 条）；
6. 用到 SO-02 候选 ① 时 LightGBM 已安装（没装直接报错，不降级）。
然后经 oneshot_2026 守卫读一次本机 2026-01-02..2026-10-16（[守卫] PR：load_base 一次；要用 PIT 网格时 PITGrids 再一次，
都不读窗口前），算统计量，每个策略、每条规则各登记 1 次试验，写出 Markdown 与同名 JSON。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEFAULT_OUT = os.path.join(ROOT, "review", "outbox", "Y2026_RESULTS.md")
CONFIG_SHA256 = None                    # 预登记推送时写死（docs/Y2026_PREREG.md 里同一个值）
STUDY = "y2026_oneshot"


PURPOSE = "oneshot_2026"


def guard_calls(pit_tables=()):
    """本次读取经过的 oneshot_2026 守卫次数：load_base 一次，用到 PIT 网格时 PITGrids 构造再一次。"""
    return 1 + (1 if pit_tables else 0)


def load_local(family, window, pit_tables=()):
    """本机库经 oneshot_2026 守卫读 window（[守卫] PR）。不读窗口前：特征的回看期在窗口内，开头几天算不出来。
    pit_tables：要用的 PIT 网格（PITGrids 的方法名），预登记定稿时按最终候选的特征填；默认不读。"""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        base = augment_base(load_base(con, start=window[0], end=window[1], family=family, seal_purpose=PURPOSE), con)
        if pit_tables:
            from vinf.data.pit_grids import PITGrids
            g = PITGrids(con, [str(d) for d in base["dates"]], base["codes"], family=family, seal_purpose=PURPOSE)
            for name in pit_tables:
                base.update(getattr(g, name)())
    finally:
        con.close()
    return base


def check_registry(reg, family, prereg_commit, n_calls):
    """读之前核对注册表（只读，不改）：一条 open 的 oneshot_2026 条目，max_uses = 守卫调用次数、used = 0，
    approved_by 里带有预登记提交号，并且有唯一的 id（补充十四）。"""
    es = [e for e in reg.get("entries", []) if e.get("study") == family and e.get("purpose") == PURPOSE
          and e.get("status") == "open"]
    if len(es) != 1:
        raise RuntimeError(f"注册表里 study={family}、purpose={PURPOSE}、status=open 的条目有 {len(es)} 条（应为 1）："
                           "等预登记定稿后由用户登记；没有读数据")
    e = es[0]
    eid = e.get("id")
    if not (isinstance(eid, str) and eid.strip()) or sum(1 for x in reg.get("entries", []) if x.get("id") == eid) != 1:
        raise RuntimeError(f"oneshot_2026 条目的 id（{eid!r}）不是唯一的非空字符串：守卫按 id 写回（补充十四），没有读数据")
    if int(e.get("max_uses", 1)) != n_calls or int(e.get("used", 0)) != 0:
        raise RuntimeError(f"oneshot_2026 条目 max_uses={e.get('max_uses', 1)}、used={e.get('used', 0)}；应为 "
                           f"max_uses={n_calls}（本次读取的守卫调用次数）、used=0：没有读数据")
    ab = e.get("approved_by")
    if not isinstance(ab, str) or not prereg_commit or str(prereg_commit) not in ab:
        raise RuntimeError(f"oneshot_2026 条目的 approved_by（{ab!r}）里没有预登记提交号 {prereg_commit}：没有读数据")
    return e


def check_ledger(path, family):
    if not path or not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        n = sum(1 for ln in fh if ln.strip() and json.loads(ln).get("params", {}).get("family") == family)
    if n:
        raise RuntimeError(f"台账里已有 {n} 条 family={family} 的记录：2026 年只检验一次，不重测")
    return 0


def holdout_passed(path, cid):
    """封存段检验结果里 SO-02 候选 ① 的判定是不是“存活”。没给结果文件 = 不保留。"""
    if not path:
        return False
    with open(path, encoding="utf-8") as fh:
        js = json.load(fh)
    return js.get("candidates", {}).get(cid, {}).get("verdict") == "存活"


def _p(v):
    import numpy as np
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.2f}%"


def to_markdown(out, cfg, sha):
    L = ["# 2026 年一次性检验（family = y2026_oneshot）", "",
         f"- 配置 docs/Y2026_CONFIG.json（sha256 `{sha}`，预登记提交 {cfg['prereg_commit']}）；授权 {cfg['auth']}。",
         f"- 数据 {out['data'][0]}..{out['data'][1]}（T={out['T']}，N={out['N']}），只读一次；窗口前的数据一律不读。",
         "- 基准：同一股票池的主板等权，开盘到开盘，退市 −1，不扣费。判定只用“存活 / 淘汰 / 无法评估”；结论由审查方裁定。", "",
         "## 策略（扣费后年化超额 > 0、NW t ≥ 2.0、任何季度超额 ≥ −8%）", "",
         "| 策略 | 第一个调仓日 | H | K | 年化超额 | NW t | 最差季度超额 | 判定 |", "|---|---|---|---|---|---|---|---|"]
    for sid, x in out["strategies"].items():
        q = [v["excess"] for v in x.get("by_quarter", {}).values()]
        L.append(f"| {sid} | {x.get('first_rebalance', '—')} | {x.get('H', '—')} | {x.get('K', '—')} | "
                 f"{_p(x.get('ann_excess'))} | {x.get('nw_t', float('nan')):.2f} | {_p(min(q)) if q else '—'} | **{x['verdict']}** |")
    L += ["", "## 规则（被剔除组的超额 < 0、NW t ≤ −2）", "",
          "| 规则 | 第一个调仓日 | 期数 | 平均超额 | NW t | 判定 |", "|---|---|---|---|---|---|"]
    for rid, x in out["rules"].items():
        L.append(f"| {rid} | {x.get('first_rebalance', '—')} | {x.get('periods', '—')} | {_p(x.get('mean_excess'))} | "
                 f"{x.get('nw_t', float('nan')):.2f} | **{x['verdict']}** |")
    return "\n".join(L) + "\n"


def main(argv=None, loader=None, config_path=None, config_sha=None, scores=None, rule_masks=None, registry=None):
    ap = argparse.ArgumentParser(description="2026 年一次性检验（只在本机运行）")
    ap.add_argument("--data", required=True, help="只接受 local")
    ap.add_argument("--auth", required=True, help="用户签发的授权号（AUTH:Y2026-ONESHOT）")
    ap.add_argument("--holdout-results", default=None, help="封存段检验结果 JSON（SO-02 候选 ① 是否保留）")
    ap.add_argument("--trials", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if a.data != "local":
        raise SystemExit("2026 年一次性检验只读本机库（--data local）")
    from vinf.alpha import y2026 as Y
    path = config_path or Y.CONFIG_PATH
    want = CONFIG_SHA256 if config_sha is None else config_sha
    sha = Y.config_sha256(path)
    if not want:
        raise RuntimeError("预登记还没写（CONFIG_SHA256 为空）：不运行")                     # 1
    if sha != want:
        raise RuntimeError(f"配置的 sha256 {sha} 与预登记的 {want} 不一致：停下，不读数据")
    cfg = Y.load_config(path)
    if not cfg.get("prereg_commit"):
        raise RuntimeError("配置里没有预登记提交（prereg_commit）：不运行")
    if a.auth != cfg["auth"]:                                                                   # 2
        raise RuntimeError(f"授权号 {a.auth!r} 不是 {cfg['auth']}：不运行")
    so02 = next((s for s in cfg["strategies"] if s["kind"] == "holdout_candidate"), None)       # 3
    passed = bool(so02) and holdout_passed(a.holdout_results, so02["cid"])
    strategies, rules = Y.active(cfg, holdout_passed=passed)
    if os.path.exists(a.out):                                                                   # 4
        raise RuntimeError(f"{a.out} 已存在：2026 年只检验一次，不重跑")
    trials_path = a.trials
    if trials_path is None:
        from vinf.research.protocol import EXPERIMENTS_P
        check_ledger(EXPERIMENTS_P, cfg["family"])
    else:
        check_ledger(trials_path, cfg["family"])
    pit = tuple(cfg.get("pit_tables") or ())
    if registry is None:                                                                        # 5
        from vinf.research.protocol import _load_registry
        registry = _load_registry()
    check_registry(registry, cfg["family"], cfg["prereg_commit"], guard_calls(pit))
    if any(s["kind"] == "holdout_candidate" for s in strategies):                               # 6
        import lightgbm  # noqa: F401
    base = (loader or load_local)(cfg["family"], cfg["window"], pit)
    out = Y.run(base, cfg, strategies, rules, scores=scores, rule_masks=rule_masks)
    out.update({"config_sha256": sha, "prereg_commit": cfg["prereg_commit"], "holdout_candidate_kept": passed})
    from vinf.alpha import trials
    for kind, items in (("strategy", out["strategies"]), ("rule", out["rules"])):
        for iid, x in items.items():
            trials.register(STUDY, cfg["family"], iid, {"kind": kind, "config_sha256": sha}, *cfg["window"],
                            {k: x.get(k) for k in ("ann_excess", "nw_t", "mean_excess", "verdict")},
                            note="2026 年一次性检验", n_configs=1, _fallback_path=trials_path)
    md = to_markdown(out, cfg, sha)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    from vinf.alpha.research_pipeline import _clean
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(_clean(out), fh, ensure_ascii=False, indent=1)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
