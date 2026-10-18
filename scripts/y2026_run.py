# -*- coding: utf-8 -*-
"""2026 年一次性检验（SO-20261018-01 第三节 4）。**需要 Zcode 在本机运行；预登记还没写，现在运行会被拒绝。**

    python scripts/y2026_run.py --data local --auth AUTH:Y2026-ONESHOT [--holdout-results <封存段结果 json>]
                                [--trials <台账>] [--out review/outbox/Y2026_RESULTS.md]

运行前依次核对（任何一项不通过就停下，不读数据）：
1. docs/Y2026_CONFIG.json 的 sha256 与预登记写死的 CONFIG_SHA256 一致（预登记之前 CONFIG_SHA256 为空 → 拒绝），
   配置里的 prereg_commit 不为空；
2. --auth 等于配置里的授权号（用户另签 AUTH:Y2026-ONESHOT）；
3. 候选：没有 pending 的条目；最多 3 个策略 + 2 条规则；SO-02 候选 ① 只在 --holdout-results 里它的判定为“存活”时保留；
4. 输出文件还不存在、台账里还没有 family = y2026_oneshot 的记录（只检验一次）；
5. 用到 SO-02 候选 ① 时 LightGBM 已安装（没装直接报错，不降级）。
然后读一次本机 2026-01-02..2026-10-16，算统计量，每个策略、每条规则各登记 1 次试验，写出 Markdown 与同名 JSON。

**数据读取还没接上（需要审查方裁定，红线 4 不改守卫）**：现有守卫下，非 A1016 家族读 2023-12-29 以后要过
check_holdout_access（只认 purpose = holdout_2425 的条目），读 2026 年还要过 guard_range(unseal=True)；PITGrids 的 s10_guard
对 2026 年不提供解封参数，所以 PIT 类网格（排雷名单里的资金流等因子要用）目前读不了 2026 年。load_local 在裁定之前直接报错。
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


def load_local(family, window):
    raise NotImplementedError(
        "2026 年的本机读取还没接上：现有守卫要求 holdout_2425 条目、PITGrids 不能解封 2026 年。"
        "需要审查方裁定读取方式（守卫不改，红线 4），预登记里写明后再接上")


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


def main(argv=None, loader=None, config_path=None, config_sha=None, scores=None, rule_masks=None):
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
    if any(s["kind"] == "holdout_candidate" for s in strategies):                               # 5
        import lightgbm  # noqa: F401
    base = (loader or load_local)(cfg["family"], cfg["window"])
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
