# -*- coding: utf-8 -*-
"""开工令 SO-20261012-02 的总表：每个因子在各阶段的判定、累计试验数、封存段候选。

    python scripts/longrun_summary.py --trials <台账> [--w2e w2e.json] [--w3 w3.json] [--lib-w2 lib_w2.json]
                                      [--lib-w3 lib_w3.json] [--combo combo.json] [--bench COMBO_BENCHMARK.json]
                                      --out <Markdown 文件>

只汇总各阶段已经写出的结果文件（不计算、不登记试验）；缺的阶段记“未运行”。只用“淘汰 / 存活 / 无法评估”。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

W2_SURVIVORS = ("mom_20", "mom_60", "vol_20", "vol_60", "downside_vol_20", "skew_20", "max_ret_20", "amihud_20",
                "turnover_20", "turn_shock", "intraday_20", "e1_spike_fade", "e2_holder_drop", "e3_inst_net_5",
                "e3_hot_net_5", "turnover_rate_20", "lu_streak", "lu_count_20", "lu_break_20", "lu_seal_5",
                "top10_conc_chg", "e10_high_break")


def w2_verdicts(path=None):
    """SO-20261012-01 的 W2 判定（docs/SO-20261012-01/W2_RESULTS.md 第 2 节的表）：{特征: “存活” / “淘汰（weak）” …}。"""
    import re
    path = path or os.path.join(ROOT, "docs", "SO-20261012-01", "W2_RESULTS.md")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            m = re.match(r"^\| (\d+) \| ([a-z0-9_]+) \|.*\| ([^|]+) \|\s*$", ln)
            if m:
                out[m.group(2)] = m.group(3).strip()
    for n in ("e6_fcst_upgrade_60", "e10_seal_ratio"):
        if n in out:
            out[n] = "无法评估（D-SO1-2，原判定作废）"
    return out


def _load(p):
    if not p:
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def build(trials_path, w2e=None, w3=None, lib_w2=None, lib_w3=None, combo=None, bench=None):
    from vinf.alpha import longrun
    rows = {}

    def put(name, stage, v):
        rows.setdefault(name, {})[stage] = v
    for n, v in w2_verdicts().items():                       # SO-20261012-01 的 W2（58 个主特征）
        put(n, "W2", v)
    for n in W2_SURVIVORS:
        put(n, "W2", "存活（sign_flip → lu_seal_5_neg）" if n == "lu_seal_5" else "存活")
    put("lu_seal_5_neg", "W2", "新假设（D-SO1-2）")
    for n in ("e6_fcst_upgrade_60", "e10_seal_ratio"):
        put(n, "W2", "无法评估（D-SO1-2）")
    if w2e:
        for n, x in w2e["features"].items():
            put(n, "W2E", f"{x['verdict']}（{x['reason']}）")
    if w3:
        for n, x in {**w3["features"], **w3.get("events", {})}.items():
            put(n, "W3", f"{x['verdict']}（{x['reason']}）")
    if lib_w2:
        surv = set(lib_w2.get("survivors", []))
        tight = lib_w2.get("tight") or {}
        for n, s in (lib_w2.get("elimination") or {}).items():
            why = tight.get(n, s)
            put(n, "库 W2", f"{'存活' if n in surv else '淘汰'}（{why}）")
    if lib_w3:
        for n, x in lib_w3["features"].items():
            put(n, "库 W3", f"{x['verdict']}（{x['reason']}）")
    led, tot = longrun.ledger_summary(trials_path)
    cands = list((combo or {}).get("candidates", []))
    if bench:      # D-SO2-7 的基准过滤（只减少候选）；D-SO2-8 已撤回，代码保留但不启用
        cands = [c for c in cands if bench["candidates"].get(c, {}).get("send_to_holdout")]
    return rows, led, tot, cands, (combo or {}).get("best"), bool(bench)


def to_markdown(rows, led, tot, cands, best, bench_filtered=False):
    stages = ("W2", "W2E", "W3", "库 W2", "库 W3")
    L = ["# SO-20261012-02 总表（只报“淘汰 / 存活 / 无法评估”；结论由审查方裁定）", "",
         "## 累计试验（AUTH:FACTORY-LONGRUN-700）", "", "| 阶段 | family | 上限 | 已用 |", "|---|---|---|---|"]
    for s, v in led.items():
        L.append(f"| {s} | {v['family']} | {v['cap']} | {v['used']} |")
    L += [f"| 合计 | — | 700 | {tot} |", "", "## 各因子各阶段的判定", "",
          "| 因子 | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
    for n, r in rows.items():
        if not any(k in r for k in stages[1:]) and r.get("W2") is None:
            continue
        L.append(f"| {n} | " + " | ".join(r.get(s, "—") for s in stages) + " |")
    L += ["", "## 组合网格", "", f"- 最优配置（用于挑选，不是独立证据）：{best or '未运行'}",
          f"- 封存段候选（只在本机由 Zcode 检验"
          f"{'；按 --bench 去掉了未超过同期主板等权基准的候选' if bench_filtered else ''}）："
          f"{', '.join(cands) if cands else '未运行 / 无'}"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True)
    for k in ("w2e", "w3", "lib-w2", "lib-w3", "combo", "bench"):
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    md = to_markdown(*build(a.trials, _load(a.w2e), _load(a.w3), _load(a.lib_w2), _load(a.lib_w3), _load(a.combo),
                                 _load(a.bench)))
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"[summary] → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
