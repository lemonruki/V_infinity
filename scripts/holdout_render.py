# -*- coding: utf-8 -*-
"""从封存段检验的结果 JSON 重新生成 Markdown（补充七第 2 条、补充九第 1 条）。冻结的 holdout.py 不改：
- 正文用冻结的 holdout.to_markdown 原样生成；
- 修正冻结模板里漏写 f 前缀的一处：“峰值内存 {_f(out.get('peak_gb'))} GB”原样输出了占位符，这里换成实际数值；
- 走 D-SO2-10 放行路径时，在末尾加“D-SO2-10 披露”小节（裁定编号、三类差异来源、轻微前视的说明）。
只读结果文件、不读任何数据、不登记试验；统计量一个都不重算；不覆盖运行时写出的原始 Markdown。

    python scripts/holdout_render.py --json review/outbox/COMBO_HOLDOUT_RESULTS.json --out review/outbox/COMBO_HOLDOUT_RESULTS_RENDERED.md
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


PEAK_PLACEHOLDER = "峰值内存 {_f(out.get('peak_gb'))} GB"


DSO210_AUTH = "AUTH:DSO210-PROCEED"


def dso210_disclosure(x):
    """“D-SO2-10 披露”小节（审查方 10-18 15:50 / 15:45，补充七第 2 条、补充八第 1 条）。只在走 D-SO2-10 放行路径时出现。"""
    c = x.get("candidates", {})
    rows = [f"| {cid} | {v['overlap_mean'] * 100:.1f}% | {v['ann_diff'] * 100:.2f} 个百分点 |" for cid, v in c.items()]
    return ["## D-SO2-10 披露", "",
            f"- **裁定编号 {x['ruling']}**；用户签发 `{DSO210_AUTH}`。",
            "- 2020–2023 一致性核对没有通过。D-SO2-10 接受标准第 2、3 条满足（下表）；**第 1 条（“差异归因于导出后的数据更新”）"
            "按原文不成立**：差异并不都来自导出后的更新。由用户裁定继续，理由是差异来源已查明、不是代码不一致、量级可以忽略。",
            f"- 不一致的特征：{', '.join(x.get('features_differ', [])) or '—'}。",
            "", "| 候选 | 2022–23 平均持仓重合度 | Top-K 扣费年化差 |", "|---|---|---|", *rows, "",
            "- **三类差异来源**：",
            "  1. **导出规则过滤**：快照导出时按“报告期 ≤ 20231231”剔除了前十大股东、股东户数的行，按“解禁日 ≤ 20231229”剔除了"
            "解禁行（解禁比例 202312 的 446 处差异）；本机 PIT 读取没有这两条过滤。",
            "  2. **源数据日期错误**：前十大股东和股东户数里有公告日早于报告期的行（报告期 20241130、20241208、20240104，"
            "2023 年 12 月就已生效）。",
            "  3. **导出后的更新**：快照导出以后，本机公告类表又有回补。",
            "- **轻微前视的可能**：PIT 读取没有拦截公告日早于报告期的行，2024–25 年可能存在同类轻微前视。冻结的计算代码不改；"
            "之后的研究由单独的 PR 在读取时剔除这类行（不进入本检验）。",
            f"- 运行前核对的数据指纹（四张公告类表）与影响评估报告一致：{', '.join(sorted((x.get('fingerprint') or {}).keys())) or '—'}。"]


def render(out):
    from vinf.alpha import holdout as HO
    md = HO.to_markdown(out)
    md = md.replace(PEAK_PLACEHOLDER, f"峰值内存 {HO._f(out.get('peak_gb'))} GB")
    if out.get("dso210"):
        md = md.rstrip("\n") + "\n\n" + "\n".join(dso210_disclosure(out["dso210"])) + "\n"
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description="封存段检验结果 JSON → Markdown（当前模板）")
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.abspath(a.out) == os.path.abspath(os.path.splitext(a.json)[0] + ".md"):
        raise SystemExit("不覆盖运行时写出的原始 Markdown：换一个输出文件名")
    with open(a.json, encoding="utf-8") as fh:
        out = json.load(fh)
    md = render(out)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
