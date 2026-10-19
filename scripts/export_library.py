# -*- coding: utf-8 -*-
"""导出因子库清单 docs/LIB_CATALOG.md（自动生成，勿手改；--check 核对是否过期）。

    python scripts/export_library.py [--check]
"""
import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "LIB_CATALOG.md")


def render():
    from vinf.alpha import library as L
    L.load_all()
    s = L.summary()
    ok = [e.name for e in L.LIB_CATALOG if e.status == "ok"]
    lines = ["# 因子库清单（自动生成，勿手改；`python scripts/export_library.py`）", "",
             "状态：ok = 可计算、进入库内 W2（每个 1 次试验）；数据缺 = 快照里没有输入；重复 = 与主登记表或库内更早的公式"
             "每个截面排序完全相同或相反。sign_prior 是文献方向（Alpha101 / Alpha191 原式记 +1，Alpha158 记 0），不是检验结论。", "",
             "| 来源 | ok | 数据缺 | 重复 | 合计 |", "|---|---|---|---|---|"]
    for o, c in s.items():
        lines.append(f"| {o} | {c['ok']} | {c['数据缺']} | {c['重复']} | {sum(c.values())} |")
    lines += [f"| 合计 | {sum(c['ok'] for c in s.values())} | {sum(c['数据缺'] for c in s.values())} | "
              f"{sum(c['重复'] for c in s.values())} | {len(L.LIB_CATALOG)} |", "",
              f"可计算清单（登记顺序）的 sha256：`{hashlib.sha256(','.join(ok).encode()).hexdigest()}`", "",
              "出处列：文献或 Qlib 源码的位置（D-SO2 第 4 条）。公式按对原文的记忆实现，Zcode 用本机已有的 alpha101 / 158 / 191 "
              "计算结果交叉核对。", "",
              "| # | 名字 | 来源 | 状态 | sign_prior | 输入字段 | 回看 | 原式 | 说明 | 出处 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    k = 0
    for e in L.LIB_CATALOG:
        num = ""
        if e.status == "ok":
            k += 1
            num = str(k)
        note = (f"与 {e.dup_of} 重复：" if e.dup_of else "") + (e.note or "")
        esc = lambda x: str(x).replace("|", "\\|")                 # noqa: E731
        lines.append(f"| {num} | {e.name} | {e.origin} | {e.status} | "
                     f"{'' if e.status != 'ok' else f'{e.sign_prior:+d}'} | {', '.join(e.fields)} | "
                     f"{e.lookback if e.status == 'ok' else ''} | `{esc(e.formula)}` | {esc(note)} | {esc(L.source_of(e))} |")
    return "\n".join(lines) + "\n"


def ok_names():
    from vinf.alpha import library as L
    L.load_all()
    return [e.name for e in L.LIB_CATALOG if e.status == "ok"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = render()
    if a.check:
        try:
            with open(OUT, encoding="utf-8") as fh:
                cur = fh.read()
        except FileNotFoundError:
            cur = None
        if cur != text:
            print(f"[export_library] {OUT} 已过期：请运行 python scripts/export_library.py 并提交")
            return 1
        print(f"[export_library] {OUT} 与库一致")
        return 0
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"[export_library] 写入 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
