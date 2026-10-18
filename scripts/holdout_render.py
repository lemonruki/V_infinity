# -*- coding: utf-8 -*-
"""用当前的结果模板（holdout.to_markdown）从封存段检验的结果 JSON 重新生成 Markdown（补充七第 2 条：“D-SO2-10 披露”小节）。
只读结果文件、不读任何数据、不登记试验；统计量一个都不重算。

    python scripts/holdout_render.py --json review/outbox/COMBO_HOLDOUT_RESULTS.json --out review/outbox/COMBO_HOLDOUT_RESULTS_RENDERED.md
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None):
    ap = argparse.ArgumentParser(description="封存段检验结果 JSON → Markdown（当前模板）")
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from vinf.alpha import holdout as HO
    if os.path.abspath(a.out) == os.path.abspath(os.path.splitext(a.json)[0] + ".md"):
        raise SystemExit("不覆盖运行时写出的原始 Markdown：换一个输出文件名")
    with open(a.json, encoding="utf-8") as fh:
        out = json.load(fh)
    md = HO.to_markdown(out)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
