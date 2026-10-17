# -*- coding: utf-8 -*-
"""导出特征登记表 FEATURE_REGISTRY.md（C1）。

自动 import vinf/alpha/features_*.py（登记全部特征），再用 registry.export_markdown()
生成表格。输出不含时间戳，内容只由登记表决定，所以可以在 CI 里核对是否过期。

用法：
  python scripts/export_registry.py            # 写 ROOT/FEATURE_REGISTRY.md
  python scripts/export_registry.py --check    # 只核对，与登记表不一致时退出码 1
  python scripts/export_registry.py --out PATH # 写到别处
"""
import argparse
import importlib
import os
import pkgutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEFAULT_OUT = os.path.join(ROOT, "FEATURE_REGISTRY.md")

HEADER = """# 特征登记表（自动生成，勿手改）

由 `python scripts/export_registry.py` 从 `vinf/alpha/registry.py` 的 REGISTRY 生成；
新增或修改特征后重跑本脚本。CI 用 `--check` 核对本文件没有过期。

- 预期方向：事先假设（sign_prior），**不是检验结论**；`未知` = 不预设方向。`未知（冻结 ±）` = 衰减监控用的方向，
  只用 2020–2021 淘汰窗口的平均 IC 算一次并冻结（`vinf/alpha/frozen_signs.json`），也不是检验结论。
- 数据：特征声明的输入网格，必须都在 `registry.ALLOWED_INPUTS`（point-in-time 的 T×N 网格）里。
- 预热：需要的历史交易日数（lookback）。
"""


def load_all_features():
    """import vinf.alpha 下所有 features_* 模块（按模块名排序，登记顺序确定）。"""
    import vinf.alpha as pkg
    mods = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__)
                  if m.name.startswith("features_"))
    for m in mods:
        importlib.import_module(f"vinf.alpha.{m}")
    return mods


def render():
    from vinf.alpha import registry as R
    from vinf.alpha import cards as C
    mods = load_all_features()
    by_cat = {}
    for f in R.REGISTRY.values():
        by_cat[f.category] = by_cat.get(f.category, 0) + 1
    summary = "，".join(f"{c} {n}" for c, n in by_cat.items())
    lines = [HEADER,
             f"共 {len(R.REGISTRY)} 个特征（{summary}）；来源模块：{', '.join(mods)}。",
             "",
             R.export_markdown(),
             "",
             "## 候选卡（`vinf/alpha/cards.py`，定义见 `docs/ALPHA_CANDIDATES.md`）",
             "",
             "试验次数 = 卡片参数网格的大小（每个特征、每个事件定义各 1 次）。卡片只定义“测什么”，不代表有效。",
             "",
             C.export_markdown(),
             ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="导出 FEATURE_REGISTRY.md")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true",
                    help="只核对，不写文件；不一致时退出码 1")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        try:
            with open(args.out, encoding="utf-8") as f:
                cur = f.read()
        except FileNotFoundError:
            cur = None
        if cur != text:
            print(f"[export_registry] {args.out} 已过期或不存在："
                  "请运行 python scripts/export_registry.py 并提交")
            return 1
        print(f"[export_registry] {args.out} 与登记表一致")
        return 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"[export_registry] 已写 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
