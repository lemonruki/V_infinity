# -*- coding: utf-8 -*-
"""CLOUD_REPO_FIX §三.4：给依赖本机数据库的测试文件加 `pytestmark = pytest.mark.needs_db`。

用 AST 定位**模块顶层**最后一个 import/assign 语句之后插入（幂等：已含
needs_db 的文件跳过）。用法：
    python scripts/mark_needs_db.py            # 默认 11 个真实库测试文件
    python scripts/mark_needs_db.py a.py b.py  # 指定文件
"""
import ast
import sys

DEFAULT_FILES = [
    "tests/test_data_contract.py", "tests/test_executor_equiv.py",
    "tests/test_executor_p0.py", "tests/test_fill_jobs.py",
    "tests/test_golden_regime5.py", "tests/test_l0.py",
    "tests/test_plan_production.py", "tests/test_auction_full.py",
    "tests/test_engine_regression.py", "tests/test_l0_limits_industry.py",
    "tests/test_seal_guard_v2.py",
]
MARK = "\npytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过\n"


def insert_pos(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    last = 0
    for node in tree.body:                    # 只看模块顶层
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign,
                             ast.Expr, ast.If)):
            last = max(last, node.end_lineno)
        else:
            break                             # 首个 class/def 之前停下
    return src, lines, last


def main():
    files = sys.argv[1:] or DEFAULT_FILES
    for f in files:
        src, lines, last = insert_pos(f)
        if "needs_db" in src:
            print(f, "already marked")
            continue
        head = "".join(lines[:last])
        tail = "".join(lines[last:])
        open(f, "w", encoding="utf-8", newline="").write(head + MARK + tail)
        print(f, f"marked after line {last}")


if __name__ == "__main__":
    main()
