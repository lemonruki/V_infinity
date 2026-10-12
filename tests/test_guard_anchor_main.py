# -*- coding: utf-8 -*-
"""守卫锚定的生产根目录，用写死的期望值核对（不是“照答案对答案”）。

其他测试用 tests/_checkout.package_path() 推出调用方路径，推导规则与守卫相同；守卫一旦算错包根，那些测试会跟着一起错。
这里直接断言：守卫锚定的生产 / 数据层模块路径，规范化后正好是 D:/stockdb/vinf_factors/ 下的对应文件。
只在本机主仓（Windows，且 .git 是目录）运行；云端（Linux 克隆）和 git worktree 里 skip。"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _checkout import is_main_checkout, package_path  # noqa: E402

from vinf.research import protocol as P  # noqa: E402

EXPECTED_ROOT = "D:/stockdb/vinf_factors"
PROD_FILES = ("vinf/bt/planfill.py", "vinf/ops/jobs.py", "vinf/factors/rebuild.py")
DATA_FILES = ("scripts/backfill_batch2.py", "scripts/backfill_1619.py", "scripts/backfill_001914.py",
              "scripts/prep_daily.py")

pytestmark = pytest.mark.skipif(
    not (sys.platform == "win32" and is_main_checkout()),
    reason="只在本机主仓（Windows，.git 是目录）运行：云端是 Linux 克隆、worktree 的 .git 是文件，"
           "它们的包根本来就不在 D:/stockdb/vinf_factors，守卫按设计不会把它们当成生产路径")


def _norm(p):
    return os.path.normcase(os.path.normpath(p))


def _expected(rel):
    return _norm(os.path.join(EXPECTED_ROOT, *rel.split("/")))


def test_guard_package_root_is_main_repo():
    assert _norm(P._PKG_ROOT) == _norm(EXPECTED_ROOT)


@pytest.mark.parametrize("rel", PROD_FILES + DATA_FILES)
def test_package_path_resolves_to_main_repo_file(rel):
    assert _norm(package_path(*rel.split("/"))) == _expected(rel)


def test_guard_production_paths_are_main_repo_files():
    assert {_norm(p) for p in P._PROD_PATHS} == {_expected(r) for r in PROD_FILES}
