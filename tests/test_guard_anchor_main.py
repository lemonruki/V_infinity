# -*- coding: utf-8 -*-
r"""守卫锚定的生产根目录，用写死的期望值核对（不是“照答案对答案”）。

其他测试用 tests/_checkout.package_path() 推出调用方路径，推导规则与守卫相同；守卫一旦算错包根，那些测试会跟着一起错。
这里直接断言：守卫锚定的生产 / 数据层模块路径，规范化后正好是 D:/stockdb/vinf_factors/ 下的对应文件。
**显式开关**：只有设置了环境变量 VINF_PROD_ANCHOR_CHECK=1 才运行，否则 skip——只在生产目录验收时由 Zcode 显式开启。
不按平台或 .git 推断：Zcode 本机还有 D:\stockdb\cloud_repo 这类普通 clone（同样是 Windows、.git 是目录），
在那里运行会误报失败。部署到生产目录前，Zcode 必须在 D:\stockdb\vinf_factors 里带这个变量跑一次，
结果是 passed 才算通过，skipped 不算（见 PR #1 描述）。开关打开时在别的目录运行就是失败，不会静默 skip。"""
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

SWITCH = "VINF_PROD_ANCHOR_CHECK"
pytestmark = pytest.mark.skipif(
    os.environ.get(SWITCH) != "1",
    reason=f"只在生产目录验收时由 Zcode 显式开启（{SWITCH}=1，在 D:\\stockdb\\vinf_factors 里运行）；"
           "其他位置（云端、worktree、cloud_repo 等普通 clone）的包根本来就不在生产目录")


def _norm(p):
    return os.path.normcase(os.path.normpath(p))


def _expected(rel):
    return _norm(os.path.join(EXPECTED_ROOT, *rel.split("/")))


def test_running_in_main_checkout():
    assert is_main_checkout(), "开关已打开，但当前目录不是主仓（.git 不是目录）"


def test_guard_package_root_is_main_repo():
    assert _norm(P._PKG_ROOT) == _norm(EXPECTED_ROOT)


@pytest.mark.parametrize("rel", PROD_FILES + DATA_FILES)
def test_package_path_resolves_to_main_repo_file(rel):
    assert _norm(package_path(*rel.split("/"))) == _expected(rel)


def test_guard_production_paths_are_main_repo_files():
    assert {_norm(p) for p in P._PROD_PATHS} == {_expected(r) for r in PROD_FILES}
