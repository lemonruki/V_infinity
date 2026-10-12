# -*- coding: utf-8 -*-
"""A8 试验台账 + 封存强制测试。"""
import pytest

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _checkout import package_path  # noqa: E402

from vinf.research.protocol import (guard_range, ResearchSealedError,
                                    register_experiment, experiment_count,
                                    SEAL_FROM, SEAL2_FROM, SEAL2_TO)

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def test_guard_2020_2025_passes():
    """设计段 2020-2025 不触碰任何封存段，直接通过。"""
    assert guard_range("20200101", "20251231") == ("20200101", "20251231")


def test_guard_2016_2019_blocked():
    """第二个封存段 2016-2019 不可读。"""
    with pytest.raises(ResearchSealedError, match="2016-2019"):
        guard_range("20160101", "20191231")


def test_guard_2016_unseal():
    """解封后可读（v2：豁免名只对数据层调用方生效——REVIEW_090 二）。

    直接调用（研究脚本上下文）用豁免名会被拒，见
    test_seal_guard_v2.test_5；这里模拟数据层脚本路径验证可读。"""
    import vinf.research.protocol as P
    orig = P._detect_caller
    P._detect_caller = lambda: package_path("scripts", "backfill_batch2.py")   # 本份代码的数据层脚本（主仓 / worktree 都成立）
    try:
        assert guard_range("20160101", "20191231", unseal=True,
                           purpose="A10_truncation_test") == ("20160101", "20191231")
    finally:
        P._detect_caller = orig


def test_guard_2026_blocked():
    """2026+ 不可读。"""
    with pytest.raises(ResearchSealedError, match="2026"):
        guard_range("20260101", "20261231")


def test_guard_overlap_both():
    """跨两个封存段的区间报两个段名。"""
    with pytest.raises(ResearchSealedError, match="2016-2019.*2026"):
        guard_range("20150101", "20261231")


def test_guard_between_segments():
    """两个封存段之间的 2020-2025 通过。"""
    assert guard_range("20200101", "20251231") == ("20200101", "20251231")


def test_experiment_count():
    """台账有记录。"""
    n = experiment_count()
    assert n > 0, "台账应有试验记录"


def test_guard_unregistered_unseal_rejected():
    """R4：unseal=True 但 study 不在注册表中 → 拒绝。"""
    with pytest.raises(ResearchSealedError, match="未在.*登记"):
        guard_range("20160101", "20191231", unseal=True,
                    purpose="random_purpose_no_registry", study="no_such_study")


def test_guard_exempt_purpose_allowed():
    """R4：豁免项（A10/质检/回补）可以通过（v2：限数据层调用方）。"""
    import vinf.research.protocol as P
    orig = P._detect_caller
    P._detect_caller = lambda: package_path("scripts", "prep_daily.py")
    try:
        assert guard_range("20160101", "20191231", unseal=True,
                           purpose="A10_truncation_test") == ("20160101", "20191231")
    finally:
        P._detect_caller = orig
