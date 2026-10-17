# -*- coding: utf-8 -*-
"""REVIEW_128：zscan_batch3.attach_grids 的守卫测试（SO-20261018-01 补充 10-18 03:25 改写为 pytest 断言）。

(a) 不传 family → TypeError（family 是必填参数）；
(b) 日期碰到封存段（2024+）且注册表里没有授权 → ResearchSealedError（只捕获这一种异常）；
(c) 设计期 2020–2023 → 正常读出并挂上 bb_* 网格；要读本机库，标 needs_db（云端自动跳过）。
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def make_mock_base(dates):
    """最小 base（只有 dates / codes / T / N）。"""
    return {"dates": list(dates), "codes": ["000001", "000002"], "T": len(dates), "N": 2}


def test_a_family_required():
    from vinf.alpha.zscan_batch3 import attach_grids
    base = make_mock_base(["20200102", "20200103"])
    with pytest.raises(TypeError):
        attach_grids(base)                               # 故意不传 family
    assert "bb_flag" not in base


def test_b_sealed_without_registry_entry(monkeypatch):
    from vinf.alpha.zscan_batch3 import attach_grids
    from vinf.research import protocol as P
    import vinf.data.core as core
    monkeypatch.setattr(P, "_load_registry", lambda: {"entries": []})        # 没有任何授权条目
    connected = []
    monkeypatch.setattr(core, "connect_ro", lambda *a, **k: connected.append(1))
    base = make_mock_base(["20240102", "20240103"])
    with pytest.raises(P.ResearchSealedError):
        attach_grids(base, family="zscan_test_unauthorized")
    assert not connected and "bb_flag" not in base       # 守卫在连库之前拦下


@pytest.mark.needs_db
def test_c_design_period_reads():
    from vinf.alpha.zscan_batch3 import attach_grids
    base = make_mock_base(["20200102", "20200103", "20200106"])
    attach_grids(base, family="zscan_v1")
    for k in ("bb_flag", "bb_net", "bb_sell_dom"):
        assert k in base and np.asarray(base[k]).shape == (base["T"], base["N"])
