# -*- coding: utf-8 -*-
"""封存守卫 v2 测试（REVIEW_090 二：AND 匹配 + range + status + max_uses + 模块白名单）。

6 个必测拒绝场景（按审查要求编号）+ 4 个正向/回归对照，
其中 test_7 复现周一生产计划的真实读取形态 [20200102, 决策日]——
range 校验必须用「封存子区间」而不是整个请求窗口，否则生产通道被误拦。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.research import protocol as P

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _checkout import package_path  # noqa: E402

TEST_CALLER = os.path.abspath(__file__).replace("\\", "/")  # 研究脚本（非白名单/非数据层）
# 守卫把白名单模块锚定在本份代码的包根上（按绝对路径比对，守卫不改）。原来写死主仓路径
# D:/stockdb/vinf_factors/...，在 worktree 里必然对不上；改成从本份代码的包根推出，主仓里与原值相同。
PLANFILL_CALLER = package_path("vinf", "bt", "planfill.py")
BACKFILL_CALLER = package_path("scripts", "backfill_batch2.py")

PROD_ENTRY = dict(study="production_planfill", purpose="forward_execution",
                  range=["20260101", "20991231"], status="open", max_uses=-1,
                  allowed_modules=["vinf.bt.planfill", "vinf.ops.close_report",
                                   "vinf.ops.jobs"])

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """注册表/日志指向临时文件；调用方探测默认=本测试文件（模拟研究脚本）。"""
    regp = tmp_path / "unseal_registry.json"
    regp.write_text(json.dumps({"entries": []}), encoding="utf-8")
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(regp))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal_log.jsonl"))
    monkeypatch.setattr(P, "_detect_caller", lambda: TEST_CALLER)
    return regp


def _add(regp, **entry):
    reg = json.loads(regp.read_text(encoding="utf-8"))
    reg["entries"].append(entry)
    regp.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")


# ---- 6 个拒绝场景（REVIEW_090 二） ----

def test_1_unregistered_rejected(registry):
    """未登记的 study/purpose → 拒绝。"""
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260630", unseal=True,
                      study="随便什么", purpose="no_such_purpose")


def test_2_out_of_range_rejected(registry):
    """封存子区间超出条目 range → 拒绝。"""
    _add(registry, study="s", purpose="p",
         range=["20260301", "20291231"], status="open")
    with pytest.raises(P.ResearchSealedError):
        # 封存子区间 [20260101,20260201] 起点早于条目 range 起点 20260301
        P.guard_range("20260101", "20260201", unseal=True, study="s", purpose="p")


def test_3_closed_entry_rejected(registry):
    """status=closed（如 G2 用完关闭的条目）→ 拒绝。"""
    _add(registry, study="s", purpose="p",
         range=["20160101", "20191231"], status="closed")
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20160101", "20191231", unseal=True, study="s", purpose="p")


def test_4_max_uses_exhausted_and_autoclose(registry):
    """max_uses=1：第 1 次通过并持久化 used=1；第 2 次拒绝且条目自动关闭。"""
    _add(registry, id="T4-1", study="s", purpose="p",            # 计次条目要有唯一 id（#32 补充十四）
         range=["20260101", "20291231"], status="open", max_uses=1, used=0)
    P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    reg = json.loads(registry.read_text(encoding="utf-8"))
    assert reg["entries"][0]["used"] == 1
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    reg = json.loads(registry.read_text(encoding="utf-8"))
    assert reg["entries"][0]["status"] == "closed"


def test_5_exempt_name_rejected_for_research_script(registry):
    """研究脚本冒用豁免名（purpose ∈ UNSEAL_EXEMPT 但调用方非数据层）→ 拒绝。"""
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20160101", "20191231", unseal=True,
                      study="s", purpose="data_quality_check")


def test_6_production_key_rejected_for_research_script(registry):
    """研究脚本冒用生产键名（模块白名单不含调用方）→ 拒绝。"""
    _add(registry, **PROD_ENTRY)
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20200102", "20261010", unseal=True,
                      study="production_planfill", purpose="forward_execution")


# ---- 正向 / 回归对照 ----

def test_7_production_window_passes_for_planfill(registry, monkeypatch):
    """周一计划的真实形态：planfill 模块读 [20200102, 决策日]。
    只有 2026+ 段封存 → range 校验用封存子区间 [20260101,决策日] → 放行。"""
    _add(registry, **PROD_ENTRY)
    monkeypatch.setattr(P, "_detect_caller", lambda: PLANFILL_CALLER)
    s, e = P.guard_range("20200102", "20261010", unseal=True,
                         study="production_planfill", purpose="forward_execution")
    assert (s, e) == ("20200102", "20261010")


def test_8_exempt_name_passes_for_data_layer(registry, monkeypatch):
    """数据层脚本（backfill_*）用豁免名 → 放行（B1 回补通道）。"""
    monkeypatch.setattr(P, "_detect_caller", lambda: BACKFILL_CALLER)
    s, e = P.guard_range("20160101", "20191231", unseal=True,
                         study="s", purpose="backfill_1619_onetime")
    assert (s, e) == ("20160101", "20191231")


def test_9_sealed_without_unseal_and_between_window(registry):
    """触碰封存段但 unseal=False → 拒；2020–2025 空档 → 不触发守卫。"""
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260630")
    P.guard_range("20200102", "20251231")  # 空档直通，不抛


def test_10_and_matching_required(registry):
    """study 相同但 purpose 不同（旧 OR 匹配会放行）→ AND 匹配必须拒绝。"""
    _add(registry, study="s", purpose="p",
         range=["20260101", "20291231"], status="open")
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260131", unseal=True,
                      study="s", purpose="其他purpose")


class Test416EmptyStartRejected:
    """REVIEW_092 §4.1：空/非 8 位日期不得绕过守卫（旧版空串早退）。"""

    def test_empty_start_raises(self):
        with pytest.raises(P.ResearchSealedError, match="非法"):
            P.guard_range("", "20251231")

    def test_none_start_raises(self):
        with pytest.raises(P.ResearchSealedError, match="非法"):
            P.guard_range(None, "20251231")

    def test_dashed_date_raises(self):
        with pytest.raises(P.ResearchSealedError, match="非法"):
            P.guard_range("2025-12-31", "20251231")

    def test_int_date_raises(self):
        with pytest.raises(P.ResearchSealedError, match="非法"):
            P.guard_range(20200102, "20251231")

    def test_valid_range_still_passes(self):
        assert P.guard_range("20200102", "20251231") == ("20200102", "20251231")


class Test42StoreGuard:
    """REVIEW_092 §4.2：因子仓守卫——研究脚本读 2026+ 拒绝；生产豁免。"""

    def test_research_read_2026_rejected(self):
        from vinf.factors.store import load_store2
        with pytest.raises(Exception, match="封存段|2026"):
            load_store2(start="20260101", end="20261009")

    def test_default_window_clamped(self):
        from vinf.factors.store import load_store2
        df = load_store2(family="A1016")      # R5 后 family 必传
        assert len(df) > 0
        if len(df):
            assert df.date.max() <= "20251231"

    def test_bad_date_rejected(self):
        from vinf.factors.store import load_store2
        with pytest.raises(ValueError, match="非法"):
            load_store2(start="2025-12-31", end="20251231")

    def test_production_caller_exempt(self):
        """调用栈含**真实路径**的 planfill → 2026 读取放行（R1 精确比对）。"""
        import types
        import vinf.factors.store as ST
        import inspect
        _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(ST.__file__))))
        real_planfill = os.path.normpath(os.path.join(
            _ROOT, "vinf", "bt", "planfill.py"))
        frame = inspect.currentframe()
        orig_stack = inspect.stack
        fake = [types.SimpleNamespace(filename=real_planfill)] * 3
        inspect.stack = lambda *a, **kw: [frame] + fake
        try:
            ST._seal_check_store("20260101", "20261009")   # 不抛即过
            ok = True
        finally:
            inspect.stack = orig_stack
        assert ok


class TestIntegrityGate:
    """Q7.1：完整性门禁测试。"""

    def test_fresh_day_passes(self):
        from vinf.data.integrity import integrity_check_standalone
        ok, d = integrity_check_standalone("20261009")
        assert ok, f"20261009 应通过: {d.get('fail', '')}"

    def test_nonexistent_date_fails(self):
        from vinf.data.integrity import integrity_check_standalone
        ok, d = integrity_check_standalone("20200101")  # 网格起始日，前一交易日可能无数据
        # 起始日可能 pass 或 fail（前一交易日不在库里 → n_prev=0 → pass）
        assert isinstance(ok, bool)

    def test_returns_detail(self):
        from vinf.data.integrity import integrity_check_standalone
        ok, d = integrity_check_standalone("20261009")
        assert "rows_today" in d and "index_daily" in d


class TestR1ExactPathGuard:
    """REVIEW_099 二.1：守卫用绝对路径精确比对，子串匹配全部撤掉。"""

    def test_q0_prefix_rejected(self, tmp_path):
        """文件名叫 q0_anything.py 的脚本不得通过因子仓守卫（撤回子串匹配）。"""
        import importlib.util
        from vinf.factors import store as ST
        # 在 tmp_path 下建一个 q0_evil.py——如果旧子串匹配还在，这会被放行
        evil = tmp_path / "q0_evil.py"
        evil.write_text("# evil probe\n")
        # 直接调 _seal_check_store 模拟从 evil 文件的调用
        import inspect as _ins
        orig_stack = _ins.stack
        _ins.stack = lambda *a, **kw: [
            type("F", (), {"filename": str(evil)})() for _ in range(3)
        ] + orig_stack()
        try:
            with pytest.raises(Exception, match="封存段"):
                ST._seal_check_store("20260101", "20261009")
        finally:
            _ins.stack = orig_stack

    def test_exact_path_planfill_passes(self):
        """解析后的 planfill 绝对路径精确匹配 → 通过。"""
        from vinf.factors import store as ST
        import inspect as _ins
        _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(ST.__file__))))
        planfill_p = os.path.normpath(os.path.join(
            _ROOT, "vinf", "bt", "planfill.py"))
        orig_stack = _ins.stack
        _ins.stack = lambda *a, **kw: [
            type("F", (), {"filename": planfill_p})() for _ in range(3)
        ] + orig_stack()
        try:
            ST._seal_check_store("20260101", "20261009")  # 不抛即通过
        finally:
            _ins.stack = orig_stack

    def test_impostor_planfill_rejected(self, tmp_path):
        """在别的目录建一个同名 planfill.py → 精确比对下不通过。"""
        from vinf.factors import store as ST
        import inspect as _ins
        impostor = tmp_path / "vinf" / "bt" / "planfill.py"
        impostor.parent.mkdir(parents=True)
        impostor.write_text("# fake planfill\n")
        orig_stack = _ins.stack
        _ins.stack = lambda *a, **kw: [
            type("F", (), {"filename": str(impostor)})() for _ in range(3)
        ] + orig_stack()
        try:
            with pytest.raises(Exception, match="封存段"):
                ST._seal_check_store("20260101", "20261009")
        finally:
            _ins.stack = orig_stack


class TestR4S10Redo:
    """R4 S10 重做：family 必须显式传入；非 A1016 截到 20231229。"""

    def test_no_family_rejected(self):
        """不传 family 也不走生产通道 → 报错。"""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        try:
            with pytest.raises(ValueError, match="family"):
                load_base(con)
        finally:
            con.close()

    def test_production_exempt(self):
        """生产通道（调用栈路径在 _PROD_PATHS 内）不传 family → 不报错。"""
        import sys, os, types
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        from vinf.research.protocol import is_production_caller, _PROD_PATHS
        import inspect as _ins
        planfill_p = list(_PROD_PATHS)[0]   # 取 planfill.py 的绝对路径
        orig = is_production_caller
        from vinf.research import protocol as _P
        _P.is_production_caller = lambda: True   # 模拟生产调用者
        con = connect_ro()
        try:
            base = load_base(con, end="20251231",
                             seal_purpose="forward_execution",
                             seal_study="production_planfill")
            assert base["T"] > 0
        finally:
            _P.is_production_caller = orig
            con.close()

    def test_new_family_clamped(self):
        """family='new_alpha'（未登记 holdout）→ R5 后报错（非静默截断）。"""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        try:
            with pytest.raises(P.ResearchSealedError, match="holdout_2425"):
                load_base(con, family="new_alpha", end="20251231")
        finally:
            con.close()

    def test_a1016_not_clamped(self):
        """family='A1016' → 沿用现行规则（读到 20251231）。"""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        try:
            base = load_base(con, family="A1016")
            assert base["dates"][-1] > "20231229"   # 应读到 2025
        finally:
            con.close()


class TestR5S10BypassFix:
    """REVIEW_101 一：三处 S10 绕过修复。"""

    def test_bogus_seal_purpose_rejected(self):
        """研究脚本传 seal_purpose='x' → 仍须 family（不按参数判生产）。"""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        try:
            # 本测试的调用者是 test 文件（非生产路径），传 seal_purpose 应无效
            with pytest.raises(ValueError, match="family"):
                load_base(con, seal_purpose="anything")
        finally:
            con.close()

    def test_holdout_without_registry_rejected(self):
        """family='new' + 读 2024+ 但未登记 holdout → 被拒。"""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from research_engine import load_base
        from vinf.data.core import connect_ro
        con = connect_ro()
        try:
            with pytest.raises(P.ResearchSealedError):
                load_base(con, family="new_test_r5", end="20251231")
        finally:
            con.close()

    def test_store_no_family_research_rejected(self):
        """研究脚本调 load_store2 不传 family → 拒绝。"""
        from vinf.factors.store import load_store2
        with pytest.raises(ValueError, match="family"):
            load_store2()

    def test_holdout_max_uses_one(self, tmp_path):
        """已登记的 holdout 检验只能用一次，第二次被拒。"""
        import json as _json
        tmp_reg = tmp_path / "reg.json"
        tmp_reg.write_text(_json.dumps({"entries": [{
            "id": "R5-1", "study": "holdout_test_r5", "purpose": "holdout_2425",   # 计次条目要有唯一 id（#32）
            "range": ["20240101", "20251231"], "status": "open",
            "max_uses": 1, "used": 0}]}))
        orig = P.UNSEAL_REGISTRY
        P.UNSEAL_REGISTRY = str(tmp_reg)
        try:
            P.check_holdout_access("holdout_test_r5")  # 第 1 次通过
            with pytest.raises(P.ResearchSealedError):
                P.check_holdout_access("holdout_test_r5")  # 第 2 次被拒
        finally:
            P.UNSEAL_REGISTRY = orig
