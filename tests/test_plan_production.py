# -*- coding: utf-8 -*-
"""REVIEW_090 一.3：plan_next_day 生产路径测试。

验证：
1. plan_next_day 能用决策日 20261009 跑通（不被封存线挡住）
2. targets 不为空（engine2.plan_day 边界修复：决策日=base 末日）
3. targets 里没有 ST 股票
4. targets 全部是 60/000/001/002/003 开头（主板）

账本隔离：LEDGER_DIR 指向临时目录——R5 防重复写入会让真实账本目录下的
第二次运行全部 ERROR（首版教训：1 passed + 5 errors，plan 20261009 已存在）。
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


@pytest.fixture(scope="module")
def plan_result(tmp_path_factory):
    """跑一次 plan_next_day（隔离账本），用 20261009（周五）作为决策日。"""
    from vinf.bt import planfill
    from vinf.bt.planfill import plan_next_day
    orig = planfill.LEDGER_DIR
    planfill.LEDGER_DIR = str(tmp_path_factory.mktemp("ledger_main300k_test"))
    try:
        result = plan_next_day("main_300k_test", 300_000,
                               board_permission="main",
                               decision_date="20261009")
    finally:
        planfill.LEDGER_DIR = orig
    return result


class TestPlanNextDay:
    def test_plan_completes(self, plan_result):
        """plan_next_day 能跑完（不被封存线挡住）。"""
        plan, ledger = plan_result
        assert plan is not None, "plan 为 None——可能被 load_base 的封存线拦截"

    def test_targets_not_empty(self, plan_result):
        """targets 不为空。"""
        plan, _ = plan_result
        targets = plan.get("targets", []) if isinstance(plan, dict) else plan
        assert len(targets) > 0, "targets 为空"

    def test_no_st_stocks(self, plan_result):
        """targets 里没有 ST 股票（exclude_all 生效）。"""
        import sqlite3
        plan, _ = plan_result
        targets = plan.get("targets", []) if isinstance(plan, dict) else plan

        con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
        for tgt in targets:
            code = tgt if isinstance(tgt, str) else tgt.get("code", tgt.get("ts_code", ""))
            bare = str(code)[:6]
            ts = bare + (".SH" if bare[:2] == "60" else ".SZ")
            row = con.execute(
                "SELECT name FROM stock_basic_L WHERE ts_code=?", (ts,)).fetchone()
            name = row[0] if row else ""
            assert "ST" not in name, f"{code} ({name}) 含 ST——exclude_all 未生效！"
            assert not name.startswith("S") or name.startswith("ST"), \
                f"{code} ({name}) S 前缀（未股改）——应被剔除"
        con.close()

    def test_all_main_board(self, plan_result):
        """targets 全部是 60/000/001/002/003 开头（主板）。"""
        plan, _ = plan_result
        targets = plan.get("targets", []) if isinstance(plan, dict) else plan
        for tgt in targets:
            code = str(tgt if isinstance(tgt, str) else tgt.get("code", tgt.get("ts_code", "")))
            bare = code[:6]
            assert bare[:2] == "60" or bare[:3] in ("000", "001", "002", "003"), \
                f"{code} 不是主板（前缀 {bare[:3]}）"

    def test_plan_written_to_ledger(self, plan_result):
        """计划已写入冻结账本。"""
        _, ledger = plan_result
        assert ledger is not None, "ledger 为 None"

    def test_top2k_scores_in_ledger(self, plan_result):
        """R3：plan 写账本时 metadata 带前 2K 只分数（降序、≤2000、含 rank1）。"""
        plan, ledger = plan_result
        entry = ledger.get_plan("20261009")
        assert entry is not None, "账本无 20261009 计划"
        top = entry.get("metadata", {}).get("top2k_scores")
        assert isinstance(top, list) and 0 < len(top) <= 2000, \
            f"top2k_scores 长度异常: {None if top is None else len(top)}"
        scores = [s for _, s in top]
        assert scores == sorted(scores, reverse=True), "分数未按降序排列"
        assert all(isinstance(c, str) and len(c) == 6 for c, _ in top), "code 非 6 位字符串"
        # 生产 targets 必须落在 top2k 内（S 前缀/权限过滤只会剔除，不会引入新 code）
        top_codes = {c for c, _ in top}
        for tgt in plan.get("targets", []):
            assert tgt["code"] in top_codes, \
                f"target {tgt['code']} 不在 top2k——分数快照与计划不一致"

    def test_production_channel_used(self):
        """验证 unseal_registry 里有 production_planfill 条目且 status=open。
        这是主仓环境的事实（out/ 不进版本库），只在主仓执行；主仓里文件缺失照样失败。"""
        import json
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from _checkout import NOT_MAIN_REASON, is_main_checkout
        if not is_main_checkout():
            pytest.skip(NOT_MAIN_REASON)
        with open(
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "out", "research", "unseal_registry.json"), encoding="utf-8") as _fh:
            reg = json.load(_fh)
        from vinf.research.protocol import normalize_registry
        reg = normalize_registry(reg)                 # 本机文件可以是顶层列表（与守卫同一读法）
        prod = [e for e in reg["entries"]
                if e.get("study") == "production_planfill"
                and e.get("status") == "open"]
        assert len(prod) >= 1, "没有 open 状态的 production_planfill 条目"
        assert "vinf.bt.planfill" in prod[0].get("allowed_modules", []), \
            "production 条目未允许 vinf.bt.planfill 模块"
