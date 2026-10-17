# -*- coding: utf-8 -*-
"""REVIEW_093 三.1/三.3/三.4 测试。

- 三.1：执行层标志关闭时 fill 只写 _dryrun——正式账本**一个字节都不变**；
       镜像幂等；标志打开时才写正式账本。
- 三.3：邮件计划段只认期望决策日（晚报=今天/早报=上一交易日），
       旧计划不冒充新计划。
- 三.4：fill_pm 待执行层上线前只写 ALERTS，不发 user_action 邮件。
"""
import json
import os
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.ops import jobs as J
from vinf.bt import planfill as PF
import vinf.ops.notify as N

# C0：本模块写死读 D:/stockdb/tushare_relay.db 的路径一律走合成临时库（tests/fake_relay.py）
pytestmark = pytest.mark.usefixtures("fake_relay")

PLAN_TS = "2026-10-09T21:45:00+08:00"   # 满足 R5：< 执行日 20261012 09:15
DECISION, EXEC_DATE = "20261009", "20261012"


def _count_lines(path):
    """逐行计数（与 sum(1 for _ in open(path)) 同口径，但会关闭文件）。"""
    with open(path) as f:
        return sum(1 for _ in f)


def _make_plan_entry(root, acc="main_300k", date=DECISION, now=None):
    """在 root/acc 建一条合法计划（手工构造与 append_plan 等价的行）。"""
    from vinf.bt.frozen import FrozenLedger
    lg = FrozenLedger(acc, root=root, board_permission="main")
    return lg.append_plan(date, ["600000", "600001", "600002"],
                          metadata={"K": 10, "candidates": []}, now=now)


def _auction_csv(tmp, codes):
    p = tmp / "auction"
    p.mkdir(exist_ok=True)
    f = p / f"auction_full_{J.now_cn().strftime('%Y%m%d')}_0926.csv"
    lines = ["code,name,prev_close,auction_px,auction_vol,suspended,at_limit_up,"
             "at_limit_down,limit_up"]
    for c in codes:
        lines.append(f"{c},x,10.0,10.1,1000,0,0,0,11.0")
    f.write_text("\n".join(lines), encoding="utf-8")
    return str(f)


@pytest.fixture
def routed(monkeypatch, tmp_path):
    """隔离：真实账本根 / dryrun 根 / 竞价目录 / 日历 / 发信 / 门禁等待。"""
    real = str(tmp_path / "accounts")
    dry = str(tmp_path / "_dryrun")
    monkeypatch.setattr(PF, "LEDGER_DIR", real)
    monkeypatch.setattr(PF, "DRYRUN_LEDGER_DIR", dry)
    monkeypatch.setattr(J, "AUCTION_FULL_DIR", str(tmp_path / "auction"))
    monkeypatch.setattr(J, "_prev_trade_date", lambda d: DECISION)
    monkeypatch.setattr(J, "_AUCTION_GATE_WAIT_S", 0)
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    alerts = []
    monkeypatch.setattr(N, "send_alert",
                        lambda subj, body, level="一般", dedup_key=None,
                        sender=None: alerts.append((subj, sender)))
    return types.SimpleNamespace(real=real, dry=dry, alerts=alerts,
                                 tmp=tmp_path)


class TestDryrunRouting:
    def test_flag_off_real_ledger_untouched_bytewise(self, routed, tmp_path,
                                                     monkeypatch):
        """三.1 核心：EXECUTION_LAYER_READY=False（等价测试通过前的历史
        语义）→ 正式账本字节不变，成交写 _dryrun。
        2026-10-11 起生产标志已置 True（等价测试通过），本测试显式压回
        False 验证 dryrun 路由本身仍然正确。"""
        monkeypatch.setattr(PF, "EXECUTION_LAYER_READY", False)
        # C0：计划生成时刻固定为 PLAN_TS——原先取真实时钟，2026-10-12 09:15
        # 以后运行会被 R5（计划须早于成交日 09:15）拒绝
        _make_plan_entry(routed.real, now=datetime.fromisoformat(PLAN_TS))
        real_plans = os.path.join(routed.real, "main_300k", "plans.jsonl")
        with open(real_plans, "rb") as _fh:
            before = _fh.read()
        assert not os.path.isfile(os.path.join(routed.real, "main_300k", "fills.jsonl"))
        csv = _auction_csv(tmp_path, ["600000", "600001", "600002"])

        out = J.job_fill_am({})
        assert out["steps"][0]["ok"] is True
        assert out["metrics"]["ledger"] == routed.dry
        # 正式账本：plans 字节不变、fills 仍然不存在
        assert Path(real_plans).read_bytes() == before
        assert not os.path.isfile(os.path.join(routed.real, "main_300k", "fills.jsonl"))
        # dryrun：计划已镜像（1 行）+ fills 已写（1 行），链完整
        dry_acc = os.path.join(routed.dry, "main_300k")
        assert _count_lines(os.path.join(dry_acc, "plans.jsonl")) == 1
        with open(os.path.join(dry_acc, "fills.jsonl")) as _fh:
            fills = [json.loads(ln) for ln in _fh]
        assert len(fills) == 1 and fills[0]["date"] == EXEC_DATE
        from vinf.bt.frozen import FrozenLedger
        lg = FrozenLedger("main_300k", root=routed.dry)
        assert lg.verify_chain("plans")[0] and lg.verify_chain("fills")[0]

    def test_mirror_idempotent(self, routed):
        """镜像幂等：第二次 fill 不重复复制计划行。"""
        _make_plan_entry(routed.real)
        dry_acc = os.path.join(routed.dry, "main_300k")
        PF._mirror_plan_to_dryrun("main_300k", DECISION,
                                  routed.real, routed.dry)
        PF._mirror_plan_to_dryrun("main_300k", DECISION,
                                  routed.real, routed.dry)
        with open(os.path.join(dry_acc, "plans.jsonl")) as _fh:
            n = sum(1 for _ in _fh)
        assert n == 1

    def test_flag_on_writes_real_ledger(self, routed, tmp_path, monkeypatch):
        """三.1 对照 + REVIEW_092 §2.2：标志打开（等价测试通过后）→ 走生产
        执行层（execute_day_for_account，双账户）。"""
        monkeypatch.setattr(PF, "EXECUTION_LAYER_READY", True)
        _make_plan_entry(routed.real)
        _make_plan_entry(routed.real, acc="main_500k")
        csv = _auction_csv(tmp_path, ["600000", "600001", "600002"])
        calls = []
        rec = {"date": EXEC_DATE, "nav": 1.0, "cash": 300000.0,
               "positions": [], "rebalance": True, "trades": []}

        def fake_exec(acc, cap, decision_date, exec_date, quotes, **kw):
            calls.append((acc, cap, decision_date, exec_date))
            return rec, "hash123"

        monkeypatch.setattr(PF, "execute_day_for_account", fake_exec)
        out = J.job_fill_am({})
        assert out["steps"][0]["ok"] is True
        assert out["metrics"]["n_accounts_ok"] == 2
        assert [(c[0], c[1]) for c in calls] == \
            [("main_300k", 300_000), ("main_500k", 500_000)]
        assert calls[0][2] == DECISION                 # 决策日

    def test_chain_divergence_rejected(self, routed):
        """镜像保护：dryrun 链尾与正式计划 prev 不一致时拒绝复制。
        （字节级镜像天然保持两链同步——先在 dryrun 单独写一条正式账本
        没有的计划，制造真实分叉。）"""
        _make_plan_entry(routed.real)                    # 正式: 20261009 prev=genesis
        _make_plan_entry(routed.dry, date="20261008")    # dryrun: 先有一条别的
        with pytest.raises(ValueError, match="不同步"):
            PF._mirror_plan_to_dryrun("main_300k", DECISION,
                                      routed.real, routed.dry)

    def test_same_day_different_hash_rejected(self, routed):
        """REVIEW_094 一.2：dryrun 已有同一天但 hash 不同的计划（如 C3 计时
        写入的 ts 不同版本）→ 报错，绝不静默返回。"""
        _make_plan_entry(routed.real)                 # 正式 20261009（ts=此刻）
        _make_plan_entry(routed.dry)                  # dryrun 同日计划，但 ts 不同
        with pytest.raises(ValueError, match="污染"):
            PF._mirror_plan_to_dryrun("main_300k", DECISION,
                                      routed.real, routed.dry)

    def test_two_consecutive_days_mirror_both_chains_valid(self, routed):
        """REVIEW_094 一.3：连续两天镜像 → 两天计划都在 dryrun，
        且两本账本 plans 链都 verify_chain 通过（字节一致）。"""
        from vinf.bt.frozen import FrozenLedger
        _make_plan_entry(routed.real, date="20261009")
        PF._mirror_plan_to_dryrun("main_300k", "20261009", routed.real, routed.dry)
        _make_plan_entry(routed.real, date="20261012")   # 次日（周一）计划
        PF._mirror_plan_to_dryrun("main_300k", "20261012", routed.real, routed.dry)
        dry = FrozenLedger("main_300k", root=routed.dry)
        real = FrozenLedger("main_300k", root=routed.real)
        assert dry.verify_chain("plans") == (True, 0)
        assert real.verify_chain("plans") == (True, 0)
        assert dry.get_plan("20261009")["hash"] == real.get_plan("20261009")["hash"]
        assert dry.get_plan("20261012")["hash"] == real.get_plan("20261012")["hash"]


class TestPlanDateMatching:
    def _write_ledger(self, root, date):
        from vinf.bt.frozen import FrozenLedger
        os.makedirs(root, exist_ok=True)
        lg = FrozenLedger("main_300k", root=root)
        lg.append_plan(date, ["600000"], metadata={"K": 10})

    def test_stale_plan_not_reported(self, monkeypatch, tmp_path):
        """三.3：账本最新决策日 20261009，期望 20261011 → 写"未生成"行。"""
        root = str(tmp_path / "acc")
        self._write_ledger(root, "20261009")
        monkeypatch.setattr(N, "ACCOUNTS_DIR", root)
        lines = N._plan_summary_lines("下一交易日计划", expect_date="20261011")
        assert any("未生成" in ln and "20261009" in ln for ln in lines)

    def test_matching_plan_reported(self, monkeypatch, tmp_path):
        root = str(tmp_path / "acc")
        self._write_ledger(root, "20261011")
        monkeypatch.setattr(N, "ACCOUNTS_DIR", root)
        lines = N._plan_summary_lines("下一交易日计划", expect_date="20261011")
        assert any("决策 20261011" in ln for ln in lines)
        assert not any("未生成" in ln for ln in lines)


class TestFillPmNoEmail:
    def test_fill_pm_alerts_only_no_user_action(self, routed, monkeypatch):
        """三.4：标志关闭（执行层前）→ 只写 ALERTS（sender=None）。"""
        monkeypatch.setattr(PF, "EXECUTION_LAYER_READY", False)
        out = J.job_fill_pm({})
        assert out["steps"][0]["ok"] is False
        assert routed.alerts and all(s is None for _, s in routed.alerts)

    def test_fill_pm_executor_marks_both_accounts(self, routed, monkeypatch):
        """标志打开时：收盘记账走执行层 nav_only 双账户。
        需把'今天'设为 daily 已有的交易日（REVIEW_095 二的可用性门）。
        显式设 flag=True（REVIEW_097 后 flag 已改回 False）。"""
        from datetime import datetime, timedelta, timezone
        TZ = timezone(timedelta(hours=8))
        monkeypatch.setattr(PF, "EXECUTION_LAYER_READY", True)
        monkeypatch.setattr(J, "now_cn",
                            lambda: datetime(2026, 10, 9, 16, 55, tzinfo=TZ))
        calls = []
        rec = {"date": "20261009", "nav": 1.0, "cash": 300000.0,
               "positions": [], "rebalance": False, "trades": []}
        monkeypatch.setattr(PF, "execute_day_for_account",
                            lambda acc, cap, **kw:
                            (calls.append((acc, cap, kw.get("nav_only"))),
                             (rec, None))[1])
        out = J.job_fill_pm({})
        assert out["steps"][0]["ok"] is True
        assert [(c[0], c[1], c[2]) for c in calls] == \
            [("main_300k", 300_000, True), ("main_500k", 500_000, True)]
