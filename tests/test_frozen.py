# -*- coding: utf-8 -*-
"""冻结账本测试（R5 哈希链 + 时间校验 + 板块权限）。"""
import json
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.bt.frozen import FrozenLedger

# C0：本模块写死读 D:/stockdb/tushare_relay.db 的路径一律走合成临时库（tests/fake_relay.py）
pytestmark = pytest.mark.usefixtures("fake_relay")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("VINF_LEDGER_ROOT", str(tmp_path / "frozen"))
    return FrozenLedger("test_acc")


@pytest.fixture
def fixed_now():
    """注入固定时钟（2026-01-09 09:27:00 +08:00 = 成交时刻）。"""
    from vinf.timeutil import now_cn
    tz = now_cn().tzinfo
    return datetime(2026, 1, 9, 9, 27, 0, tzinfo=tz)


class TestPlanChain:
    def test_append_plan(self, ledger):
        h = ledger.append_plan("20260108", ["600001"], {})
        assert len(h) >= 8
        ok, brk = ledger.verify_chain("plans")
        assert ok and brk == 0

    def test_chain_integrity(self, ledger):
        h1 = ledger.append_plan("20260108", ["600001"], {})
        h2 = ledger.append_plan("20260109", ["600002"], {})
        ok, brk = ledger.verify_chain("plans")
        assert ok and brk == 0
        assert h1 != h2

    def test_duplicate_plan_rejected(self, ledger):
        ledger.append_plan("20260108", ["600001"], {})
        with pytest.raises(ValueError, match="已存在"):
            ledger.append_plan("20260108", ["600002"], {})


class TestTamper:
    def test_tamper_detection(self, ledger):
        ledger.append_plan("20260108", ["600001"], {})
        ledger.append_plan("20260109", ["600002"], {})
        path = ledger.plan_file
        with open(path, encoding="utf-8") as _fh:
            lines = _fh.readlines()
        entry = json.loads(lines[0])
        entry["targets"] = ["HACKED"]
        lines[0] = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(path, "w", encoding="utf-8") as _fh:
            _fh.writelines(lines)
        ok, brk = ledger.verify_chain("plans")
        assert not ok and brk == 1


class TestFill:
    def test_fill_ledger(self, ledger, fixed_now):
        """计划 T 日 → 成交 T+1 日（正常流程）。"""
        ledger.append_plan("20260108", ["600001"], {})
        ledger.append_fill("20260109",
                           [{"code": "600001", "kind": "buy", "shares": 1000}],
                           nav=298500.0,
                           positions=[{"code": "600001", "shares": 1000}],
                           now=fixed_now)
        ok, _ = ledger.verify_chain("fills")
        assert ok

    def test_plan_hash_validation(self, ledger, fixed_now, monkeypatch):
        """R5：正确哈希（T 日计划 + T+1 成交）通过；错误哈希拒绝。"""
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        plan_time = datetime(2026, 1, 8, 21, 35, 0, tzinfo=tz)
        monkeypatch.setattr("vinf.bt.frozen.now_cn", lambda: plan_time)
        h = ledger.append_plan("20260108", ["600001"], {})
        ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=fixed_now)
        with pytest.raises(ValueError, match="不存在"):
            ledger.append_fill("20260109", [], 300000, [], plan_hash="bad",
                               now=fixed_now)


class TestR5Timestamp:
    """REVIEW_083 二：R5 时间校验（截止按成交日 date 算 + 前一交易日 + 解析失败拒绝）。"""

    def _mk_plan(self, ledger, monkeypatch, plan_date, plan_time):
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        monkeypatch.setattr("vinf.bt.frozen.now_cn", lambda: plan_time)
        return ledger.append_plan(plan_date, ["600001"], {})

    def test_friday_fill_thursday_plan_passes(self, ledger, monkeypatch):
        """周五 09:27 成交 + 周四 21:35 的计划 → 通过。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260108",
                          datetime(2026, 1, 8, 21, 35, tzinfo=tz))
        fill_now = datetime(2026, 1, 9, 9, 27, tzinfo=tz)
        ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=fill_now)

    def test_monday_fill_friday_plan_passes(self, ledger, monkeypatch):
        """周一成交 + 周五 21:35 的计划（隔周末）→ 通过。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260109",
                          datetime(2026, 1, 9, 21, 35, tzinfo=tz))
        fill_now = datetime(2026, 1, 12, 9, 27, tzinfo=tz)   # 周一
        ledger.append_fill("20260112", [], 300000, [], plan_hash=h, now=fill_now)

    def test_stale_plan_rejected(self, ledger, monkeypatch):
        """周五成交 + 周三的计划 → 拒绝（必须是前一交易日=周四）。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260107",
                          datetime(2026, 1, 7, 21, 35, tzinfo=tz))
        fill_now = datetime(2026, 1, 9, 9, 27, tzinfo=tz)    # 周五
        with pytest.raises(ValueError, match="前一交易日"):
            ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=fill_now)

    def test_future_plan_rejected(self, ledger, monkeypatch):
        """未来日期的计划 → 拒绝。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260112",
                          datetime(2026, 1, 12, 21, 35, tzinfo=tz))
        fill_now = datetime(2026, 1, 9, 9, 27, tzinfo=tz)    # 周五
        with pytest.raises(ValueError, match="前一交易日"):
            ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=fill_now)

    def test_missing_ts_rejected(self, ledger, monkeypatch, tmp_path):
        """ts 缺失 → 拒绝。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260108",
                          datetime(2026, 1, 8, 21, 35, tzinfo=tz))
        # 篡改 plan 去掉 ts
        with open(ledger.plan_file, encoding="utf-8") as _fh:
            lines = _fh.readlines()
        entry = json.loads(lines[0])
        del entry["ts"]
        lines[0] = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(ledger.plan_file, "w", encoding="utf-8") as _fh:
            _fh.writelines(lines)
        fill_now = datetime(2026, 1, 9, 9, 27, tzinfo=tz)
        with pytest.raises(ValueError, match="无时间戳"):
            ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=fill_now)

    def test_replay_mode_cutoff_by_date(self, ledger, monkeypatch):
        """回放模式：now 不在成交日 → 截止仍按 date 算。"""
        from datetime import datetime
        from vinf.timeutil import now_cn
        tz = now_cn().tzinfo
        h = self._mk_plan(ledger, monkeypatch, "20260108",
                          datetime(2026, 1, 8, 21, 35, tzinfo=tz))
        # now 在 2026-10-09（远晚于成交日 20260109），但 cutoff 按 20260109 算
        replay_now = datetime(2026, 10, 9, 15, 0, tzinfo=tz)
        ledger.append_fill("20260109", [], 300000, [], plan_hash=h, now=replay_now)


class TestPermission:
    def test_board_permission_filter(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VINF_LEDGER_ROOT", str(tmp_path / "frozen"))
        led = FrozenLedger("main_30w", board_permission={"main"})
        targets = ["600001", "300002", "688003"]
        boards = ["main", "chinext", "star"]
        filtered, flags = led.filter_targets_by_permission(targets, boards)
        assert filtered == ["600001"]
        assert flags == ["tradable", "observation_only", "observation_only"]

    def test_separate_accounts(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VINF_LEDGER_ROOT", str(tmp_path / "frozen"))
        l1 = FrozenLedger("main_30w")
        l2 = FrozenLedger("main_50w")
        l1.append_plan("20260108", ["A"], {})
        l2.append_plan("20260108", ["B"], {})
        assert os.path.isfile(os.path.join(str(tmp_path / "frozen"), "main_30w", "plans.jsonl"))
        assert os.path.isfile(os.path.join(str(tmp_path / "frozen"), "main_50w", "plans.jsonl"))
