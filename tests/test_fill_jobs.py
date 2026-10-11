# -*- coding: utf-8 -*-
"""REVIEW_092 §2.1–2.3 P0 修复测试：fill_am 路径/决策日/成功条件。

对应三个 P0：
- 2.1  CSV 路径含 0x07 控制字符 + 文件名写死 _0926 → 改为 AUCTION_FULL_DIR
       下当日最新 auction_full_{today}_*.csv；
- 2.2  fill 把执行日当决策日 → 改为 trade_cal 上一交易日；
- 2.3  失败被当成功（元组恒真）→ 成功条件改为"确实产出"。
"""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.ops import jobs as J

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


@pytest.fixture
def mocks(monkeypatch, tmp_path):
    """隔离：竞价目录、日历、发信、门禁等待、账本根（REVIEW_093 三.1
    起 job_fill_am 会走 _dryrun 镜像——不隔离会写真实 accounts 目录）。"""
    auc = tmp_path / "auction"
    auc.mkdir()
    monkeypatch.setattr(J, "AUCTION_FULL_DIR", str(auc))
    monkeypatch.setattr(J, "_prev_trade_date", lambda d: "20261009")
    monkeypatch.setattr(J, "_AUCTION_GATE_WAIT_S", 0)
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    from vinf.bt import planfill as PF
    monkeypatch.setattr(PF, "LEDGER_DIR", str(tmp_path / "accounts"))
    monkeypatch.setattr(PF, "DRYRUN_LEDGER_DIR", str(tmp_path / "_dryrun"))
    monkeypatch.setattr(PF, "_mirror_plan_to_dryrun",
                        lambda acc, d, *a, **k: {"date": d})
    # REVIEW_095 二：job_plan 开头会做收盘记账——测试里 mock 掉执行入口
    monkeypatch.setattr(PF, "execute_day_for_account",
                        lambda acc, cap, **kw: ({"skipped": True}, None))
    alerts = []

    import vinf.ops.notify as N
    monkeypatch.setattr(N, "send_alert",
                        lambda job, msg, sender="alert": alerts.append((job, sender)))
    return types.SimpleNamespace(auc=auc, alerts=alerts)


def _mock_fill(monkeypatch, ret, calls):
    import vinf.bt.planfill as P
    monkeypatch.setattr(P, "fill_from_auction",
                        lambda acc, d, csv, *a, **kw:
                        (calls.append((acc, d, csv)), ret)[1])


def _mock_plan(monkeypatch, ret, calls):
    import vinf.bt.planfill as P
    monkeypatch.setattr(P, "plan_next_day",
                        lambda *a, **kw: (calls.append((a, kw)), ret)[1])


class TestFillAm:
    def test_picks_latest_csv_and_prev_trade_date(self, mocks, monkeypatch):
        """2.1+2.2：取当日最新 {HHMM}.csv；决策日=上一交易日（不是今天）。
        （dryrun fill 路由：执行层标志显式压回 False——生产已置 True）"""
        from vinf.bt import planfill as PF0
        monkeypatch.setattr(PF0, "EXECUTION_LAYER_READY", False)
        today = J.now_cn().strftime("%Y%m%d")
        (mocks.auc / f"auction_full_{today}_0925.csv").write_text("code\n")
        (mocks.auc / f"auction_full_{today}_0927.csv").write_text("code\n")
        (mocks.auc / f"auction_full_{today}_recheck.json").write_text("{}")
        calls = []
        _mock_fill(monkeypatch,
                   ([{"code": "600000", "action": "BUY"}],
                    {"n_bought": 1, "n_target": 10}), calls)
        out = J.job_fill_am({})
        assert out["steps"][0]["ok"] is True
        assert out["steps"][0]["decision_date"] == "20261009"
        assert out["steps"][0]["csv"].endswith(f"auction_full_{today}_0927.csv")
        assert calls[0][1] == "20261009"          # 决策日，不是执行日
        assert out["metrics"]["ledger"].endswith("_dryrun")  # REVIEW_093 三.1

    def test_no_csv_alerts_user_action(self, mocks):
        """2.1：竞价门禁超时 → step False + user_action 发信（不假成功）。"""
        out = J.job_fill_am({})
        assert out["steps"][0]["ok"] is False
        assert out["metrics"]["gate"] == "auction_data_not_ready"
        assert any(s == "user_action" for _, s in mocks.alerts)

    def test_no_plan_is_failure_not_success(self, mocks, monkeypatch):
        """2.3（fallback 路径，标志压回 False）：fill_from_auction 返回
        (None, error) → 失败 + 发信。标志打开时同一场景由执行层抛错覆盖。"""
        from vinf.bt import planfill as PF0
        monkeypatch.setattr(PF0, "EXECUTION_LAYER_READY", False)
        today = J.now_cn().strftime("%Y%m%d")
        (mocks.auc / f"auction_full_{today}_0926.csv").write_text("code\n")
        _mock_fill(monkeypatch, (None, {"error": "no_plan"}), [])
        out = J.job_fill_am({})
        st = {x["name"]: x for x in out["steps"]}
        assert st["fill"]["ok"] is False
        assert any(j == "fill_am" for j, _ in mocks.alerts)

    def test_trade_cal_unavailable_fails(self, mocks, monkeypatch):
        """2.2：日历不可用 → 失败 + 发信，不静默。"""
        monkeypatch.setattr(J, "_prev_trade_date", lambda d: None)
        out = J.job_fill_am({})
        assert out["steps"][0]["ok"] is False
        assert out["metrics"]["error"] == "no_trade_cal"


class TestPlanSuccessCondition:
    def test_none_plan_is_failure(self, mocks, monkeypatch):
        _mock_plan(monkeypatch, (None, object()), [])
        out = J.job_plan({})
        st = {x["name"]: x for x in out["steps"]}
        assert st["plan"]["ok"] is False
        assert out["metrics"]["n_targets"] == 0
        assert any(s == "user_action" for _, s in mocks.alerts)

    def test_fewer_than_k_targets_is_failure(self, mocks, monkeypatch):
        """2.3：目标数 < K（10）也算失败（决策日不在网格/因子仓为空）。"""
        plan = {"targets": [{"code": f"60000{i}"} for i in range(5)]}
        _mock_plan(monkeypatch, (plan, object()), [])
        out = J.job_plan({})
        st = {x["name"]: x for x in out["steps"]}
        assert st["plan"]["ok"] is False
        assert out["metrics"]["n_targets"] == 5

    def test_enough_targets_passes(self, mocks, monkeypatch):
        plan = {"decision_date": "20261009",
                "targets": [{"code": f"60000{i}"} for i in range(19)]}
        _mock_plan(monkeypatch, (plan, object()), [])
        out = J.job_plan({})
        st = {x["name"]: x for x in out["steps"]}
        assert st["plan"]["ok"] is True
        assert not mocks.alerts

    def test_exception_alerts(self, mocks, monkeypatch):
        import vinf.bt.planfill as P
        def boom(*a, **kw):
            raise RuntimeError("load_base failed")
        monkeypatch.setattr(P, "plan_next_day", boom)
        out = J.job_plan({})
        assert out["steps"][0]["ok"] is False
        assert any("plan" == j for j, _ in mocks.alerts)


class TestFillPm:
    def test_honest_pending_not_fake_success(self, mocks, monkeypatch):
        """2.5 前置（标志关闭时）：收盘记账未上线 → 如实 False；REVIEW_093
        三.4：只写 ALERTS（sender=None），不发 user_action 邮件。"""
        from vinf.bt import planfill as PF0
        monkeypatch.setattr(PF0, "EXECUTION_LAYER_READY", False)
        out = J.job_fill_pm({})
        assert out["steps"][0]["ok"] is False
        assert out["steps"][0]["note"] == "close_marking_pending_execution_layer"
        assert mocks.alerts and all(s in (None, "alert") for _, s in mocks.alerts)


class TestPrevTradeDate:
    def test_real_calendar(self):
        """真实 trade_cal（只读）：周六→周五；周一→上周五。"""
        db = r"D:/stockdb/tushare_relay.db"
        if not os.path.isfile(db):
            pytest.skip("relay DB 不在本机")
        assert J._prev_trade_date("20261010") == "20261009"   # 周六→周五
        assert J._prev_trade_date("20261012") == "20261009"   # 周一→周五
