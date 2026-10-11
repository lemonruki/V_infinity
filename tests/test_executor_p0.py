# -*- coding: utf-8 -*-
"""REVIEW_095 一/二/三 测试。

- 一（P0-1）：上午 09:27 的真实形态 = daily 里**没有**执行日行。网格只载到
  决策日 + 竞价补一行，结果必须与"网格含执行日行（真实开盘价、非一字板）"
  的参考情形完全一致；且两账户都能写入成交。
- 二（P0-2）：fill_pm 在 daily 无当日数据时只 ALERTS 顺延；job_plan 开头
  先做双账户收盘记账；同一天幂等（不重复记/不重复执行）。
- 三（P1）：换仓相位按 trade_cal 从起始决策日数，网格窗口不含起始日时
  节奏不变。
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.bt import planfill as PF
from vinf.bt.engine2 import Engine2, ExecConfig
from vinf.bt.executor import ProductionExecutor
from vinf.bt.frozen import FrozenLedger
from vinf.ops import jobs as J

TZ = timezone(timedelta(hours=8))
CAP, K, H = 300_000, 3, 10

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def _real_open_days(n, end="20240331"):
    """从 relay trade_cal 取 end 往前 n 个真实开市日（升序）。"""
    import sqlite3
    if not os.path.isfile(r"D:/stockdb/tushare_relay.db"):
        pytest.skip("relay DB 不在本机")
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    rows = [r[0] for r in con.execute(
        "SELECT cal_date FROM trade_cal WHERE CAST(is_open AS INTEGER)=1 "
        "AND cal_date<=? ORDER BY cal_date DESC LIMIT ?", (end, n))]
    con.close()
    return sorted(rows)


def _synth_base(days, N=6):
    """真实日期 + 构造 OHLC（温和上行、全可交易、无一字板）。"""
    T = len(days)
    codes = np.array(["600001", "600002", "000003", "600004", "600005", "600006"])
    raw_open = np.array([[10.0 * (1 + 0.001 * t)] * N for t in range(T)])
    raw_close = raw_open * 1.001
    return dict(dates=list(days), T=T, N=N, codes=codes,
                raw_open=raw_open, raw_close=raw_close,
                amount=np.full((T, N), 1e9), total_mv=np.full((T, N), 5e10),
                traded=np.ones((T, N), bool), delist=np.zeros((T, N), bool),
                one_word_up=np.zeros((T, N), bool),
                one_word_dn=np.zeros((T, N), bool),
                st_kind=np.zeros((T, N), np.uint8),
                dividends=[], board=np.array([2] * N))


def _quotes_from(base, t):
    return {str(c): {"px": float(base["raw_open"][t, j]),
                     "suspended": not bool(base["traded"][t, j]),
                     "at_limit_up": bool(base["one_word_up"][t, j]),
                     "at_limit_down": bool(base["one_word_dn"][t, j])}
            for j, c in enumerate(base["codes"])}


class TestP01ExecDayNotInGrid:
    def test_no_daily_row_equals_with_row_reference(self, tmp_path):
        """无执行日日线（竞价补行）≡ 有执行日日线且非一字板（参考）。"""
        days = _real_open_days(25)
        dec_t = 20                      # 决策日下标（含执行日的完整网格里）
        dec, ex = days[dec_t], days[dec_t + 1]

        # 参考：网格含执行日（真实开盘价、非一字板），直接 Engine2.fill_day
        ref_base = _synth_base(days[:dec_t + 2])
        ref = Engine2(ref_base, ExecConfig(capital=CAP))
        scores = {str(c): 3.0 - i for i, c in enumerate(ref_base["codes"])}
        targets = [ref.plan_day(_mx(ref_base, dec_t), dec_t, K=K, pool="main")]
        tg_j = [j for j in targets[0]]
        ref.fill_day(tg_j, dec_t, K=K)

        # 生产：网格只到决策日 + 竞价补行（executor + planfill 入口）
        led = FrozenLedger("p0acc", root=str(tmp_path))
        prod_base = _synth_base(days[:dec_t + 1])     # 不含执行日
        ph = led.append_plan(dec, [str(c) for c in prod_base["codes"][:K]],
                             metadata={"K": K}, now=datetime(2024, 3, 1, 21, 45, tzinfo=TZ))
        ex_obj = ProductionExecutor(prod_base, ExecConfig(capital=CAP), led,
                                    K=K, H=H, inception_date=dec)
        t_ex = ex_obj.append_execution_day(ex, _quotes_from(ref_base, dec_t + 1))
        rec = ex_obj.day(t_ex, plan_codes=[str(c) for c in prod_base["codes"][:K]],
                         close_px_available=False)
        ex_obj.write_day(rec, plan_hash=ph,
                         now=datetime(2024, 3, 4, 9, 27, tzinfo=TZ))

        assert rec["rebalance"] is True and rec["nav_pending"] is True
        assert len(rec["positions"]) == len(ref.positions)
        got = sorted((str(prod_base["codes"][p["j"]]), p["shares"]) for p in ex_obj.eng.positions)
        want = sorted((str(ref_base["codes"][p["j"]]), p["shares"]) for p in ref.positions)
        assert got == want                       # 股数逐只一致
        assert ex_obj.eng.cash == ref.cash       # 现金一致
        assert [t["shares"] for t in rec["trades"]] == \
            [tr["shares"] for tr in ref.trades]  # 成交股数一致

    def test_execute_day_for_account_via_entry(self, tmp_path):
        """planfill 入口：base 注入'到决策日'的网格 + 竞价 quotes → 写入成交
        且与参考一致；两账户（300k/500k）都写入。"""
        days = _real_open_days(25)
        dec_t = 20
        dec, ex = days[dec_t], days[dec_t + 1]
        full = _synth_base(days[:dec_t + 2])
        ref = Engine2(full, ExecConfig(capital=CAP))
        ref.fill_day([j for j in ref.plan_day(_mx(full, dec_t), dec_t, K=K,
                                              pool="main")], dec_t, K=K)
        want_shares = sorted((str(full["codes"][p["j"]]), p["shares"])
                             for p in ref.positions)
        quotes = _quotes_from(full, dec_t + 1)

        got_shares = {}
        for acc, cap in (("main_300k", 300_000), ("main_500k", 500_000)):
            led = FrozenLedger(acc, root=str(tmp_path))
            led.append_plan(dec, [str(c) for c in full["codes"][:K]],
                            metadata={"K": K},
                            now=datetime(2024, 3, 1, 21, 45, tzinfo=TZ))
            base = _synth_base(days[:dec_t + 1])     # 不含执行日
            rec, ph = PF.execute_day_for_account(
                acc, cap, decision_date=dec, exec_date=ex, quotes=quotes,
                base=base, ledger_root=str(tmp_path), K=K, H=H,
                now=datetime(2024, 3, 4, 9, 27, tzinfo=TZ))
            assert rec and rec["positions"] and rec["rebalance"] is True
            got_shares[acc] = sorted((p["code"], p["shares"])
                                     for p in rec["positions"])
            with open(led.fill_file, encoding="utf-8") as _fh:
                fills = [json.loads(ln) for ln in _fh]
            assert len(fills) == 1 and fills[0]["date"] == ex
        assert got_shares["main_300k"] == want_shares

    def test_idempotent_second_call_skipped(self, tmp_path):
        """同一天已写完结行 → 第二次执行返回 skipped，账本不再追加。"""
        days = _real_open_days(25)
        dec_t, dec, ex = 20, days[20], days[21]
        full = _synth_base(days[:22])
        quotes = _quotes_from(full, 21)
        led = FrozenLedger("main_300k", root=str(tmp_path))
        led.append_plan(dec, [str(c) for c in full["codes"][:K]], metadata={"K": K},
                        now=datetime(2024, 3, 1, 21, 45, tzinfo=TZ))
        kw = dict(decision_date=dec, exec_date=ex, quotes=quotes,
                  ledger_root=str(tmp_path), K=K, H=H,
                  now=datetime(2024, 3, 4, 9, 27, tzinfo=TZ))
        rec1, _ = PF.execute_day_for_account("main_300k", CAP,
                                             base=_synth_base(days[:21]), **kw)
        with open(led.fill_file, encoding="utf-8") as _fh:
            n_lines = sum(1 for _ in _fh)
        rec2, _ = PF.execute_day_for_account("main_300k", CAP,
                                             base=_synth_base(days[:21]), **kw)
        with open(led.fill_file, encoding="utf-8") as _fh:
            n_lines2 = sum(1 for _ in _fh)
        assert rec2.get("skipped") is True and n_lines2 == n_lines


def _mx(base, t):
    """给 plan_day 用的一行分数矩阵。"""
    sc = np.full((t + 1, base["N"]), np.nan)
    sc[t] = [3.0 - i for i in range(base["N"])]
    return sc


@pytest.fixture
def alerts(monkeypatch):
    """隔离发信与日历；默认今天=周日 20261011（daily 无当日 → defer 形态）。
    fill_pm 执行层测试需 flag=True——显式设（REVIEW_097 后 flag 已改回 False）。"""
    import vinf.ops.notify as N
    from vinf.bt import planfill as _PF
    sent = []
    monkeypatch.setattr(N, "send_alert",
                        lambda subj, body, level="一般", dedup_key=None,
                        sender=None: sent.append((subj, sender)))
    monkeypatch.setattr(J, "_prev_trade_date", lambda d: "20261009")
    monkeypatch.setattr(_PF, "EXECUTION_LAYER_READY", True)
    return sent


class TestP02FillPmAndPlanPreMark:
    def test_fill_pm_defers_when_daily_lacks_today(self, alerts):
        """daily 无今天（周日真实形态：MAX=20261009≠20261011）→ 只 ALERTS
        + deferred，不调执行层。"""
        from vinf.bt import planfill as PFM
        calls = []
        orig = PFM.execute_day_for_account
        PFM.execute_day_for_account = \
            lambda *a, **kw: (calls.append(1), (None, None))[1]
        try:
            out = J.job_fill_pm({})
        finally:
            PFM.execute_day_for_account = orig
        assert out["steps"][0]["ok"] is True
        assert out["steps"][0]["note"] == "deferred_to_2135"
        assert calls == [] and out["metrics"]["deferred"] is True
        assert alerts  # 写了 ALERTS

    def test_fill_pm_marks_when_daily_has_today(self, alerts, monkeypatch):
        """daily 有今天（模拟 20261009 周五 16:55）→ nav_only 双账户。"""
        import vinf.bt.planfill as PFM
        monkeypatch.setattr(J, "now_cn",
                            lambda: datetime(2026, 10, 9, 16, 55, tzinfo=TZ))
        calls = []
        rec = {"date": "20261009", "nav": 1.0, "cash": 1.0,
               "positions": [], "rebalance": False, "trades": []}
        monkeypatch.setattr(PFM, "execute_day_for_account",
                            lambda acc, cap, **kw:
                            (calls.append((acc, kw.get("nav_only"))), (rec, None))[1])
        out = J.job_fill_pm({})
        assert out["steps"][0]["ok"] is True
        assert [(c[0], c[1]) for c in calls] == \
            [("main_300k", True), ("main_500k", True)]

    def test_job_plan_pre_marks_then_plans(self, alerts, monkeypatch):
        """job_plan 开头先双账户收盘记账（mock），再出计划。"""
        import vinf.bt.planfill as PFM
        calls = []
        rec = {"skipped": False, "date": "x"}
        monkeypatch.setattr(PFM, "execute_day_for_account",
                            lambda acc, cap, **kw:
                            (calls.append((acc, kw.get("nav_only"))), (rec, None))[1])
        plan = {"decision_date": "20261009", "timing": {},
                "targets": [{"code": f"60000{i}"} for i in range(19)]}
        monkeypatch.setattr(PFM, "plan_next_day",
                            lambda *a, **kw: (plan, object()))
        monkeypatch.setattr(PFM, "_mirror_plan_to_dryrun",
                            lambda *a, **kw: {"date": "20261009"})
        out = J.job_plan({})
        steps = {s["name"]: s for s in out["steps"]}
        assert steps["close_mark"]["ok"] is True
        assert steps["plan"]["ok"] is True
        assert [c[0] for c in calls] == ["main_300k", "main_500k"]


class TestP03PhaseAnchorOutOfWindow:
    def test_cadence_independent_of_window(self, tmp_path):
        """窗口不含起始决策日：换仓节奏仍按 trade_cal 每 30 开市日。"""
        days = _real_open_days(140, end="20241231")
        inception = days[0]
        # 参考节奏：直接从 trade_cal 数
        import sqlite3
        con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
        all_days = [r[0] for r in con.execute(
            "SELECT cal_date FROM trade_cal WHERE CAST(is_open AS INTEGER)=1 "
            "AND cal_date>=? ORDER BY cal_date", (inception,))]
        con.close()
        dec_expected = set(all_days[::H])
        ex_expected = set(all_days[1::H])
        # 窗口 = 第 100 个开市日起（起始日不在窗口内）
        late = days[100:]
        base = _synth_base(late)
        ex_obj = ProductionExecutor(base, ExecConfig(capital=CAP), ledger=None,
                                    K=K, H=H, inception_date=inception)
        for d in late:
            assert ex_obj.is_decision_date(d) == (d in dec_expected)
            assert ex_obj.is_exec_date(d) == (d in ex_expected)
