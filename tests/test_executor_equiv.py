# -*- coding: utf-8 -*-
"""REVIEW_092 §2 修改要求 2（等价测试，单元层；REVIEW_095 一/三 改版后）。

生产执行层逐日回放（真实日历日期；决策日出计划 → 次日竞价补行先卖后买）
与 Engine2.run(start_offset=同相位) 在同一网格上必须**逐日完全一致**：
净值 / 现金 / 持仓（股数） / 成交序列。

注意（REVIEW_095 三）：相位改为按 trade_cal 从起始决策日数后，单元测试的
网格日期必须是**真实开市日**（旧版构造的每月 1-30 假日期与真实日历不符）。
2025H2 全量回放见 scripts/executor_equiv_2025h2.py。
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.bt.engine2 import Engine2, ExecConfig
from vinf.bt.executor import ProductionExecutor
from vinf.bt.frozen import FrozenLedger

TZ = timezone(timedelta(hours=8))
H, K, S_OFF = 10, 3, 5           # 相位：决策日 = 起始日后第 5 个开市日

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def _open_days(n=60, end="20240430"):
    import sqlite3
    if not os.path.isfile(r"D:/stockdb/tushare_relay.db"):
        pytest.skip("relay DB 不在本机")
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    rows = [r[0] for r in con.execute(
        "SELECT cal_date FROM trade_cal WHERE CAST(is_open AS INTEGER)=1 "
        "AND cal_date<=? ORDER BY cal_date DESC LIMIT ?", (end, n))]
    con.close()
    return sorted(rows)


def _base(days, N=6):
    T = len(days)
    codes = np.array(["600001", "600002", "000003", "300004", "688005", "600006"])
    raw_open = np.array([[10.0 * (1 + 0.001 * t)] * N for t in range(T)])
    raw_close = raw_open * 1.001
    return dict(dates=list(days), T=T, N=N, codes=codes,
                raw_open=raw_open, raw_close=raw_close,
                amount=np.full((T, N), 1e9), total_mv=np.full((T, N), 5e10),
                traded=np.ones((T, N), bool), delist=np.zeros((T, N), bool),
                one_word_up=np.zeros((T, N), bool),
                one_word_dn=np.zeros((T, N), bool),
                st_kind=np.zeros((T, N), np.uint8),
                dividends=[], board=np.array([2, 2, 2, 1, 0, 2]))


def _score(base):
    sc = np.full((base["T"], base["N"]), np.nan)
    sc[:, :3] = np.linspace(2, 1, 3)
    sc[:, 3] = 1.5
    sc[:, 4] = 1.2
    sc[:, 5] = 0.8
    return sc


def _quotes(base, t):
    return {str(c): {"px": float(base["raw_open"][t, j]),
                     "suspended": not bool(base["traded"][t, j]),
                     "at_limit_up": bool(base["one_word_up"][t, j]),
                     "at_limit_down": bool(base["one_word_dn"][t, j])}
            for j, c in enumerate(base["codes"])}


@pytest.mark.parametrize("mode", ["grid", "full"])
def test_executor_equals_engine2_run(tmp_path, mode):
    days = _open_days(60)
    inception = days[S_OFF]                      # 起始决策日（相位锚）
    sc = _score(_base(days))
    ref = Engine2(_base(days), ExecConfig(capital=100_000))
    r, nav_ref, trades_ref = ref.run(sc, H=H, K=K, pool="main", start_offset=S_OFF)

    b = _base(days)
    led = FrozenLedger("equiv_test", root=str(tmp_path))
    ex = ProductionExecutor(b, ExecConfig(capital=100_000), led,
                            K=K, H=H, inception_date=inception)
    plans = {}
    daily = []
    for t in range(S_OFF, b["T"]):
        if ex.is_decision_day(t):
            tg = ex.eng.plan_day(sc, t, K=K, pool="main")
            plans[t] = json.loads(json.dumps([str(b["codes"][j]) for j in tg]))
            led.append_plan(b["dates"][t], plans[t], metadata={"K": K},
                            now=datetime(2024, 1, int(b["dates"][t][6:8]) % 28 + 1,
                                         21, 45, tzinfo=TZ))
        quotes = _quotes(b, t) if (mode == "full" and ex.is_exec_day(t)) else None
        rec = ex.day(t, plan_codes=plans.get(t - 1), quotes=quotes,
                     close_px_available=True)
        ex.write_day(rec, plan_hash=None,
                     now=datetime(2024, 1, int(b["dates"][t][6:8]) % 28 + 1,
                                  16, 55, tzinfo=TZ))
        daily.append(rec)

    for t, rec in enumerate(daily, start=S_OFF):
        assert rec["nav"] == nav_ref[t], f"day {t} nav 不等"
    assert ex.eng.cash == ref.cash
    got = sorted((str(b["codes"][p["j"]]), p["shares"]) for p in ex.eng.positions)
    want = sorted((str(ref.b["codes"][p["j"]]), p["shares"]) for p in ref.positions)
    assert got == want
    tk = [(tr["code"], tr["shares"], tr["kind"], tr["buy_t"], tr["sell_t"])
          for tr in ex.eng.trades]
    rk = [(tr["code"], tr["shares"], tr["kind"], tr["buy_t"], tr["sell_t"])
          for tr in trades_ref]
    assert tk == rk
    ok, at = led.verify_chain("fills")
    assert ok and at == 0


def test_non_rebalance_day_recorded_as_false(tmp_path):
    days = _open_days(20)
    b = _base(days)
    led = FrozenLedger("equiv_test2", root=str(tmp_path))
    ex = ProductionExecutor(b, ExecConfig(capital=100_000), led,
                            K=K, H=30, inception_date=days[2])
    recs = [ex.day(t) for t in range(3, 8)]      # 执行日 = days[3]；4-7 非换仓
    assert recs[0]["rebalance"] is True
    assert all(r["rebalance"] is False for r in recs[1:])
    assert all(r["nav"] > 0 for r in recs)
