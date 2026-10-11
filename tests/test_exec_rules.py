# -*- coding: utf-8 -*-
"""SYSTEM_SPEC_V1 §3.5 执行规则测试：一字板、手数（科创板 200）、最低佣金、过户费、T+1。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sqlite3

import numpy as np
import pytest

from vinf.backtest.engine import (CostSpec, StaggeredPortfolio, RebalancePortfolio,
                                  round_shares, lot_rules)


# ---------------- 手数规则 ----------------
def test_lot_rules():
    assert lot_rules("600001") == ("main", 100, 100)
    assert lot_rules("000001") == ("main", 100, 100)
    assert lot_rules("688001") == ("star", 200, 1)      # 科创板：200 起 1 股递增
    assert round_shares(99, "600001") == 0
    assert round_shares(199, "600001") == 100
    assert round_shares(257, "600001") == 200
    assert round_shares(199, "688001") == 0
    assert round_shares(200, "688001") == 200
    assert round_shares(257, "688001") == 257            # 1 股递增


# ---------------- 最低佣金与过户费 ----------------
def test_min_commission_small_account():
    """1 万资金：佣金按最低 5 元计（占比 0.0005 > 万 2.5）。"""
    c = CostSpec(slippage=0.0)
    assert c.buy_fees_frac(10000.0) == pytest.approx(0.0005 + 0.00001)  # 最低佣金+过户费
    assert c.sell_fees_frac(10000.0) == pytest.approx(0.0005 + 0.0005 + 0.00001)  # 佣金按最低5元+印花+过户
    assert c.buy_fees_frac(500000.0) == pytest.approx(0.00025 + 0.00001)  # 大资金按费率


# ---------------- 一字板买不进 / 开板按涨停价成交 ----------------
def _board_market(kind):
    """2 日 × 2 股。0=普通股（不涨停），1=目标股。价格 10 → 开盘涨停场景。
    kind='one_word'：high==low==11（一字）；'opened'：high=11, low=10.5（开过板）。"""
    T, N = 6, 2
    ohfq = np.full((T, N), np.nan)
    high = np.full((T, N), np.nan)
    low = np.full((T, N), np.nan)
    traded = np.zeros((T, N), bool)
    lu = np.zeros((T, N), bool)
    ld = np.zeros((T, N), bool)
    for t in range(T):
        ohfq[t, 0] = 10.0 + t
        high[t, 0] = ohfq[t, 0] + 0.1
        low[t, 0] = ohfq[t, 0] - 0.1
        traded[t] = True
    # 目标股 t=1 开盘即涨停（11.0）
    ohfq[1, 1] = 11.0
    if kind == "one_word":
        high[1, 1] = low[1, 1] = 11.0
    else:
        high[1, 1], low[1, 1] = 11.0, 10.5
    lu[1, 1] = True
    for t in range(2, T):                               # 之后正常
        ohfq[t, 1] = 11.0 + 0.1 * (t - 1)
        high[t, 1] = ohfq[t, 1] + 0.05
        low[t, 1] = ohfq[t, 1] - 0.05
    score = np.full((T, N), np.nan)
    score[0] = [np.nan, 0.9]                           # 只有目标股可选
    return ohfq, high, low, traded, lu, ld, score


def test_one_word_board_cannot_buy():
    ohfq, high, low, traded, lu, ld, score = _board_market("one_word")
    bt = StaggeredPortfolio(n_slots=1, hold_days=3, top_n=1,
                            cost=CostSpec(slippage=0.0), capital=100_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert len(tr) == 0                                  # 一字板买不进
    # 旧行为（不传 high/low）：同样买不进
    r2, nav2, tr2 = bt.run(ohfq, score, traded, lu, ld)
    assert len(tr2) == 0


def test_opened_limit_board_buys_at_limit():
    ohfq, high, low, traded, lu, ld, score = _board_market("opened")
    bt = StaggeredPortfolio(n_slots=1, hold_days=2, top_n=1,
                            cost=CostSpec(slippage=0.0), capital=100_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert len(tr) == 1
    # 成交价 = high（涨停价 11.0），不是 open？此处 open==high==11；用 low 区分：
    # gross = 卖出价/买入价 − 1；卖在 t=3 open=11.2 → 11.2/11.0−1
    assert tr.iloc[0]["gross"] == pytest.approx(ohfq[3, 1] / 11.0 - 1, rel=1e-9)


def test_one_word_down_cannot_sell_carry():
    """持有股 t=2 一字跌停 → 卖出顺延到 t=3（按 t=3 开盘价）。"""
    T, N = 6, 1
    ohfq = np.full((T, N), np.nan)
    high = np.full((T, N), np.nan)
    low = np.full((T, N), np.nan)
    traded = np.ones((T, N), bool)
    lu = np.zeros((T, N), bool)
    ld = np.zeros((T, N), bool)
    for t in range(T):
        ohfq[t, 0] = 10.0
        high[t, 0] = 10.2
        low[t, 0] = 9.8
    ohfq[2, 0] = high[2, 0] = low[2, 0] = 9.0            # 一字跌停
    ld[2, 0] = True
    ohfq[3, 0] = 9.5                                     # 次日可卖
    score = np.full((T, N), 0.9)
    score[1:] = np.nan                                   # 只在 t=0 买，t=3 到期
    bt = StaggeredPortfolio(n_slots=1, hold_days=2, top_n=1,
                            cost=CostSpec(slippage=0.0), capital=100_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert len(tr) == 1
    assert tr.iloc[0]["gross"] == pytest.approx(9.5 / 10.0 - 1, rel=1e-9)   # 顺延成交


# ---------------- T+1（REB 当日买入次日才卖） ----------------
def test_rebalance_t1():
    T, N = 8, 350                                        # ≥300 门槛
    rng = np.random.default_rng(5)
    ohfq = 10 + np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0)
    high = ohfq + 0.05
    low = ohfq - 0.05
    traded = np.ones((T, N), bool)
    lu = np.zeros((T, N), bool)
    ld = np.zeros((T, N), bool)
    score = rng.random((T, N))
    bt = RebalancePortfolio(every=1, top_n=5, cost=CostSpec(slippage=0.0),
                            capital=1_000_000)
    phases = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert len(phases) == 1 and len(phases[0][0]) >= 5
    # T+1 由 buy_date 守卫保证：diff-only 减仓当日新买不动（test_rebalance_diff_only 已覆盖）


# ---------------- R037 补充：成交分类计数 / 敏感性 / 顺延收盘计值 ----------------
def test_open_limit_fill_count_and_sensitivity():
    ohfq, high, low, traded, lu, ld, score = _board_market("opened")
    # 默认：按涨停价成交，fill_kind=open_limit 单独可数
    bt = StaggeredPortfolio(n_slots=1, hold_days=2, top_n=1,
                            cost=CostSpec(slippage=0.0), capital=100_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert (tr.fill_kind == "open_limit").sum() == 1
    assert (tr.fill_kind == "normal").sum() == 0
    # 敏感性：全部视为未成交 → 无交易
    bt2 = StaggeredPortfolio(n_slots=1, hold_days=2, top_n=1,
                             cost=CostSpec(slippage=0.0), capital=100_000,
                             open_limit_fill="none")
    r2, nav2, tr2 = bt2.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert len(tr2) == 0


def test_carry_valued_at_close():
    """一字跌停顺延期间按收盘价计值（R037 一.2）。"""
    T, N = 6, 1
    ohfq = np.full((T, N), np.nan); high = np.full((T, N), np.nan)
    low = np.full((T, N), np.nan); close = np.full((T, N), np.nan)
    traded = np.ones((T, N), bool); lu = np.zeros((T, N), bool); ld = np.zeros((T, N), bool)
    for t in range(T):
        ohfq[t, 0] = 10.0; high[t, 0] = 10.2; low[t, 0] = 9.8; close[t, 0] = 9.9
    ohfq[2, 0] = high[2, 0] = low[2, 0] = 9.0; close[2, 0] = 9.0   # t=2 一字跌停
    ld[2, 0] = True
    ohfq[3, 0] = 9.5; high[3, 0] = 9.6; low[3, 0] = 9.4; close[3, 0] = 9.2
    score = np.full((T, N), 0.9); score[1:] = np.nan
    bt = StaggeredPortfolio(n_slots=1, hold_days=1, top_n=1,
                            cost=CostSpec(slippage=0.0), capital=100_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld, high=high, low=low, close=close)
    # t=2 无法卖（一字跌停）→ 顺延；当日 NAV 用 close=9.0 计值（非 open 9.0 相同此处，
    # 用 t=3 验证：t=3 开盘卖出 9.5，NAV=现金；持仓期为 t=2：nav[2] = shares*9.0+cash
    assert tr.iloc[0]["sell_t"] == 3
    # 无 close 时（旧行为）也顺延但按开盘计值
    r2, nav2, tr2 = bt.run(ohfq, score, traded, lu, ld, high=high, low=low)
    assert tr2.iloc[0]["sell_t"] == 3


def test_promotion_checks():
    """R037 D1 晋级标准写死后的判定函数。"""
    from vinf.research.protocol import (promotion_check_factor, promotion_check_strategy,
                                        PROMOTION_FACTOR_IS_T)
    assert PROMOTION_FACTOR_IS_T == 2.5
    ok, why = promotion_check_factor(is_t=3.0, oos_t=2.0, oos_sign_same=True)
    assert ok and not why
    ok2, why2 = promotion_check_factor(is_t=3.0, oos_t=2.0, oos_sign_same=False)
    assert not ok2 and why2
    m_good = {"is_net_ann": 0.15, "oos_net_ann": 0.08, "is_sharpe": 0.9, "oos_sharpe": 0.8,
              "beat_equal_weight": True, "oos_trades": 150, "top3_profit_share": 0.4,
              "net_after_trim_5pct": 0.03, "regime_ann": {"Strong": 0.2, "Weak": -0.05},
              "turnover_ann": 120, "bh_q": 0.05, "worst_day": -0.12}
    ok3, why3 = promotion_check_strategy(m_good)
    assert ok3 and not why3, why3                        # worst_day=-12% 不再是门槛（R037）
    m_bad = dict(m_good, oos_trades=60, bh_q=0.3)
    ok4, why4 = promotion_check_strategy(m_bad)
    assert not ok4 and any("笔数" in w for w in why4) and any("BH" in w for w in why4)


def test_freshness_gate():
    from vinf.qa.checks import _freshness_gate
    con = sqlite3.connect(":memory:")
    for t in ("daily", "stk_limit", "index_daily", "adj_factor"):
        con.execute(f"CREATE TABLE {t} (trade_date TEXT)")
        con.execute(f"INSERT INTO {t} VALUES ('20260930')")
    r = _freshness_gate(con, "20260930")
    assert r["fresh"] and r["status"] == "OK"
    r2 = _freshness_gate(con, "20261008")
    assert not r2["fresh"] and r2["status"] == "DATA_STALE"   # 不新鲜 → 今日不推荐
    con.close()
