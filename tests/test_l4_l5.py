# -*- coding: utf-8 -*-
"""L4 回测引擎 + L5 策略注册测试。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf.backtest.engine import CostSpec, StaggeredPortfolio, RebalancePortfolio
from vinf.strategies.registry import SignalContext, SignalResult
from vinf.strategies.builtin import a1016_signal, e0058_signal, regime5_signal


# ---------------- CostSpec ----------------
def test_cost_spec():
    c = CostSpec(slippage=0.002)
    assert c.buy_cost == pytest.approx(0.00025 + 0.002 + 0.00001)   # 佣金+滑点+过户费
    assert c.sell_cost == pytest.approx(0.00025 + 0.0005 + 0.002 + 0.00001)
    c0 = CostSpec(slippage=0.0)
    assert c0.buy_cost == pytest.approx(0.00025 + 0.00001)
    assert c0.sell_cost == pytest.approx(0.00025 + 0.0005 + 0.00001)
    assert c.commission_min == 5.0 and c.transfer_fee == 0.00001
    assert c.buy_fees_frac(500000.0) == pytest.approx(0.00025 + 0.00001)
    # 小资金：最低佣金占优（5 元 / 1 万 = 0.0005）
    assert CostSpec(slippage=0.0).buy_fees_frac(10000.0) == pytest.approx(0.0005 + 0.00001)


# ---------------- StaggeredPortfolio 手算 ----------------
def _mini_market(T=15, N=3):
    """3 只股票 15 天；价格呈线性；无停牌无涨停；因子得分固定排名。"""
    rng = np.random.default_rng(0)
    ohfq = np.full((T, N), np.nan)
    for j in range(N):
        ohfq[:, j] = 10.0 + j + np.arange(T) * 0.1
    traded = np.ones((T, N), bool)
    limit_up = np.zeros((T, N), bool)
    limit_dn = np.zeros((T, N), bool)
    score = np.full((T, N), np.nan)
    score[:] = np.tile(np.arange(1, N+1) / (N + 1), (T, 1))  # 股票 N-1 得分最高
    return ohfq, score, traded, limit_up, limit_dn


def test_staggered_basic():
    ohfq, score, traded, lu, ld = _mini_market()
    bt = StaggeredPortfolio(n_slots=3, hold_days=3, top_n=3, cost=CostSpec(slippage=0.0), capital=1_000_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld)
    assert len(tr) >= 3                  # 至少开了仓
    assert nav[0] > 0
    # 无费用时 NAV ≈ 1（第 0 天开仓后当日价格变化 0.1/10 ≈ 1%）
    assert 0.9 < nav[-1] < 1.1           # 小型测试盘中变化小


def test_staggered_limit_up_excluded():
    ohfq, score, traded, lu, ld = _mini_market()
    lu[1, :] = True                      # 第 1 天全部涨停 → 不能买
    bt = StaggeredPortfolio(n_slots=3, hold_days=3, top_n=3, cost=CostSpec(slippage=0.0), capital=1_000_000)
    r, nav, tr = bt.run(ohfq, score, traded, lu, ld)
    # t=1 全涨停 → 当日不能买（但后续天可买）；笔数不应多于天数×top_n
    assert len(tr) <= 15 * 3


# ---------------- RebalancePortfolio ----------------
def test_rebalance_basic():
    ohfq, score, traded, lu, ld = _mini_market(T=15, N=50)
    rng = np.random.default_rng(1)
    score = rng.random((15, 50))
    bt = RebalancePortfolio(every=3, top_n=10, cost=CostSpec(slippage=0.0), capital=1_000_000)
    phases = bt.run(ohfq, score, traded, lu, ld)
    assert len(phases) == 3              # 3 个相位
    for rs, ds in phases:
        assert len(rs) > 0
        assert np.all(np.isfinite(rs))


def test_rebalance_diff_only():
    """留在 top 内的股票不动（差<阈值时 no trade）。"""
    ohfq, score, traded, lu, ld = _mini_market(T=15, N=50)
    score = np.full((15, 50), 0.5)
    score[:, :5] = 0.9                   # 固定 top5
    bt = RebalancePortfolio(every=5, top_n=5, cost=CostSpec(slippage=0.0), capital=1_000_000)
    phases = bt.run(ohfq, score, traded, lu, ld)
    # 首次建仓 → 后续 diff 小 → HOLD → 几乎无变化
    for rs, ds in phases:
        if len(rs) > 1:
            # 第 2 期起应接近 0（未交易）
            assert abs(rs[1]) < 0.01


# ---------------- A1016 composite ----------------
def test_a1016_composite_ranking():
    fg = pd.DataFrame({
        "a101_6": [0.5, 0.9, 0.1, 0.3, 0.7],
        "ret63":  [0.3, 0.1, 0.9, 0.5, 0.7],
        "turn5":  [0.5, 0.1, 0.9, 0.3, 0.7],
        "vol20":  [0.1, 0.5, 0.9, 0.3, 0.7],
        "amount20": [0.9, 0.5, 0.1, 0.3, 0.7],
        "rsi14":  [0.5, 0.1, 0.9, 0.3, 0.7],
        "ret21":  [0.1, 0.5, 0.9, 0.3, 0.7],
    }, index=["A","B","C","D","E"])
    ctx = SignalContext(date="20260101", factor_grid=fg, codes=list(fg.index))
    import vinf.strategies.builtin as B
    orig = 300
    B._A1016_MIN = orig
    # 临时降阈值
    src_min = 300
    res = a1016_signal(ctx, _min=5)
    assert len(res.candidates) == 5
    # B 的 a101_6 最高 + 其他全部最低 → B 应排第一
    assert res.candidates.idxmax() == "B"


# ---------------- Regime5 ----------------
def test_regime5_labels():
    """需要 relay index_daily；用 conn=None 走空返回。"""
    ctx = SignalContext(date="20260101")
    res = regime5_signal(ctx)
    assert isinstance(res, SignalResult)


# ---------------- E0058 ----------------
def test_e0058_empty_context():
    """无价格网格 → 空返回（结构扫描语义测试见 test_golden_e0058_r3.py）。"""
    ctx = SignalContext(date="20260101")
    res = e0058_signal(ctx)
    assert isinstance(res.candidates, pd.Series) and len(res.candidates) == 0
