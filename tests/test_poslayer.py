# -*- coding: utf-8 -*-
"""A12 仓位层测试 v2（对抗审查 20261010_5646f09 后重写）。

与 v1 的区别：每个测试都断言**金额语义**（现金、费用、份额的精确值），
不再是"能跑"级测试；补齐顺延/预算位次/满仓/M0 旁路/费率档等全部缺口。
费用期望值用 vinf.bt.engine2 的公式当场计算（回归钉住，防止层内公式漂移）。
"""
import numpy as np
import pytest

from vinf.bt.poslayer import PositionLayer, Position
from vinf.bt.engine2 import FEE, COMM_MIN, fees_at

SLIP = 0.001
CAP = 100_000.0
H = 5


def mk_layer(mode="M1", capital=CAP, **kw):
    L = PositionLayer(pos_mode=mode, H=H, **kw)
    if capital is not None:
        L.set_capital(capital)
    return L


def arr(n, val):
    return np.full(n, val)


class TestBuySellAccounting:
    """买卖的资金核算（P0-1/P0-2 回归钉住）。"""

    def test_buy_cash_exact(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        px = arr(3, 10.0)
        sells, buys = L.day_step(0, [0], px, arr(3, True))
        assert not sells and len(buys) == 1
        # 期望：per=10000 → shares=int(10000/(10*(1+FEE+slip)))//100*100 = 900
        exp_shares = int((CAP / 10) / (10.0 * (1 + FEE + SLIP))) // 100 * 100
        assert exp_shares == 900 and buys[0].shares == exp_shares
        _, trans = fees_at("20250102", "buy")
        exp_cost = exp_shares * 10.0
        exp_fee = max(exp_cost * FEE, COMM_MIN) + exp_cost * trans + exp_cost * SLIP
        assert exp_fee == pytest.approx(14.09)          # 5 + 0.09 + 9.0
        assert buys[0].cost == pytest.approx(exp_cost + exp_fee)
        assert L.cash == pytest.approx(CAP - exp_cost - exp_fee)
        assert L.trades[0]["kind"] == "buy" and L.trades[0]["j"] == 0

    def test_sell_at_expiry_cash_exact(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        cash_after_buy = L.cash
        sells, _ = L.day_step(H, [], arr(3, 11.0), arr(3, True))
        assert len(sells) == 1 and not L.positions
        gross = 900 * 11.0
        stamp, trans = fees_at("20250102", "sell")
        exp_fee = (max(gross * FEE, COMM_MIN) + gross * stamp
                   + gross * trans + gross * SLIP)
        assert exp_fee == pytest.approx(19.949)         # 5 + 4.95 + 0.099 + 9.9
        assert L.cash == pytest.approx(cash_after_buy + gross - exp_fee)
        assert L.trades[-1]["kind"] == "sell" and L.trades[-1]["sell_t"] == H
        # 买卖都入账（P2-3）
        assert [t["kind"] for t in L.trades] == ["buy", "sell"]

    def test_fee_regime_uses_dates(self):
        """同价格不同日期档（2023 前后印花税/过户费）→ 现金不同。"""
        def run(d):
            L = mk_layer("M1", dates=[d] * 10)
            L.day_step(0, [0], arr(3, 10.0), arr(3, True))
            L.day_step(H, [], arr(3, 11.0), arr(3, True))
            return L.cash, L.trades[-1]["fee"]

        cash_old, fee_old = run("20230101")   # stamp 0.001, trans 0.00002
        cash_new, fee_new = run("20240101")   # stamp 0.0005, trans 0.00001
        assert fee_old > fee_new and cash_old < cash_new


class TestSellDefer:
    """到期卖不出 → 顺延：仓位保留、现金不动、次日重试（P0-1/P1-4）。"""

    def _buy(self, L):
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))

    def test_defer_on_nan_price(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        self._buy(L)
        cash = L.cash
        px = arr(3, 11.0); px[0] = np.nan
        sells, _ = L.day_step(H, [], px, arr(3, True))
        assert not sells and len(L.positions) == 1      # 仓位不删
        assert L.cash == cash and L.n_deferred_sells == 1  # 现金不动
        # 次日恢复 → 卖出
        sells, _ = L.day_step(H + 1, [], arr(3, 11.0), arr(3, True))
        assert len(sells) == 1 and not L.positions
        assert L.trades[-1]["sell_t"] == H + 1

    def test_defer_on_untradeable(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        self._buy(L)
        cash = L.cash
        tr = arr(3, True); tr[0] = False                 # 一字跌停语义
        sells, _ = L.day_step(H, [], arr(3, 11.0), tr)
        assert not sells and len(L.positions) == 1
        assert L.cash == cash and L.n_deferred_sells == 1

    def test_zero_price_defers(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        self._buy(L)
        px = arr(3, 0.0)
        sells, _ = L.day_step(H, [], px, arr(3, True))
        assert not sells and len(L.positions) == 1 and L.n_deferred_sells == 1


class TestM1rDeferOrder:
    """M1r 顺延必须不受预算耗尽/满仓/位次影响（P1-1）。"""

    def test_defer_despite_budget_exhausted(self):
        L = mk_layer("M1r", slot_budget=1, dates=["20250102"] * 10)
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))   # 买 0
        # 新股排前面，耗尽预算；旧股排后面——旧股的顺延仍必须生效
        sells, buys = L.day_step(1, [1, 0], arr(3, 10.0), arr(3, True))
        assert len(buys) == 1 and buys[0].j == 1
        p0 = [p for p in L.positions if p.j == 0][0]
        assert p0.sell_by == 1 + H                        # 已顺延

    def test_defer_despite_full(self):
        L = mk_layer("M1r", max_positions=1, slot_budget=1,
                     dates=["20250102"] * 10)
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        _, buys = L.day_step(1, [1, 0], arr(3, 10.0), arr(3, True))
        assert not buys and L.n_skipped_full == 1
        p0 = [p for p in L.positions if p.j == 0][0]
        assert p0.sell_by == 1 + H and len(L.positions) == 1

    def test_m1r_stop_recommending_sells(self):
        L = mk_layer("M1r", dates=["20250102"] * 10)
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        L.day_step(1, [0], arr(3, 10.0), arr(3, True))   # 顺延到 1+H
        sells, _ = L.day_step(1 + H, [], arr(3, 10.0), arr(3, True))
        assert len(sells) == 1 and not L.positions        # 停推后到期卖出


class TestM2Batches:
    """M2 加批：默认 2 批、独立到期、满批计数（P1-5/P2-1）。"""

    def test_m2_default_two_batches(self):
        L = mk_layer("M2", dates=["20250102"] * 10)
        assert L.max_batches == 2
        _, b1 = L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        _, b2 = L.day_step(1, [0], arr(3, 10.0), arr(3, True))
        assert b1[0].sell_by == 0 + H and b2[0].sell_by == 1 + H  # 独立到期
        assert L.hold_batches(0) == 2 and len(L.positions) == 2
        # 第三次推荐 → 满批放弃
        _, b3 = L.day_step(2, [0], arr(3, 10.0), arr(3, True))
        assert not b3 and L.n_skipped_batches == 1 and len(L.positions) == 2

    def test_m2_explicit_override(self):
        assert PositionLayer(pos_mode="M2", H=H,
                             max_batches_per_stock=3).max_batches == 3

    def test_m2_batches_sell_independently(self):
        L = mk_layer("M2", dates=["20250102"] * 10)
        L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        L.day_step(1, [0], arr(3, 10.0), arr(3, True))
        s1, _ = L.day_step(0 + H, [], arr(3, 11.0), arr(3, True))
        assert len(s1) == 1 and L.hold_batches(0) == 1   # 只卖第一批
        s2, _ = L.day_step(1 + H, [], arr(3, 11.0), arr(3, True))
        assert len(s2) == 1 and not L.positions


class TestLimitsAndCounters:
    """三道限额 + 逐个计数（P1-3/P2-1）。"""

    def test_slot_budget_limits(self):
        L = mk_layer("M1", slot_budget=2, dates=["20250102"] * 10)
        _, buys = L.day_step(0, [0, 1, 2, 3], arr(5, 10.0), arr(5, True))
        assert len(buys) == 2 and {b.j for b in buys} == {0, 1}
        assert L.n_skipped_budget == 2                    # 逐个计，不按天

    def test_max_positions_cap(self):
        L = mk_layer("M1", max_positions=2, slot_budget=10,
                     dates=["20250102"] * 10)
        _, buys = L.day_step(0, [0, 1, 2], arr(3, 10.0), arr(3, True))
        assert len(buys) == 2 and L.n_skipped_full == 1

    def test_budget_zero_disables_buys(self):
        L = mk_layer("M1", slot_budget=0, dates=["20250102"] * 10)
        _, buys = L.day_step(0, [0], arr(3, 10.0), arr(3, True))
        assert not buys and L.n_skipped_budget == 1 and L.cash == CAP

    def test_suspended_not_bought(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        tr = arr(3, True); tr[0] = False
        _, buys = L.day_step(0, [0], arr(3, 10.0), tr)
        assert not buys and L.cash == CAP and L.n_skipped_untradeable == 1

    def test_nan_price_not_bought(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        px = arr(3, 10.0); px[0] = np.nan
        _, buys = L.day_step(0, [0], px, arr(3, True))
        assert not buys and L.cash == CAP and L.n_skipped_untradeable == 1


class TestM0Bypass:
    """M0：day_step 严格旁路（P1-2）——基线由"不用本层"的原回测路径保证。"""

    def test_m0_day_step_noop(self):
        L = mk_layer("M0", dates=["20250102"] * 10)
        L.positions.append(Position(0, 0, 900, 9014.09, H))   # 手工种子仓位
        cash = L.cash
        sells, buys = L.day_step(30, [0, 1], arr(3, 10.0), arr(3, True))
        assert sells == [] and buys == []
        assert len(L.positions) == 1 and L.cash == cash       # 仓位/现金原封不动
        assert (L.n_skipped_full, L.n_deferred_sells) == (0, 0)


class TestRebalance:
    """实验性整批换仓：封顶、先过滤、顺延（P1-3）。"""

    def test_caps_and_allocation(self):
        L = mk_layer("M0", max_positions=3, dates=["20250102"] * 10)
        sells, buys = L.rebalance(0, [0, 1, 2, 3, 4], arr(5, 10.0), arr(5, True))
        assert not sells and len(buys) == 3 and L.n_skipped_full == 2
        per = CAP / 3
        exp_shares = int(per / (10.0 * (1 + FEE + SLIP))) // 100 * 100
        assert exp_shares == 3300
        assert all(b.shares == exp_shares for b in buys)
        _, trans = fees_at("20250102", "buy")
        cost = exp_shares * 10.0
        fee = max(cost * FEE, COMM_MIN) + cost * trans + cost * SLIP
        assert L.cash == pytest.approx(CAP - 3 * (cost + fee))

    def test_untradeable_target_not_bought(self):
        L = mk_layer("M0", dates=["20250102"] * 10)
        tr = arr(3, True); tr[0] = False
        _, buys = L.rebalance(0, [0, 1], arr(3, 10.0), tr)
        assert [b.j for b in buys] == [1] and L.n_skipped_untradeable == 1

    def test_held_with_nan_price_defers_not_vanishes(self):
        L = mk_layer("M0", dates=["20250102"] * 10)
        L.positions.append(Position(5, 0, 900, 9014.09, 1))
        px = arr(6, 10.0); px[5] = np.nan
        sells, buys = L.rebalance(0, [0], px, arr(6, True))
        assert not sells and L.hold_batches(5) == 1        # 卖不出 → 保留
        assert L.n_deferred_sells == 1


class TestValidation:
    def test_h0_raises(self):
        with pytest.raises(ValueError):
            PositionLayer(pos_mode="M1", H=0)

    def test_max_positions0_raises(self):
        with pytest.raises(ValueError):
            PositionLayer(pos_mode="M1", H=H, max_positions=0)

    def test_capital_guard(self):
        L = PositionLayer(pos_mode="M1", H=H)             # 未 set_capital
        with pytest.raises(RuntimeError):
            L.day_step(0, [0], arr(3, 10.0), arr(3, True))

    def test_hold_js_returns_indices(self):
        L = mk_layer("M1", dates=["20250102"] * 10)
        L.day_step(0, [2], arr(3, 10.0), arr(3, True))
        assert L.hold_js() == {2}
