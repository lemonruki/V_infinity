# -*- coding: utf-8 -*-
"""A12：Engine2 动态持仓层 v2（对抗审查 20261010_5646f09 修复版）。

信号层每天产出一个推荐名单（排好序）。持仓层决定买什么、加不加仓、什么时候卖。
信号与执行的分离让 A1016、S-REV5、AERP、E0058 都能直接接上。

四种模式（pos_mode）：
- M0 rebalance：**本层不参与**——day_step() 立即返回空。现行回测路径原样运行，
  因此 M0 基线等价（主板 H30K10 = +10.96%、0.0bp）由"不经过本层"结构性保证。
  rebalance() 仅供独立实验，**不是**基线等价物（见下方"层不处理的语义"）。
- M1 roll_new_only：已持有的不动（卖出日不变），只买入新推荐的。
- M2 roll_add：已持有的可再加一批（默认每只最多 2 批），各批独立计算持有期。
- M1r roll_new_only_reset：同 M1，但被重新推荐的持仓卖出日顺延 H 天。
  顺延在买入扫描**之前**独立完成，不受买入预算耗尽/满仓影响、与推荐位次无关。
  边界（复审 N2）：持有股恰在到期日（t==sell_by）当天才首次被推荐时，按到期
  语义先卖、随后作为新股买回（一轮费用 churn）。是否改为"到期日先查顺延再卖"
  留给 S-REV5 预登记裁决。

费用：复用 vinf.bt.engine2 的日期费率（FEE 佣金/COMM_MIN 最低 5 元/fees_at 印花税+
过户费）加滑点；构造时传入 dates（每 slot 的日历日期）以启用日期档，缺省用最新档。

卖出顺延（Engine2 语义）：到期日停牌/价格缺失/不可交易 → 本日不卖、不删仓位、
不计现金，下一交易日重试（n_deferred_sells 计数）。**任何仓位都不会在不回收
现金的情况下被移除。**

层不处理的语义（属于 Engine2/外层完整回测的职责，接入时由外层补充）：
退市计价（delist_zero/合并对价）、分红送转、容量约束、科创板 200 股手数、
一字涨停买入过滤、候补名单 K 筛选。本层仅用于 M1/M2/M1r 执行模式研究。
"""
import numpy as np

from vinf.bt.engine2 import FEE, COMM_MIN, fees_at

_LATEST_REGIME_DATE = "99999999"   # fees_at 比较用：落到最新费率档


class Position:
    """一批持仓（同一只股票的一次建仓）。j 是网格内的 stock index，
    是本层唯一的身份标识——本层不接触真实股票代码。"""
    __slots__ = ("j", "buy_t", "shares", "cost", "sell_by")

    def __init__(self, j, buy_t, shares, cost, sell_by):
        self.j = j            # stock index in grid
        self.buy_t = buy_t    # buy slot index
        self.shares = shares
        self.cost = cost      # total cost including fees
        self.sell_by = sell_by  # earliest sell slot (buy_t + H)


class PositionLayer:
    """动态持仓层：接收每日推荐名单，管理买卖。

    Parameters
    ----------
    pos_mode : str
        "M0" | "M1" | "M2" | "M1r"
    H : int
        持有 H 个交易日后在第 H+1 日开盘卖出（>=1）
    max_positions : int
        并发批数上限（M2 第二批占一个名额：每只 2 批 = 20% 资金 × 10 名额）
    max_batches_per_stock : int | None
        每只股票最多几批；None = 自动（M2 → 2，其他 → 1）
    slot_budget : int | None
        每天最多新买 k 只；None = 自动 max(1, max_positions // H)；0 = 关闭买入
    dates : list[str] | None
        每 slot 的日历日期 "YYYYMMDD"，供日期费率使用；None = 最新费率档
    slip : float
        滑点（Engine2 默认 0.001）
    lot : int
        每手股数（主板 100；科创板由外层处理）
    """

    def __init__(self, pos_mode="M0", H=30, max_positions=10,
                 max_batches_per_stock=None, slot_budget=None,
                 dates=None, slip=0.001, lot=100):
        assert pos_mode in ("M0", "M1", "M2", "M1r")
        if H < 1:
            raise ValueError(f"H 必须 >= 1，收到 {H}")
        if max_positions < 1:
            raise ValueError(f"max_positions 必须 >= 1，收到 {max_positions}")
        self.mode = pos_mode
        self.H = H
        self.max_positions = max_positions
        self.max_batches = (max_batches_per_stock if max_batches_per_stock is not None
                            else (2 if pos_mode == "M2" else 1))
        if self.max_batches < 1:
            raise ValueError("max_batches 必须 >= 1")
        self.slot_budget = (slot_budget if slot_budget is not None
                            else max(1, max_positions // H))
        self.dates = dates
        self.slip = slip
        self.lot = lot
        self.positions = []          # list[Position]
        self.cash = 0.0
        self._initial_capital = None
        # 计数器（每推荐/每仓位逐个计，不按天合并）
        self.n_skipped_full = 0          # 满仓放弃
        self.n_skipped_budget = 0        # 预算耗尽放弃
        self.n_skipped_batches = 0       # 已满批放弃
        self.n_skipped_untradeable = 0   # 停牌/价格缺失放弃
        self.n_skipped_small = 0         # 资金量不足一手放弃
        self.n_deferred_sells = 0        # 到期卖不出（顺延）
        self.trades = []                 # 成交记录（买和卖都记）

    # ---------- 每日调用 ----------

    def day_step(self, t, recommendations, prices, tradeable):
        """每个交易日调用一次。

        Parameters
        ----------
        t : int — 当前 slot index
        recommendations : list[int] — 今日推荐的 stock index（按排名排序）
        prices : np.ndarray — 当日 open 价格（NaN=不可交易）
        tradeable : np.ndarray — bool，今日是否可交易（非停牌/一字等）

        Returns
        -------
        sells : list[Position] — 今日实际卖出的持仓（顺延的不在其中）
        buys : list[Position] — 今日新买入的持仓
        """
        if self.mode == "M0":
            return [], []          # M0：本层不参与（旁路无需资金状态），外层回测按原路径执行
        self._require_capital()
        sells = self._do_sells(t, prices, tradeable)
        buys = self._do_buys(t, recommendations, prices, tradeable)
        return sells, buys

    # ---------- 卖出逻辑 ----------

    def _do_sells(self, t, prices, tradeable=None):
        """到期卖出：sell_by <= t 的仓位，可交易才卖；否则顺延到下一日重试。"""
        sold = []
        for p in [p for p in self.positions if p.sell_by <= t]:
            px, ok = self._px_ok(p.j, prices, tradeable)
            if not ok:
                self.n_deferred_sells += 1     # 不删仓位、不动现金
                continue
            self._execute_sell(p, px, t)
            sold.append(p)
        return sold

    def _sell_all(self, t, prices, tradeable=None):
        """rebalance 用：清掉全部持仓，卖不出的保留（顺延语义同 _do_sells）。"""
        sold = []
        for p in list(self.positions):
            px, ok = self._px_ok(p.j, prices, tradeable)
            if not ok:
                self.n_deferred_sells += 1
                continue
            self._execute_sell(p, px, t)
            sold.append(p)
        return sold

    def _execute_sell(self, p, px, t):
        """按 Engine2 费用卖出一只并回收现金。调用方保证 px 可用。"""
        self.positions.remove(p)
        gross = p.shares * px
        fee = self._sell_fee(gross, t)
        self.cash += gross - fee
        self.trades.append(dict(j=p.j, buy_t=p.buy_t, sell_t=t,
                                shares=p.shares, px=px, kind="sell",
                                gross=gross, fee=fee))

    # ---------- 买入逻辑 ----------

    def _do_buys(self, t, recommendations, prices, tradeable):
        buys = []

        # 第一段（仅 M1r）：顺延所有"已持有且今日被推荐"的仓位。
        # 独立于买入预算与满仓状态，先于第二段完成（不受推荐位次影响）。
        if self.mode == "M1r":
            for j in recommendations:
                for p in self.positions:
                    if p.j == j:
                        p.sell_by = t + self.H

        # 第二段：按预算买入
        budget = self.slot_budget
        for j in recommendations:
            existing = [p for p in self.positions if p.j == j]
            if existing:
                if self.mode == "M1r":
                    continue              # 第一段已顺延，不消耗预算
                if self.mode != "M2":
                    continue              # M1：已持有不动
                if len(existing) >= self.max_batches:
                    self.n_skipped_batches += 1
                    continue              # M2：已满批
            if len(self.positions) >= self.max_positions:
                self.n_skipped_full += 1
                continue
            if budget <= 0:
                self.n_skipped_budget += 1
                continue
            px, ok = self._px_ok(j, prices, tradeable)
            if not ok:
                self.n_skipped_untradeable += 1
                continue
            per = self._per_slot()
            shares = int(per / (px * (1 + FEE + self.slip))) // self.lot * self.lot
            cost = shares * px
            fee = self._buy_fee(cost, t)
            if cost + fee > self.cash or shares < self.lot:
                shares -= self.lot
                cost = shares * px
                fee = self._buy_fee(cost, t)
                if shares < self.lot or cost + fee > self.cash:
                    self.n_skipped_small += 1
                    continue
            pos = Position(j, t, shares, cost + fee, t + self.H)
            buys.append(pos)
            self.positions.append(pos)
            self.cash -= cost + fee
            self.trades.append(dict(j=j, buy_t=t, shares=shares, px=px,
                                    kind="buy", cost=cost + fee, fee=fee))
            budget -= 1
        return buys

    def _per_slot(self):
        """每批目标资金 = 初始资金 / 名额数（M2 第二批同额，不按剩余现金摊）。"""
        return self._initial_capital / self.max_positions

    # ---------- M0 实验性整批换仓（非基线等价） ----------

    def rebalance(self, t, targets, prices, tradeable):
        """整批换仓：先卖（卖不出的保留顺延），再买。**实验用途**：
        费用与顺延与 Engine2 一致，但无退市/分红/容量/候补名单语义，
        不得用于声称基线等价的场合（M0 基线走"不用本层"的原回测路径）。
        买入目标先过滤可交易性、截到 max_positions，再按剩余现金等分。"""
        self._require_capital()
        sells = self._sell_all(t, prices, tradeable)

        cands = []
        for j in targets:
            if len(cands) >= self.max_positions:
                self.n_skipped_full += 1
                continue
            px, ok = self._px_ok(j, prices, tradeable)
            if ok:
                cands.append((j, px))
            else:
                self.n_skipped_untradeable += 1

        buys = []
        per = self.cash / max(len(cands), 1)
        for j, px in cands:
            shares = int(per / (px * (1 + FEE + self.slip))) // self.lot * self.lot
            cost = shares * px
            fee = self._buy_fee(cost, t)
            if cost + fee > self.cash or shares < self.lot:
                shares -= self.lot
                cost = shares * px
                fee = self._buy_fee(cost, t)
                if shares < self.lot or cost + fee > self.cash:
                    self.n_skipped_small += 1
                    continue
            pos = Position(j, t, shares, cost + fee, t + self.H)
            buys.append(pos)
            self.positions.append(pos)
            self.cash -= cost + fee
            self.trades.append(dict(j=j, buy_t=t, shares=shares, px=px,
                                    kind="buy", cost=cost + fee, fee=fee))
        return sells, buys

    # ---------- 费用（复用 Engine2 日期费率） ----------

    def _fees(self, t, side):
        d = (self.dates[t]
             if self.dates is not None and t < len(self.dates)
             else _LATEST_REGIME_DATE)
        return fees_at(d, side)

    def _buy_fee(self, cost, t):
        _, trans = self._fees(t, "buy")
        return max(cost * FEE, COMM_MIN) + cost * trans + cost * self.slip

    def _sell_fee(self, gross, t):
        stamp, trans = self._fees(t, "sell")
        return (max(gross * FEE, COMM_MIN) + gross * stamp
                + gross * trans + gross * self.slip)

    def _px_ok(self, j, prices, tradeable=None):
        """返回 (px, 是否可交易)：价格有限且 >0，且（若提供）tradeable 为真。"""
        if j >= len(prices):
            return np.nan, False
        px = prices[j]
        if not np.isfinite(px) or px <= 0:
            return px, False
        if tradeable is not None and (j >= len(tradeable) or not tradeable[j]):
            return px, False
        return px, True

    # ---------- 初始化 ----------

    def set_capital(self, capital):
        self.cash = capital
        self._initial_capital = capital

    def _require_capital(self):
        if self._initial_capital is None:
            raise RuntimeError("set_capital() 未调用——仓位层没有初始资金")

    # ---------- 状态查询 ----------

    def hold_js(self):
        """当前持有的 stock index 集合（注意：是网格索引，不是股票代码）。"""
        return set(p.j for p in self.positions)

    def hold_batches(self, j):
        return len([p for p in self.positions if p.j == j])
