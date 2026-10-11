# -*- coding: utf-8 -*-
"""L4 回测引擎：分仓（A5）与定期调仓（REB）双模式 + SYSTEM_SPEC_V1 §3.5 交易规则。

执行规则（3.5，2026-10-06 补齐）：
- T+1（REB 有 buy_date 守卫；A5 持有≥5 日天然满足）；北交所不在宇宙；
- 涨跌停：**一字板（当日 high==low 且收于涨/跌停价）买不进、卖不出**；开盘即涨停但
  盘中开板（非一字）→ 按当日 high（=涨停价）成交的保守近似；跌停对称（按 low 成交）；
  传入 high/low 网格启用，缺省退化为"触及涨跌停即不成交"（旧行为，更保守）；
- 手数：主板 100 股整数倍；**科创板（68 开头）单笔 ≥200 股、1 股递增**；资金不足最小
  手数则不买；
- 成本：佣金（rate，**最低 5 元**——按 capital 归一化为 max(rate, 5/capital)）、印花税
  卖出 0.05%、**过户费 0.001% 双边**、滑点参数化；
- 成交价：竞价/开盘按开盘价；收盘按收盘价；盘中触发（阶段 4 分钟线）另行扩展。
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class CostSpec:
    commission: float = 0.00025
    stamp: float = 0.0005
    slippage: float = 0.002
    transfer_fee: float = 0.00001       # 过户费 0.001% 双边（SYSTEM_SPEC 3.5，2022-04 现行）
    commission_min: float = 5.0          # 最低佣金（元）；引擎按 capital 归一化

    @property
    def buy_cost(self):
        return self.commission + self.slippage + self.transfer_fee

    @property
    def sell_cost(self):
        return self.commission + self.stamp + self.slippage + self.transfer_fee

    def buy_fees_frac(self, capital=500000.0):
        """买入费用占成交额比例（最低佣金只替换佣金部分；过户费另计）。"""
        comm = max(self.commission,
                   (self.commission_min / capital) if capital > 0 else 0.0)
        return comm + self.transfer_fee

    def sell_fees_frac(self, capital=500000.0):
        comm = max(self.commission,
                   (self.commission_min / capital) if capital > 0 else 0.0)
        return comm + self.stamp + self.transfer_fee


def lot_rules(code: str):
    """手数规则：('star', 200, 1) 科创板 200 起 1 股递增；('main', 100, 100) 主板。"""
    return ("star", 200, 1) if str(code).startswith("68") else ("main", 100, 100)


def round_shares(raw: float, code: str) -> int:
    """按手数规则向下取整；不足最小手数 → 0。"""
    _, base, step = lot_rules(code)
    if raw < base:
        return 0
    return base + int((raw - base) // step) * step


def _affordable_shares(cash_frac, px, code, cost: CostSpec, capital=500000.0):
    """在归一化现金 cash_frac（占初始资金比例）下取最大可买**真实手数**。
    px 为真实价格；shares×px/capital 还原为归一化占用。"""
    raw = cash_frac * capital / (px * (1 + cost.buy_cost))
    sh = round_shares(raw, code)
    while sh > 0 and sh * px * (1 + cost.buy_cost) > cash_frac * capital + 1e-9:
        _, base, step = lot_rules(code)
        sh = 0 if sh - step < base else sh - step
    return sh


class StaggeredPortfolio:
    """分仓回测：每天 1/n_slots 资金买当日 top_n 只，持有 hold_days 晚。5 槽交错。

    capital：仅用于最低佣金归一化（默认 50 万，SYSTEM_SPEC 3.4/3.6 口径）。
    high/low 传入后启用一字板规则：一字涨停（limit_up 且 high==low）不买；开盘涨停
    非一字按 high（=涨停价）成交；跌停对称（卖按 low）。"""

    def __init__(self, n_slots=5, hold_days=5, top_n=5, cost=None, capital=500000.0,
                 open_limit_fill="at_limit"):
        """open_limit_fill：'at_limit'（默认，开盘涨停非一字按涨停价成交——须单独计数）
        或 'none'（R037 一.1 敏感性：全部视为未成交）。"""
        self.n_slots = n_slots
        self.hold_days = hold_days
        self.top_n = top_n
        self.cost = cost or CostSpec()
        self.capital = capital
        self.open_limit_fill = open_limit_fill

    def run(self, ohfq, score, traded, limit_up, limit_dn, dates=None, codes=None,
            high=None, low=None, close=None):
        """ohfq: (T,N) hfq 开盘价网格；score: (T,N) 因子得分（高=好）。
        traded/limit_up/limit_dn: (T,N) bool 网格；high/low: (T,N) 可选（启用一字板规则）；
        close: (T,N) 可选（R037 一.2：一字跌停顺延期间按收盘价计值）。
        codes: (N,) 股票码（手数规则用；缺省按主板）。"""
        T, N = ohfq.shape
        bc, sc = self.cost.buy_cost, self.cost.sell_cost
        codes = list(codes) if codes is not None else [f"00{i:04d}" for i in range(N)]
        cash = 1.0
        positions = []
        nav = np.full(T, np.nan)
        trades = []

        def buy_px(t, j):
            """→ (价格, fill_kind) 或 None=不可买。fill_kind：normal / open_limit
            （开盘涨停非一字按涨停价成交——R037 一.1：乐观于成交概率，须单独计数并做
            "全部视为未成交"的敏感性=open_limit_fill='none'）。"""
            if not np.isfinite(ohfq[t, j]):
                return None
            if limit_up[t, j]:
                if high is None or low is None:
                    return None                          # 旧行为：触及涨停不买
                if np.isfinite(high[t, j]) and np.isfinite(low[t, j]) and high[t, j] == low[t, j]:
                    return None                          # 一字板买不进
                if getattr(self, "open_limit_fill", "at_limit") == "none":
                    return None                          # 敏感性：视为未成交
                return high[t, j], "open_limit"
            return ohfq[t, j], "normal"

        def sell_px(t, j):
            """当日卖出价与可卖性：None=不可卖（顺延）。一字跌停卖不出；非一字按 low。"""
            if not np.isfinite(ohfq[t, j]) or not traded[t, j]:
                return None
            if limit_dn[t, j]:
                if high is None or low is None:
                    return None
                if np.isfinite(high[t, j]) and np.isfinite(low[t, j]) and high[t, j] == low[t, j]:
                    return None                          # 一字板卖不出
                return low[t, j]
            return ohfq[t, j]

        for t in range(T):
            # 卖出到期
            for p in [q for q in positions if q["sell_t"] == t]:
                positions.remove(p)
                j = p["j"]
                tt = px = None
                for t2 in range(t, min(t + 60, T)):
                    px = sell_px(t2, j)
                    if px is not None:
                        tt = t2
                        break
                if tt is None:
                    tt, px = t, p["px_in"]
                    ret = 0.0
                else:
                    ret = px / p["px_in"] - 1
                cash += p["shares"] * px * (1 - sc)
                trades.append((t, tt, j, ret, ret - bc - sc, p.get("fill_kind", "normal")))
            # 开新仓（一字板从候选中剔除；开盘涨停非一字可按涨停价买入）
            if t + 1 < T:
                sc_t = score[t].copy()
                sc_t[~traded[t + 1]] = np.nan
                if high is not None and low is not None:
                    one_word = limit_up[t + 1] & (high[t + 1] == low[t + 1])
                    sc_t[one_word] = np.nan
                else:
                    sc_t[limit_up[t + 1]] = np.nan      # 旧行为：触及涨停不入候选
                top = [int(j) for j in np.argsort(-np.where(np.isfinite(sc_t), sc_t, -np.inf))[:self.top_n]
                       if np.isfinite(sc_t[j])]
                mv = sum(p["shares"] * (ohfq[t, p["j"]] if np.isfinite(ohfq[t, p["j"]]) else p["px_in"])
                         for p in positions)
                alloc = min((cash + mv) / self.n_slots, cash)
                per = alloc / max(len(top), 1)
                for j in top:
                    bp = buy_px(t + 1, j)
                    if bp is None or per <= 0:
                        continue
                    px, fill_kind = bp
                    sh = _affordable_shares(per, px, codes[j], self.cost, self.capital)
                    if sh <= 0:
                        continue                          # 资金不足最小手数 → 不买（3.5）
                    cash -= sh * px * (1 + bc) / self.capital   # 归一化记账
                    positions.append(dict(j=j, shares=sh / self.capital, px_in=px,
                                         buy_t=t, sell_t=t + self.hold_days + 1,
                                         fill_kind=fill_kind))
            # NAV（R037 一.2：一字跌停顺延期间的持仓按**收盘价**计值，回撤如实反映）
            mv = 0.0
            for p in positions:
                in_carry = p["sell_t"] <= t              # 到期未卖出（顺延中）
                if in_carry and close is not None and np.isfinite(close[t, p["j"]]):
                    px_now = close[t, p["j"]]
                else:
                    px_now = ohfq[t, p["j"]] if np.isfinite(ohfq[t, p["j"]]) else p["px_in"]
                mv += p["shares"] * px_now
            nav[t] = cash + mv
        r = nav / np.roll(nav, 1) - 1
        r[0] = np.nan
        tr_df = pd.DataFrame(trades, columns=["buy_t", "sell_t", "j", "gross", "net", "fill_kind"])
        return r, nav, tr_df


class RebalancePortfolio:
    """定期调仓回测：每 every 日全仓调仓，top_n 只，只交易差额。
    capital 用于最低佣金归一化；high/low 启用一字板规则（同 StaggeredPortfolio）。"""

    def __init__(self, every=3, top_n=20, cost=None, weight="score_minus_half",
                 diff_hold_ratio=1e-4, capital=500000.0):
        self.every = every
        self.top_n = top_n
        self.cost = cost or CostSpec()
        self.weight = weight
        self.diff_hold_ratio = diff_hold_ratio
        self.capital = capital

    def run(self, ohfq, score, traded, limit_up, limit_dn, dates=None, codes=None,
            high=None, low=None):
        T, N = ohfq.shape
        bc, sc = self.cost.buy_cost, self.cost.sell_cost
        codes = list(codes) if codes is not None else [f"00{i:04d}" for i in range(N)]

        def one_word_up(t, j):
            if high is None or low is None:
                return limit_up[t, j]
            return bool(limit_up[t, j] and np.isfinite(high[t, j]) and
                        np.isfinite(low[t, j]) and high[t, j] == low[t, j])

        def buy_px(t, j):
            if not np.isfinite(ohfq[t, j]):
                return None
            if limit_up[t, j]:
                if high is None or low is None:
                    return None
                if one_word_up(t, j):
                    return None
                return high[t, j]
            return ohfq[t, j]

        def sell_px(t, j):
            if not np.isfinite(ohfq[t, j]) or not traded[t, j]:
                return None
            if limit_dn[t, j]:
                if high is None or low is None:
                    return None
                if np.isfinite(high[t, j]) and np.isfinite(low[t, j]) and high[t, j] == low[t, j]:
                    return None
                return low[t, j]
            return ohfq[t, j]

        out_phases = []
        for ph in range(self.every):
            cash = 1.0
            pos = {}
            px_in = {}
            buy_date = {}
            series = []
            for t in range(ph, T, self.every):
                t1 = min(t + 1, T - 1)
                cand = np.array([])
                if np.isfinite(score[t]).any():
                    s = score[t].copy()
                    s[~traded[t1]] = np.nan
                    for j in range(N):                     # 一字板不入候选（有 high/low 时放行非一字）
                        if np.isfinite(s[j]) and one_word_up(t1, j):
                            s[j] = np.nan
                        elif np.isfinite(s[j]) and limit_up[t1, j] and high is None:
                            s[j] = np.nan
                    cand = np.flatnonzero(np.isfinite(s))
                tgt = {}
                if cand.size >= 300:
                    top = cand[np.argsort(-s[cand])][:self.top_n]
                    if self.weight == "score_minus_half":
                        ws = np.maximum(1e-6, s[top] - 0.5)
                        ws = ws / ws.sum()
                    else:
                        ws = np.full(len(top), 1.0 / len(top))
                    tgt = {int(j): w for j, w in zip(top, ws)}
                for j in list(pos):
                    if j in tgt or buy_date.get(j) == t:
                        continue                           # T+1：当日买入次日才可卖
                    px = sell_px(t1, j)
                    if px is None:
                        continue                           # 一字跌停/停牌 → 顺延
                    cash += pos[j] * px * (1 - sc)
                    del pos[j]
                eq_mid = cash + sum(pos[j] * (ohfq[t1, j] if np.isfinite(ohfq[t1, j]) else px_in[j])
                                    for j in pos)
                for j, w in tgt.items():
                    px = buy_px(t1, j)
                    if px is None:
                        continue
                    diff = eq_mid * w - pos.get(j, 0.0) * px
                    if abs(diff) < eq_mid * self.diff_hold_ratio:
                        continue
                    if diff > 0:
                        afford = min(diff, cash)
                        if afford <= 0:
                            continue
                        cash -= afford
                        pos[j] = pos.get(j, 0.0) + afford / (px * (1 + bc))
                        px_in[j] = px
                        buy_date[j] = t
                    else:
                        if buy_date.get(j) == t:
                            continue
                        sell_val = min(-diff, pos.get(j, 0.0) * px)
                        cash += sell_val * (1 - sc)
                        pos[j] -= sell_val / px
                        if pos[j] <= 1e-12:
                            del pos[j]
                t2n = min(t + self.every + 1, T - 1)
                mv = sum(pos[j] * (ohfq[t2n, j] if np.isfinite(ohfq[t2n, j]) else px_in.get(j, 1.0))
                         for j in pos)
                series.append((mv + cash, dates[t2n] if dates is not None else str(t2n)))
            navs = np.array([v for v, _ in series])
            dts = [d for _, d in series]
            if len(navs) > 1:
                out_phases.append((navs[1:] / navs[:-1] - 1, dts[1:]))
        return out_phases
