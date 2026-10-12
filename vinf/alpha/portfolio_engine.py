# -*- coding: utf-8 -*-
"""R2：组合与执行层的研究引擎——在 Engine2 上加可控变量（只做研究回放，不改 vinf/bt/engine2.py，不碰生产）。

可控变量（PortfolioConfig），全部取默认值时直接调用 Engine2.run，结果与 Engine2 逐日相同（有测试）：
- H、K：调仓周期、持股数（run 的参数）；
- weighting：equal（等权，默认）/ score（按分数排名线性加权）/ inv_vol（按过去 60 日波动率倒数加权）；
- buffer：换手缓冲区（≥ 1）。调仓时，已持有、且仍在当日候选排名前 ceil(K × buffer) 的股票继续持有，
  只卖出掉出缓冲区的、只买入补足 K 只；buffer = 1 时与全换仓相同；
- gap_skip：竞价跳过条件。执行日开盘价 ≥ 前收 × (1 + gap_skip) 的候选不买（在 Engine2 的开盘涨停跳过之外）。
  前收用执行日的 daily.pre_close（交易所给的除权后前收盘价，base["pre_close"]，PITGrids.pre_close；D-R2-5 裁定），
  不用未复权收盘价（除权日会误判）；设了 gap_skip 而 base 里没有 pre_close 直接报错；
- take_profit / stop_loss：持有期内按收盘价相对买入价判断，触发后下一个交易日开盘卖出（t 日收盘判断、t+1 开盘成交）；
- avoid_key：事件回避层，base 里一个 (T, N) 布尔网格（例如 E8 解禁、E13 大宗折价的标记）。决策日被标记的股票不入选；
  avoid_exit=True 时，已持有的股票被标记后下一个交易日开盘卖出；
- regime_key：按市场状态调仓位，base 里一个长度 T 的 [0, 1] 序列（决策日的目标仓位比例），调仓时只投入
  净值 × 比例；regime_exposure() 给了一个事先写定的例子（等权市场指数在 60 日均线下方时仓位 50%）；
- 股票池门槛：ExecConfig 的 risk_px_min（收盘价下限）、risk_mv_min_wan（总市值下限）。
所有判断只用决策日（含）以前的数据；成交都在决策日的下一个交易日开盘（与 Engine2 相同）。
"""
import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from vinf.bt.engine2 import Engine2, ExecConfig

WEIGHTINGS = ("equal", "score", "inv_vol")
VOL_WINDOW = 60


@dataclass(frozen=True)
class PortfolioConfig:
    weighting: str = "equal"
    buffer: float = 1.0
    gap_skip: float = None
    take_profit: float = None
    stop_loss: float = None
    avoid_key: str = None
    avoid_exit: bool = False
    regime_key: str = None

    def __post_init__(self):
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting 只能是 {WEIGHTINGS}")
        if not self.buffer >= 1.0:
            raise ValueError("buffer 必须 ≥ 1")
        for k in ("gap_skip", "take_profit", "stop_loss"):
            v = getattr(self, k)
            if v is not None and not v > 0:
                raise ValueError(f"{k} 必须为正数或 None")

    def is_default(self):
        return self == PortfolioConfig()

    def as_dict(self):
        return asdict(self)


def regime_exposure(base, ma=60, low=0.5):
    """事先写定的市场状态示例：等权市场指数（全体有行情股票后复权收益的截面均值累乘）收盘在 ma 日均线下方时，
    目标仓位 = low，否则 1。只用当天及以前的数据。"""
    c = np.asarray(base["chfq"], float)
    r = np.full(c.shape[0], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dr = c[1:] / c[:-1] - 1
    with np.errstate(invalid="ignore"):
        m = np.nanmean(np.where(np.isfinite(dr), dr, np.nan), axis=1) if dr.size else np.array([])
    r[1:] = np.nan_to_num(m)
    idx = np.cumprod(1 + r)
    ma_s = pd.Series(idx).rolling(ma, min_periods=ma).mean().to_numpy()
    return np.where(np.isfinite(ma_s) & (idx < ma_s), low, 1.0)


class PortfolioEngine(Engine2):
    """Engine2 + 组合与执行层的可控变量。plan_day / _sell_one / _buy_one / nav_at / 分红 / 退市处理都沿用 Engine2。"""

    def __init__(self, base, cfg: ExecConfig = None, pcfg: PortfolioConfig = None):
        super().__init__(base, cfg or ExecConfig())
        self.pcfg = pcfg or PortfolioConfig()
        for k in (self.pcfg.avoid_key, self.pcfg.regime_key):
            if k is not None and k not in base:
                raise KeyError(f"base 里没有 {k}")
        if self.pcfg.gap_skip is not None and "pre_close" not in base:
            raise KeyError("gap_skip 需要 base['pre_close']（daily.pre_close，PITGrids.pre_close；D-R2-5）")

    def reset(self):
        super().reset()
        self.rebalances = []                       # 每次调仓：决策日、保留数、买入数、卖出数

    # ---------- 决策 ----------
    def _scores_for_plan(self, score, t):
        sc = np.array(score[: t + 1], dtype=float, copy=True)
        if self.pcfg.avoid_key is not None:
            sc[t, np.asarray(self.b[self.pcfg.avoid_key][t], bool)] = np.nan
        return sc

    def _weights(self, js, score_row, dec):
        n = len(js)
        if n == 0:
            return np.array([])
        w = self.pcfg.weighting
        if w == "equal":
            return np.full(n, 1.0 / n)
        if w == "score":
            raw = np.arange(n, 0, -1, dtype=float)          # 按排名线性：第 1 名 n，最后一名 1
            return raw / raw.sum()
        c = np.asarray(self.b["chfq"], float)
        lo = max(0, dec - VOL_WINDOW)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = c[lo + 1: dec + 1, js] / c[lo: dec, js] - 1
            vol = np.nanstd(np.where(np.isfinite(r), r, np.nan), axis=0) if len(r) > 1 else np.full(n, np.nan)
        inv = np.where(np.isfinite(vol) & (vol > 0), 1.0 / np.where(vol > 0, vol, 1.0), np.nan)
        inv = np.where(np.isfinite(inv), inv, np.nanmedian(inv) if np.isfinite(inv).any() else 1.0)
        return inv / inv.sum()

    # ---------- 执行 ----------
    def _sell_or_defer(self, p, t):
        if self._sell_one(p, t) is None:
            p["defer"], p["defer_from"] = True, t + 1
        else:
            self.positions.remove(p)

    def _rebalance(self, cands, score_row, dec, K):
        b, cfg, pc = self.b, self.cfg, self.pcfg
        ex = dec + 1
        keep_n = math.ceil(K * pc.buffer) if pc.buffer > 1 else 0
        zone = set(cands[:keep_n])
        kept, sold = [], 0
        for p in list(self.positions):
            if p["j"] in zone and not p.get("defer") and len(kept) < K:
                kept.append(p)
            else:
                self._sell_or_defer(p, ex)
                sold += 1
        held = {p["j"] for p in self.positions}
        slots = K - len(kept)
        buys = []
        for j in cands:
            if len(buys) >= slots:
                break
            if j in held or not b["traded"][ex, j] or b["delist"][ex, j]:
                continue
            if (b["limit_up_open"] if cfg.fix_limit_open else b["one_word_up"])[ex, j]:
                continue
            if pc.gap_skip is not None:
                prev = b["pre_close"][ex, j]                 # 执行日的除权后前收（D-R2-5）
                if np.isfinite(prev) and b["raw_open"][ex, j] >= prev * (1 + pc.gap_skip):
                    continue
            buys.append(j)
        nav = self.nav_at(dec)
        target = nav * (float(np.asarray(b[pc.regime_key])[dec]) if pc.regime_key else 1.0)
        kept_val = sum(p["shares"] * (self._px_close(dec, p["j"]) if np.isfinite(self._px_close(dec, p["j"]))
                                      else p["px_in"]) for p in self.positions)
        budget = max(0.0, min(self.cash, target - kept_val))
        if buys:
            w = self._weights(buys, score_row, dec)
            before = len(self.positions)
            for j, wj in zip(buys, w):
                self._buy_one(j, dec, budget * wj)
            bought = len(self.positions) - before
        else:
            bought = 0
        self.rebalances.append(dict(dec=dec, kept=len(kept), bought=bought, sold=sold))

    def _schedule_exits(self, t):
        b, pc = self.b, self.pcfg
        for p in self.positions:
            if p.get("defer") or p.get("exit_at") is not None:
                continue
            px = self._px_close(t, p["j"])
            hit = False
            if np.isfinite(px) and p["px_in"] > 0:
                r = px / p["px_in"] - 1
                hit = (pc.take_profit is not None and r >= pc.take_profit) or \
                      (pc.stop_loss is not None and r <= -pc.stop_loss)
            if pc.avoid_key is not None and pc.avoid_exit and bool(b[pc.avoid_key][t, p["j"]]):
                hit = True
            if hit:
                p["exit_at"] = t + 1

    def run(self, score, H, K, pool, start_offset=0):
        if self.pcfg.is_default():
            return super().run(score, H, K, pool, start_offset=start_offset)
        if self.cfg.sell_on_decision or self.cfg.legacy_t1_filter:
            raise ValueError("组合研究引擎只支持默认执行口径（t+1 开盘先卖后买、候补名单）")
        b = self.b
        T = b["T"]
        self.reset()
        plans = {}
        nav = np.full(T, np.nan)
        reb = set(range(start_offset, T - 1, H))
        for t in range(T):
            self._dividends_at(t)
            self._close_delisted(t)
            for p in list(self.positions):          # 顺延仓、止盈止损、回避层：当天开盘卖出
                due = (p.get("defer") and t >= p.get("defer_from", 0)) or p.get("exit_at") == t
                if due:
                    p.pop("exit_at", None)
                    if self._sell_one(p, t) is not None:
                        self.positions.remove(p)
                    else:
                        p["defer"], p["defer_from"] = True, t + 1
            if (t - 1) in reb:
                cands, row = plans.get(t - 1, ([], None))
                self._rebalance(cands, row, t - 1, K)
            if t in reb:
                sc = self._scores_for_plan(score, t)
                plans[t] = (self.plan_day(sc, t, K, pool), sc[t])
            nav[t] = self.nav_at(t)
            if t < T - 1:
                self._schedule_exits(t)
        r = nav / np.roll(nav, 1) - 1
        r[0] = nav[0] / self.cfg.capital - 1
        return r, nav, self.trades


def metrics(nav, capital, rebalances=None, K=None, start=0, end=None):
    """净值区间 [start, end) 的年化收益、年化夏普、最大回撤、平均换手（每次调仓买入数 / K）。"""
    v = np.asarray(nav, float)[start:end]
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return {"ann_return": np.nan, "sharpe": np.nan, "max_dd": np.nan, "turnover": np.nan, "days": len(v)}
    r = v[1:] / v[:-1] - 1
    sd = np.std(r, ddof=1)
    out = {"ann_return": float((v[-1] / v[0]) ** (243 / max(len(r), 1)) - 1),
           "sharpe": float(np.mean(r) / sd * np.sqrt(243)) if sd > 0 else np.nan,
           "max_dd": float(np.min(v / np.maximum.accumulate(v) - 1)), "days": int(len(v))}
    if rebalances and K:
        rb = [x for x in rebalances if start <= x["dec"] < (end if end is not None else 10 ** 9)]
        out["turnover"] = float(np.mean([x["bought"] / K for x in rb])) if rb else np.nan
    return out
