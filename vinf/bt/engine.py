# -*- coding: utf-8 -*-
"""统一回测引擎（ZCODE_BRIEF_BT §二）：比例/账户双模式，同一事件循环。

共用涨跌停/停牌/退市/ST 判定代码。账户模式在比例模式基础上增加：
整手、科创板 200 股起、最低佣金 5 元、过户费、容量 1% 限制、余额不足一手不买。
"""
import sys, os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import numpy as np
import pandas as pd

from research_engine import (load_base, load_score, stats, IS_END,
                             FEE, STAMP)
from .strategy import StrategyConfig

TRANSFER = 0.00001
COMM_MIN = 5.0


def _lot(code):
    return 200 if str(code).startswith("68") else 100


def _lot_step(code):
    return 1 if str(code).startswith("68") else 100


def run(cfg: StrategyConfig, base, score, *, mode="fractional", capital=None,
        start=None, end=None, slip=0.001,
        capacity_pct=0.01, use_lot=True, use_comm_min=True):
    """统一回测。mode='fractional'（比例，研究用）或 'account'（账户，模拟盘用）。
    capital: 账户模式的真实资金（如 300000 或 500000）。
    capacity_pct: 单笔占当日成交额上限（0=关闭容量限制）——归因测试用。
    use_lot: 是否整手取整（False=允许零股）——归因测试用。
    use_comm_min: 是否最低佣金 5 元（False=纯费率）——归因测试用。
    返回 dict(daily_ret, nav, trades, hold_stats, capacity_stats)。"""
    T, N = base["T"], base["N"]
    dates = base["dates"]
    ohfq, chfq = base["ohfq"], base["chfq"]
    dn_h = base["dn_h"]
    one_word_up, one_word_dn = base["one_word_up"], base["one_word_dn"]
    traded, delist, st = base["traded"], base["delist"], base["st"]
    codes = list(base["codes"])
    close_lu = base["close_lu"]

    bc = FEE + slip
    scc = FEE + STAMP + slip

    # 策略过滤
    sc = score.copy()
    if cfg.st_policy == "exclude":
        sc[st] = np.nan
    if cfg.exclude_star:
        star_j = [j for j, c in enumerate(codes) if str(c).startswith("68")]
        sc[:, star_j] = np.nan

    # Regime 过滤（可选）
    regime_ok = None
    if cfg.regime_filter is not None:
        from vinf.strategies.regime5 import labels as regime_labels_fn
        idx_close = pd.read_sql_query(
            "SELECT trade_date, close FROM index_daily WHERE ts_code='399001.SZ' ORDER BY trade_date",
            _get_relay_con())
        idx_close["close"] = pd.to_numeric(idx_close.close, errors="coerce")
        labs = regime_labels_fn(pd.Series(
            idx_close.close.tolist(), index=[str(x) for x in idx_close.trade_date]))
        regime_ok = np.array([labs.get(d, "") in cfg.regime_filter for d in dates])

    n_slots = cfg.n_buy * cfg.hold_nights
    cash = float(capital) if mode == "account" else 1.0
    positions = []
    cap_stats = {"n_capped": 0, "fill_ratios": [], "total_planned": 0.0, "total_actual": 0.0}
    nav = np.full(T, np.nan)
    trades = []
    hold_stats = np.zeros(T, int)

    def try_sell(p, t):
        j = p["j"]
        if delist[t, j] or not traded[t, j] or not np.isfinite(ohfq[t, j]):
            return None
        if one_word_dn[t, j]:
            return None
        if np.isfinite(dn_h[t, j]) and dn_h[t, j] > 0 and ohfq[t, j] <= dn_h[t, j] * 1.0001:
            return dn_h[t, j], "limit_dn_open_fill"
        return ohfq[t, j], "normal"

    def _mk_trade(p, t_sell, code, ret, kind):
        fee_buy = p.get("fee_buy", 0)
        fee_sell = p["shares"] * p.get("px_out", p["px_in"]) * (FEE + STAMP + TRANSFER + slip)
        return {"code": code, "buy_t": p["buy_t"], "sell_t": t_sell,
                "shares": p.get("shares", 0),
                "ret": ret, "net": ret - (fee_buy + fee_sell) / max(p.get("cost", 1), 1e-9),
                "kind": kind, "residual_ret": None}

    for t in range(T):
        # 到期卖出
        for p in [q for q in positions if q.get("sell_t") == t]:
            j = p["j"]
            if cfg.exit_rule in ("E2", "E3") and t > 0 and close_lu[t - 1, j]:
                p["sell_t"] = t + 1
                continue
            got = try_sell(p, t)
            if got is not None:
                px, kind = got
                positions.remove(p)
                if mode == "account":
                    gross = p["shares"] * px
                    fee = max(gross * FEE, COMM_MIN) + gross * STAMP + gross * TRANSFER + gross * slip
                    cash += gross - fee
                    ret = (gross - fee - p["cost"]) / max(p["cost"], 1e-9)
                    trades.append({"code": codes[j], "buy_t": p["buy_t"], "sell_t": t,
                                   "shares": p["shares"], "ret": ret,
                                   "net": ret, "kind": kind, "residual_ret": None})
                else:
                    cash += p["shares"] * px * (1 - scc)
                    trades.append({"code": codes[j], "buy_t": p["buy_t"], "sell_t": t,
                                   "shares": 0, "ret": px / p["px_in"] - 1,
                                   "net": px / p["px_in"] - 1 - bc - scc,
                                   "kind": kind, "residual_ret": None})
                continue
            p["sell_t"] = t + 1
            if t - p["orig_sell"] >= 60:
                positions.remove(p)
                dl = base["dl_map"].get(codes[j], "")
                if delist[t, j] or (dl and dl <= dates[t]):
                    trades.append({"code": codes[j], "buy_t": p["buy_t"], "sell_t": t,
                                   "shares": p.get("shares", 0), "ret": -1.0, "net": -1.0,
                                   "kind": "delist_zero", "residual_ret": None})
                else:
                    last = p["px_in"]
                    for t2 in range(t - 1, max(t - 61, -1), -1):
                        if np.isfinite(chfq[t2, j]):
                            last = chfq[t2, j]
                            break
                    cash += p.get("shares", last / p["px_in"]) * last
                    trades.append({"code": codes[j], "buy_t": p["buy_t"], "sell_t": t,
                                   "shares": p.get("shares", 0),
                                   "ret": last / p["px_in"] - 1,
                                   "net": last / p["px_in"] - 1,
                                   "kind": "long_suspend", "residual_ret": None})

        # 买入
        if t + 1 < T:
            if regime_ok is None or regime_ok[t]:
                sc_t = sc[t].copy()
                sc_t[~traded[t + 1]] = np.nan
                sc_t[one_word_up[t + 1]] = np.nan
                sc_t[delist[t + 1]] = np.nan
                top = [int(j) for j in np.argsort(
                    -np.where(np.isfinite(sc_t), sc_t, -np.inf))[:cfg.n_buy]
                    if np.isfinite(sc_t[j])]
                mv = sum(p["shares"] * (ohfq[t, p["j"]]
                         if np.isfinite(ohfq[t, p["j"]]) else p["px_in"]) for p in positions)
                eq = cash + mv

                for j in top:
                    px = ohfq[t + 1, j]
                    if not np.isfinite(px):
                        continue
                    if mode == "account":
                        tgt_amt = eq / max(n_slots, 1)
                        # 容量限制（capacity_pct=0 → 关闭）
                        cap_shares = int(1e18)
                        if capacity_pct > 0:
                            # 用前一日成交额估算容量
                            prev_amt = base.get("amount_grid", None)
                            if prev_amt is not None and np.isfinite(prev_amt[t, j]):
                                cap_val = prev_amt[t, j] * capacity_pct
                                cap_shares = int(cap_val / px)
                            else:
                                cap_shares = int(1e18)
                        raw_shares = int(tgt_amt / (px * (1 + bc)))
                        if not use_lot:
                            shares = min(raw_shares, cap_shares)
                            lot_min = 1
                            step = 1
                        else:
                            lot = _lot(codes[j])
                            step = _lot_step(codes[j])
                            shares = (lot if raw_shares < lot else
                                      lot + ((raw_shares - lot) // step) * step)
                            shares = min(shares, cap_shares)
                            lot_min = lot
                        # 容量受限统计
                        planned_shares = raw_shares if use_lot else raw_shares
                        if shares < planned_shares:
                            cap_stats["n_capped"] += 1
                            cap_stats["fill_ratios"].append(shares / max(planned_shares, 1))
                        if shares < lot_min:
                            trades.append({"code": codes[j], "buy_t": t, "sell_t": t,
                                           "shares": 0, "ret": 0, "net": 0,
                                           "kind": ("capacity_capped" if cap_shares < lot_min
                                                    else "insufficient_funds"),
                                           "planned": tgt_amt, "actual": 0,
                                           "residual_ret": None})
                            continue
                        cost = shares * px
                        comm = max(cost * FEE, COMM_MIN) if use_comm_min else cost * FEE
                        fee = comm + cost * TRANSFER + cost * slip
                        total = cost + fee
                        if total > cash:
                            if use_lot:
                                shares -= step
                                if shares < lot_min:
                                    continue
                            else:
                                shares = int(cash / (px * (1 + bc)))
                                if shares < 1:
                                    continue
                            cost = shares * px
                            comm = max(cost * FEE, COMM_MIN) if use_comm_min else cost * FEE
                            fee = comm + cost * TRANSFER + cost * slip
                            total = cost + fee
                            if total > cash:
                                continue
                        cash -= total
                        cap_stats["total_planned"] += tgt_amt
                        cap_stats["total_actual"] += cost
                        positions.append(dict(j=j, shares=shares, px_in=px, cost=total,
                                              buy_t=t, sell_t=t + 1 + cfg.hold_nights,
                                              orig_sell=t + 1 + cfg.hold_nights))
                        trades.append({"code": codes[j], "buy_t": t, "sell_t": -1,
                                       "shares": shares, "ret": 0, "net": 0,
                                       "kind": "buy", "planned": tgt_amt, "actual": cost,
                                       "residual_ret": None})
                    else:
                        per = min(eq / max(n_slots, 1), cash / max(len(top), 1))
                        if per <= 0:
                            continue
                        sh = per / (px * (1 + bc))
                        cash -= per
                        positions.append(dict(j=j, shares=sh, px_in=px,
                                              buy_t=t, sell_t=t + 1 + cfg.hold_nights,
                                              orig_sell=t + 1 + cfg.hold_nights))

        mv = sum(p["shares"] * (p["px_in"] if p.get("buy_t") == t
                                else (ohfq[t, p["j"]] if np.isfinite(ohfq[t, p["j"]])
                                      else p["px_in"])) for p in positions)
        nav[t] = cash + mv
        hold_stats[t] = len(positions)

    r = nav / np.roll(nav, 1) - 1
    r[0] = np.nan
    # 修正第一天 nav
    if T > 0:
        nav0 = float(capital) if mode == "account" else 1.0
        r[0] = nav[0] / nav0 - 1

    cap_stats["avg_fill_ratio"] = (float(np.mean(cap_stats["fill_ratios"]))
                                  if cap_stats["fill_ratios"] else 1.0)
    cap_stats["idle_ratio"] = (1.0 - cap_stats["total_actual"] /
                               max(cap_stats["total_planned"], 1e-9)
                               if cap_stats["total_planned"] > 0 else 0.0)
    return dict(daily_ret=r, nav=nav, trades=trades,
                hold_stats=hold_stats, dates=dates, mode=mode, capital=capital,
                capacity_stats=cap_stats)


_relay_con = None
def _get_relay_con():
    global _relay_con
    if _relay_con is None:
        from vinf.data.core import connect_ro
        _relay_con = connect_ro()
    return _relay_con
