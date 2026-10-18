# -*- coding: utf-8 -*-
"""研究通用引擎（ZCODE_BRIEF_20261006 通用规则的代码化）。

统一口径：含退市股三表池、stk_limit 实际价、一字买不进/卖不出顺延≤60 日、
开盘跌停乐观/保守双边界、退市归零+残值、滑点 0/5/10、st_policy=exclude（PIT）、
卖出 E0、IS≤20251231（OOS 封存）。每配置报告同时持股 max/avg，>10 标"仅参考"。
被 st_study_v2 与任务 1-4 复用。
"""
import sys, os, time
sys.path.insert(0, r"D:\stockdb\vinf_factors")

import numpy as np
import pandas as pd

from vinf.data.core import connect_ro, stock_list, to_suffix
from vinf.factors.rebuild import FACT7
from vinf.strategies.a1016_port import scores_from_grid

FEE = 0.00025
STAMP = 0.0005
SLIPS = [0.0, 0.0005, 0.001]
IS_END = "20251231"


def load_base(con, start="20200102", end=None, *, seal_study=None,
              seal_purpose=None, family=None):
    """含退市三表池 → 网格（与 st_study_v2 相同）。

    S10（REVIEW_100 R4 重做）：family 必须显式传入。
    - "A1016"（含 A1016_* 变体）→ 沿用现行规则（读到 20251231）
    - 其他任何 family → 默认截到 SEAL3_TO=20231229
    - 要读 2024-2025 须 guard_range 注册 purpose="holdout_2425"
    """
    # REVIEW_092 §4.1：日期非法（空/非 8 位）直接拒绝
    for _x in (start, end):
        if _x is not None and not (len(str(_x)) == 8 and str(_x).isdigit()):
            raise ValueError(f"load_base 日期非法: {_x!r}（须 YYYYMMDD；"
                             f"REVIEW_092 §4.1）")
    # S10 R5（REVIEW_101 一）：生产判定改用调用栈绝对路径（不按参数）
    from vinf.research.protocol import is_production_caller
    _is_prod = is_production_caller()
    if family is None and not _is_prod:
        raise ValueError(
            "load_base 需要显式传 family 参数（S10 R5）。\n"
            "  family='A1016' → 沿用现行规则（读到 20251231）\n"
            "  family='<新研究名>' → 截到 20231229（holdout 切分）\n"
            "  读 2024-2025 须 guard_range 注册 purpose='holdout_2425'\n"
            "  生产通道（按调用栈路径判定）不受此限制")
    _is_a1016 = family is not None and (
        family == "A1016" or family.startswith("A1016_"))
    from vinf.research.protocol import ONESHOT_PURPOSE as _ONESHOT
    _is_oneshot = seal_purpose == _ONESHOT
    if _is_oneshot:
        # 2026 年一次性检验（[守卫] PR，审查方 10-18 12:55）：只走 oneshot_2026 守卫（计一次使用），
        # 不经过 holdout_2425 / sealed_2026_read；A1016 和生产路径不会传这个 purpose
        from vinf.research.protocol import check_oneshot_2026_access
        check_oneshot_2026_access(str(family), str(start), str(end or ""))
    elif not _is_a1016 and not _is_prod:
        from vinf.research.protocol import SEAL3_TO as _S3
        from vinf.research.protocol import check_holdout_access
        _e = str(end or "20251231")
        if _e > _S3:
            check_holdout_access(str(family))
    """含退市三表池 → 网格（与 st_study_v2 相同）。

    REVIEW_081 一.4：默认日期下限 20200102。要读更早的数据（封存段 2015–2019），
    必须先在 unseal_registry 登记并把 start 传到更早——否则 ValueError。

    审计修复（2026-10-10 用户批准）：守卫键名跟随调用方传入的
    seal_study / seal_purpose，不再用内部硬编码的 "load_base_caller" /
    "sealed_1619_backtest"。这样调用方只需注册一对键名，不会因为
    嵌套守卫的键名不一致而被误拦。不传时沿用旧键名（向后兼容）。
    审计要求不变：无论键名如何，guard_range 仍然查 unseal_registry，
    未登记的读取仍然被拦截。
    """
    from vinf.research.protocol import guard_range
    if str(start) < "20200102":
        # 封存段守卫：审计链 = 调用方的 seal_study/seal_purpose
        guard_range(str(start), str(end or "20251231"),
                    unseal=True,
                    purpose=seal_purpose or "sealed_1619_backtest",
                    study=seal_study or "load_base_caller")
    sl = stock_list(con)
    sl = sl[~sl.ts_code.astype(str).str.endswith(".BJ")]
    codes = sorted(sl.bare.tolist())
    suf = [to_suffix(c) for c in codes]
    ph = ",".join("?" * len(suf))
    _end = str(end or "20251231")   # 修复（ai_review 20261010）：默认截到封存线。
    if _end > "20251231" and not _is_oneshot:
        # 显式要读 2026+ 也必须过封存守卫（先在 unseal_registry 登记 purpose）
        # 审计修复（2026-10-10 REVIEW_090）：同样跟随调用方的 seal 键名
        guard_range(str(start), _end, unseal=True,
                    purpose=seal_purpose or "sealed_2026_read",
                    study=seal_study or "load_base_caller")
    daily = pd.read_sql_query(
        f"SELECT ts_code, trade_date, open, close, high, low FROM daily "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [str(start), _end])
    stk = pd.read_sql_query(
        f"SELECT ts_code, trade_date, up_limit, down_limit FROM stk_limit "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [str(start), _end])
    adj = pd.read_sql_query(
        f"SELECT ts_code, trade_date, adj_factor FROM adj_factor "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [str(start), _end])
    for c in ("open", "close", "high", "low"):
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    stk["up_limit"] = pd.to_numeric(stk.up_limit, errors="coerce")
    stk["down_limit"] = pd.to_numeric(stk.down_limit, errors="coerce")
    adj["adj_factor"] = pd.to_numeric(adj.adj_factor, errors="coerce")
    daily["code"] = daily.ts_code.str[:6]
    stk["code"] = stk.ts_code.str[:6]
    adj["code"] = adj.ts_code.str[:6]
    dates = sorted(str(x) for x in daily.trade_date.unique())
    di = {d: t for t, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(ci)

    def grid(df, col):
        g = np.full((T, N), np.nan)
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.code.map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)
        g[ii[m].astype(int), jj[m].astype(int)] = df[col].to_numpy()[m]
        return g

    o, c_, h, l = (grid(daily, x) for x in ("open", "close", "high", "low"))
    af = grid(adj, "adj_factor")
    up, dn = grid(stk, "up_limit"), grid(stk, "down_limit")
    af1 = np.where(np.isfinite(af), af, 1.0)
    one_word_dn = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(dn)
                   & (o == h) & (h == l) & (l == dn))
    limit_up_open = np.isfinite(o) & np.isfinite(up) & (o >= up)
    one_word_up = limit_up_open & (o == h) & (h == l)
    close_lu = np.isfinite(c_) & np.isfinite(up) & (c_ >= up)
    close_ld = np.isfinite(c_) & np.isfinite(dn) & (c_ <= dn)
    traded = np.isfinite(o) & np.isfinite(c_)
    delist = np.zeros((T, N), bool)
    dl_map = dict(zip(sl.bare, sl.delist_date.fillna("").astype(str)))
    for j, cc in enumerate(codes):
        dd = dl_map.get(cc, "")
        if dd and dd >= dates[0]:
            k = np.searchsorted(dates, dd, "left")
            if k < T:
                delist[k:, j] = True
    st = _st_grid(con, dates, codes, ci)
    s_pre = _s_prefix_grid(con, dates, codes, ci)
    return dict(dates=dates, T=T, N=N, codes=np.array(codes),
                ohfq=o * af1, chfq=c_ * af1, dn_h=dn * af1,
                one_word_up=one_word_up, one_word_dn=one_word_dn,
                close_lu=close_lu, close_ld=close_ld, traded=traded,
                delist=delist, dl_map=dl_map, st=st, s_prefix=s_pre,
                # REVIEW_092 §3.1：开盘触线（非一字）判定需要的原始价格网格
                limit_up_open=limit_up_open,
                open_le_dn=np.isfinite(o) & np.isfinite(dn) & (o <= dn))


def _st_grid(con, dates, codes, ci):
    T, N = len(dates), len(codes)
    st = np.zeros((T, N), bool)
    d_arr = np.array([int(d) for d in dates])
    for ts, nm, sd, ed in con.execute(
            "SELECT ts_code, name, start_date, end_date FROM namechange WHERE name LIKE '%ST%'"):
        bare = str(ts).split(".")[0]
        if bare not in ci:
            continue
        sd = str(sd or "")
        ed = "" if ed in (None, "") or str(ed).lower() in ("none", "nan") else str(ed)
        lo = np.searchsorted(d_arr, int(sd), "left")
        hi = np.searchsorted(d_arr, int(ed), "left") if ed else T
        st[lo:hi, ci[bare]] = True
    return st


def _s_prefix_grid(con, dates, codes, ci):
    """REVIEW_098 三：S 前缀（未股改）股票网格——名称以 S 开头且不含 ST。
    用 namechange **当天**的历史名称判定（PIT 安全），不用今天的名称。"""
    T, N = len(dates), len(codes)
    sp = np.zeros((T, N), bool)
    d_arr = np.array([int(d) for d in dates])
    for ts, nm, sd, ed in con.execute(
            "SELECT ts_code, name, start_date, end_date FROM namechange "
            "WHERE name LIKE 'S%'"):
        if "ST" in str(nm or ""):
            continue           # ST 由 _st_grid 处理
        bare = str(ts).split(".")[0]
        if bare not in ci:
            continue
        sd = str(sd or "")
        ed = "" if ed in (None, "") or str(ed).lower() in ("none", "nan") else str(ed)
        lo = np.searchsorted(d_arr, int(sd), "left")
        hi = np.searchsorted(d_arr, int(ed), "left") if ed else T
        sp[lo:min(hi, T), ci[bare]] = True
    return sp


def load_score(base_dates, codes, family=None):
    """S10 R5：family 透传给 load_preferred（研究调用须显式传，
    生产通道由调用栈路径放行）。"""
    from vinf.factors.store import load_preferred   # v2 月度仓优先（含 2016-2019）
    df = load_preferred(family=family)
    df = df[df.date.isin(set(base_dates))]
    di = {d: t for t, d in enumerate(base_dates)}
    ci = {c: j for j, c in enumerate(codes)}
    T, N = len(base_dates), len(codes)
    fg = {c: np.full((T, N), np.nan) for c in FACT7}
    ii = df.date.map(di).to_numpy()
    jj = df.code.map(ci).to_numpy()
    m = ~pd.isna(ii) & ~pd.isna(jj)
    for c in FACT7:
        fg[c][ii[m].astype(int), jj[m].astype(int)] = df[c].to_numpy()[m]
    score = np.full((T, N), np.nan)
    for t in range(T):
        # P0 修复（REVIEW_076）：index 用代码（旧行为=整数行号被 is_bj 误删，
        # 见 P0_SCORE_ISBJ_INDEX_BUG）
        frame = pd.DataFrame({c: fg[c][t] for c in FACT7}, index=codes)
        s = scores_from_grid(frame)
        if s is not None and len(s):
            jj = [ci[c] for c in s.index]      # index=代码 → 列位置
            score[t, jj] = s.to_numpy(float)
    return score


def run_backtest(base, score, slip, *, mode="staggered", n_buy=5, hold_nights=6,
                 top_n=None, start_offset=0, exit_rule="E0",
                 dn_open_fill="optimistic", st_excl=True, dn_filter=False,
                 max_hold_cap=10):
    """统一回测。mode='staggered'（每天买 n_buy 只持 hold_nights 晚）或
    'periodic'（每 hold_nights 天调仓持 top_n 只，start_offset 0..H-1）。
    返回 (daily_ret, nav, trades, 持股统计)。"""
    T, N = base["T"], base["N"]
    ohfq, chfq = base["ohfq"], base["chfq"]
    dn_h, close_lu = base["dn_h"], base["close_lu"]
    close_ld = base["close_ld"]
    one_word_up, one_word_dn = base["one_word_up"], base["one_word_dn"]
    traded, delist, st = base["traded"], base["delist"], base["st"]
    codes = base["codes"]
    bc, scc = FEE + slip, FEE + STAMP + slip
    score = score.copy()
    if st_excl:
        score[st] = np.nan
    cash = 1.0
    positions = []
    nav = np.full(T, np.nan)
    trades = []
    hold_stats = np.zeros(T, int)

    def try_sell(p, t):
        j = p["j"]
        if delist[t, j] or not traded[t, j] or not np.isfinite(ohfq[t, j]):
            return None
        if one_word_dn[t, j]:
            return None
        if dn_open_fill == "conservative" and np.isfinite(dn_h[t, j]) \
                and dn_h[t, j] > 0 and ohfq[t, j] <= dn_h[t, j] * 1.0001:
            return None
        if np.isfinite(dn_h[t, j]) and dn_h[t, j] > 0 and ohfq[t, j] <= dn_h[t, j] * 1.0001:
            return dn_h[t, j], "limit_dn_open_fill"
        return ohfq[t, j], "normal"

    if mode == "staggered":
        n_slots = n_buy * hold_nights                     # 同时约 n×H 只
        rebalance_days = set()
    else:
        n_slots = top_n
        rebalance_days = set(range(start_offset, T, hold_nights))
    pending_rebalance = None                              # R051: t 日决策 → t+1 执行

    for t in range(T):
        # R051: 定期调仓——t+1 当天，在到期卖出之后执行（先卖不在名单→减仓→买入）
        if pending_rebalance is not None and t > 0:
            pb = pending_rebalance
            pending_rebalance = None
            # (1) 卖出不在名单的持仓
            for p2 in [q for q in positions if q["j"] not in pb["top_set"]]:
                j2 = p2["j"]
                got2 = try_sell(p2, t)
                if got2 is not None:
                    px2, _ = got2
                    positions.remove(p2)
                    cash += p2["shares"] * px2 * (1 - scc)
                    trades.append(_tr(p2, t, codes[j2],
                                      px2 / p2["px_in"] - 1, "rebalance_sell"))
            # (2) 对超配的持仓减仓（记交易）
            eq_now = cash + sum(p_["shares"] * (ohfq[t, p_["j"]]
                              if np.isfinite(ohfq[t, p_["j"]]) else p_["px_in"])
                             for p_ in positions)
            tgt = eq_now / max(n_slots, 1)
            for p2 in list(positions):
                if p2["j"] not in pb["top_set"]:
                    continue
                j2 = p2["j"]
                px = ohfq[t, j2]
                if not np.isfinite(px):
                    continue
                cur_val = p2["shares"] * px
                diff = tgt - cur_val
                if diff < -tgt * 1e-4:                    # 超配 → 减仓
                    sell_val = min(-diff, cur_val)
                    cash += sell_val * (1 - scc)
                    p2["shares"] -= sell_val / px
                    trades.append(dict(code=codes[j2], buy_t=p2["buy_t"], sell_t=t,
                                       ret=px / p2["px_in"] - 1,   # 持仓收益率（非减持比例）
                                       net=(px / p2["px_in"] - 1) * sell_val / cur_val
                                       - 2 * FEE - STAMP if cur_val > 0 else 0,
                                       kind="rebalance_trim",
                                       delay_days=0, residual_ret=None))
                    if p2["shares"] <= 1e-12:
                        positions.remove(p2)
            # (3) 用更新后的现金买入新进名单的、补足差额
            for j2 in pb["top"]:
                px = ohfq[t, j2]
                if not np.isfinite(px) or one_word_up[t, j2]:
                    continue
                have = next((p_["shares"] * px for p_ in positions if p_["j"] == j2), 0.0)
                diff = tgt - have
                if diff <= tgt * 1e-4 or cash <= 0:       # 小差额 HOLD
                    continue
                buy_amt = min(diff, cash)
                cash -= buy_amt
                existing = next((p_ for p_ in positions if p_["j"] == j2), None)
                if existing is not None:
                    existing["shares"] += buy_amt / (px * (1 + bc))
                else:
                    positions.append(dict(j=j2, shares=buy_amt / (px * (1 + bc)),
                                          px_in=px, buy_t=t - 1,
                                          sell_t=pb["next_sell"],
                                          orig_sell=pb["next_sell"]))
            # (4) 在名单里的旧仓一律延到下期开盘
            for p2 in [q for q in positions if q["j"] in pb["top_set"]]:
                p2["sell_t"] = pb["next_sell"]
                p2["orig_sell"] = pb["next_sell"]
        # E1 持有期内每日止损
        if exit_rule in ("E1", "E3") and t > 0:
            for p in [q for q in positions if q.get("sell_t", t) > t]:
                j = p["j"]
                if np.isfinite(chfq[t - 1, j]) and chfq[t - 1, j] / p["px_in"] - 1 <= -0.08:
                    got = try_sell(p, t)
                    if got is not None:
                        px, kind = got
                        positions.remove(p)
                        cash += p["shares"] * px * (1 - scc)
                        trades.append(_tr(p, t, codes[j], px / p["px_in"] - 1, kind + "|E1"))
        for p in [q for q in positions if q.get("sell_t") == t]:
            j = p["j"]
            if exit_rule in ("E2", "E3") and t > 0 and close_lu[t - 1, j]:
                p["sell_t"] = t + 1
                continue
            got = try_sell(p, t)
            if got is not None:
                px, kind = got
                positions.remove(p)
                cash += p["shares"] * px * (1 - scc)
                trades.append(_tr(p, t, codes[j], px / p["px_in"] - 1, kind))
                continue
            p["sell_t"] = t + 1                             # 顺延（BUG1 修复）
            if t - p["orig_sell"] >= 60:
                positions.remove(p)
                dl = base["dl_map"].get(codes[j], "")
                if delist[t, j] or (dl and dl <= base["dates"][t]):
                    rec = _tr(p, t, codes[j], -1.0, "delist_zero")
                    for t2 in range(t, max(t - 61, -1), -1):
                        if np.isfinite(chfq[t2, j]):
                            rec["residual_ret"] = chfq[t2, j] / p["px_in"] - 1
                            break
                    trades.append(rec)
                else:
                    last = p["px_in"]
                    for t2 in range(t - 1, max(t - 61, -1), -1):
                        if np.isfinite(chfq[t2, j]):
                            last = chfq[t2, j]
                            break
                    cash += p["shares"] * last
                    trades.append(_tr(p, t, codes[j], last / p["px_in"] - 1, "long_suspend"))
        # 买入
        is_rebalance = (mode == "staggered") or (t in rebalance_days)
        if is_rebalance and t + 1 < T:
            sc = score[t].copy()
            sc[~traded[t + 1]] = np.nan
            sc[one_word_up[t + 1]] = np.nan
            sc[delist[t + 1]] = np.nan
            if dn_filter:
                sc[one_word_dn[t + 1]] = np.nan
                ld2 = close_ld[t] & close_ld[max(t - 1, 0)]
                sc[ld2] = np.nan
            buy_n = n_buy if mode == "staggered" else top_n
            top = [int(j) for j in np.argsort(-np.where(np.isfinite(sc), sc, -np.inf))[:buy_n]
                   if np.isfinite(sc[j])]
            top_set = set(top)
            mv = sum(p["shares"] * (ohfq[t, p["j"]] if np.isfinite(ohfq[t, p["j"]]) else p["px_in"])
                     for p in positions)

            if mode == "staggered":
                # R049.1a / R050.1: 每只投入 权益/(n·H)——独立新仓，不修改旧仓
                per = min((cash + mv) / max(n_slots, 1), cash / max(len(top), 1))
                for j in top:
                    px = ohfq[t + 1, j]
                    if not np.isfinite(px) or per <= 0:
                        continue
                    sh = per / (px * (1 + bc))
                    cash -= per
                    positions.append(dict(j=j, shares=sh, px_in=px, buy_t=t,
                                          sell_t=t + 1 + hold_nights,
                                          orig_sell=t + 1 + hold_nights))
            else:
                # R051: 调仓日 t 只记录目标名单，所有成交推迟到 t+1 循环
                pending_rebalance = dict(
                    top=top, top_set=top_set,
                    next_sell=t + hold_nights + 1)          # 下期卖出日
                # 不修改任何 position（不卖不买不减仓）——全部在 t+1 的
                # _execute_pending_rebalance 中处理
                pass

        # R051 小问题修正：t 日决定、t+1 才成交的新仓按成本估值（不按 ohfq[t]）
        mv = sum(p["shares"] * (p["px_in"] if p.get("buy_t") == t
                                else (ohfq[t, p["j"]] if np.isfinite(ohfq[t, p["j"]])
                                      else p["px_in"]))
                 for p in positions)
        nav[t] = cash + mv
        hold_stats[t] = len(positions)                     # R050.3: 收盘时统计
    r = nav / np.roll(nav, 1) - 1
    r[0] = np.nan
    hs = {"max_concurrent": int(hold_stats.max()), "avg_concurrent": float(hold_stats.mean())}
    return r, nav, trades, hs


def _tr(p, t_sell, code, ret, kind):
    return {"code": code, "buy_t": p["buy_t"], "sell_t": t_sell, "ret": ret,
            "net": ret - 2 * FEE - STAMP, "kind": kind,
            "delay_days": max(0, t_sell - p.get("orig_sell", t_sell)),
            "residual_ret": None}


def stats(r, ann=243):
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    if len(r) < 8:
        return dict(cagr=np.nan, mdd=np.nan, n=len(r))
    cum = np.cumprod(1 + r)
    return dict(cagr=float(cum[-1] ** (1 / max(len(r) / ann, 1e-9)) - 1),
                mdd=float((cum / np.maximum.accumulate(cum) - 1).min()), n=len(r))
