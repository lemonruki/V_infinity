# -*- coding: utf-8 -*-
"""L2 市场短线情绪指标（路线图阶段 1 第 1 项；定义与 PIT 见 DATA_CONTRACT §9）。

数据只用主库：daily（close/open/high/pre_close/amount，非 BJ）+ stk_limit（涨跌停价）。
全部指标**收盘后可得**（T 日 15:00 后，实际可用时刻以数据入库为准）。

指标（对每个交易日 t）：
  limit_up_n / limit_down_n   收盘涨停/跌停家数（close≥up_limit / close≤down_limit）
  broken_n / broken_rate      炸板家数（high≥up_limit 且 close<up_limit）/ 炸板率=炸板/(涨停+炸板)
  streak_max                  连板高度（收盘涨停连续天数最大值）
  streak_k_n                  各高度家数（k=2..max 的当日 streak==k 家数）
  promo_rate                  晋级率（昨日涨停股中今日再涨停比例；n 板→n+1 的分档见 promo_by_k）
  lu_ret_1d / lu_open_premium 昨日涨停今日平均收益 / 平均高开幅度（open/pre_close−1）
  up_n / down_n / flat_n      涨/跌/平家数（close vs pre_close）
  new_high_250 / new_low_250  250 日新高/新低家数
  amount_all_yi               全市场成交额（亿元，amount 千元×1000）
"""
import sqlite3

import numpy as np
import pandas as pd

from .rebuild import FACT7  # noqa: F401（保持与 L2 因子库同构的导入习惯）


def _grids(con: sqlite3.Connection, start, end):
    """日线+涨跌停价网格（指数日历轴，非 BJ）。返回 dict。"""
    dates = [str(r[0]) for r in con.execute(
        "SELECT trade_date FROM index_daily WHERE ts_code='399001.SZ' ORDER BY trade_date")]
    di = {d: t for t, d in enumerate(dates)}
    i0, i1 = next(t for t, d in enumerate(dates) if d >= start), next(
        t for t, d in enumerate(dates) if d >= end)
    # 新高窗口需要 250 日暖机
    w0 = dates[max(0, i0 - 260)]
    daily = pd.read_sql_query(
        "SELECT ts_code, trade_date, open, high, close, pre_close, amount FROM daily "
        "WHERE ts_code NOT LIKE '%.BJ' AND trade_date>=? AND trade_date<=?",
        con, params=[w0, end])
    sl = pd.read_sql_query(
        "SELECT ts_code, trade_date, up_limit, down_limit FROM stk_limit "
        "WHERE ts_code NOT LIKE '%.BJ' AND trade_date>=? AND trade_date<=?",
        con, params=[w0, end])
    for c in ("open", "high", "close", "pre_close", "amount"):
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    for c in ("up_limit", "down_limit"):
        sl[c] = pd.to_numeric(sl[c], errors="coerce")
    daily["code"] = daily.ts_code.str[:6]
    sl["code"] = sl.ts_code.str[:6]
    codes = sorted(set(daily.code) | set(sl.code))
    ci = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    def grid(df, col):
        g = np.full((T, N), np.nan)
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.code.map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)
        g[ii[m].astype(int), jj[m].astype(int)] = df[col].to_numpy()[m]
        return g

    return {"dates": dates, "i0": i0, "i1": i1, "codes": codes,
            "open": grid(daily, "open"), "high": grid(daily, "high"),
            "close": grid(daily, "close"), "pre": grid(daily, "pre_close"),
            "amount": grid(daily, "amount"),
            "up": grid(sl, "up_limit"), "dn": grid(sl, "down_limit")}


def compute_series(con: sqlite3.Connection, start="20200102", end="20260930") -> pd.DataFrame:
    """批量计算 [start,end] 的日频情绪指标（网格向量化）。"""
    G = _grids(con, start, end)
    dates, i0, i1 = G["dates"], G["i0"], G["i1"]
    close, high, open_, pre, up, dn = G["close"], G["high"], G["open"], G["pre"], G["up"], G["dn"]
    lu = np.isfinite(close) & np.isfinite(up) & (close >= up)        # 收盘涨停
    ld = np.isfinite(close) & np.isfinite(dn) & (close <= dn)        # 收盘跌停
    touched = np.isfinite(high) & np.isfinite(up) & (high >= up)     # 盘中触涨停
    broken = touched & ~lu                                           # 炸板
    # 连板 streak：t 日连续收盘涨停天数（向量化累积复位）
    streak = np.zeros_like(lu, dtype=np.int32)
    for t in range(1, len(dates)):
        streak[t] = np.where(lu[t], streak[t - 1] + 1, 0)
    rows = []
    for t in range(i0, i1 + 1):
        d = dates[t]
        lu_n = int(lu[t].sum())
        br_n = int(broken[t].sum())
        r = {"date": d, "limit_up_n": lu_n, "limit_down_n": int(ld[t].sum()),
             "broken_n": br_n,
             "broken_rate": br_n / max(lu_n + br_n, 1),
             "streak_max": int(streak[t].max()) if lu_n else 0,
             "up_n": int(np.nansum(close[t] > pre[t])),
             "down_n": int(np.nansum(close[t] < pre[t])),
             "flat_n": int(np.nansum(close[t] == pre[t])),
             "amount_all_yi": float(np.nansum(G["amount"][t])) * 1000.0 / 1e8}
        # 各高度家数（k≥2）
        for k in range(2, 12):
            r[f"streak_{k}_n"] = int((streak[t] == k).sum())
        # 晋级率：昨日涨停 → 今日再涨停
        ymask = lu[t - 1] & np.isfinite(close[t])                     # 昨日涨停且今日有行情
        promo = lu[t] & ymask
        r["promo_rate"] = float(promo.sum()) / max(int(ymask.sum()), 1)
        r["lu_y_n"] = int(ymask.sum())
        # 分档晋级：昨日高度 k → 今日 k+1
        for k in range(1, 6):
            base = (streak[t - 1] == k) & np.isfinite(close[t])
            r[f"promo_{k}to{k+1}"] = float((lu[t] & base).sum()) / max(int(base.sum()), 1) \
                if base.sum() else np.nan
        # 昨日涨停今日表现（高开/收益）
        if ymask.any():
            op = open_[t][ymask]
            pc = pre[t][ymask]
            cl = close[t][ymask]
            m = np.isfinite(op) & np.isfinite(pc) & (pc > 0)
            r["lu_open_premium"] = float(np.mean(op[m] / pc[m] - 1)) if m.any() else np.nan
            r["lu_ret_1d"] = float(np.nanmean(cl / pc - 1))
        else:
            r["lu_open_premium"] = np.nan
            r["lu_ret_1d"] = np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    # 250 日新高新低（close ≥ 前 249 日 max；warmup 已备）
    cl_df = pd.DataFrame(close, index=dates)
    hi = cl_df.rolling(250, min_periods=250).max().shift(1)
    lo = cl_df.rolling(250, min_periods=250).min().shift(1)
    nh = (cl_df >= hi).sum(axis=1)
    nl = (cl_df <= lo).sum(axis=1)
    df["new_high_250"] = [int(nh.loc[d]) for d in df.date]
    df["new_low_250"] = [int(nl.loc[d]) for d in df.date]
    return df


def compute_one(con: sqlite3.Connection, date: str) -> dict:
    """单日增量（当日收盘后）。"""
    df = compute_series(con, date, date)
    return df.iloc[0].to_dict() if len(df) else {}
