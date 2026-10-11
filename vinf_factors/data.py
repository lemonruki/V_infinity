# -*- coding: utf-8 -*-
"""数据加载与面板构建（只读）。"""
import sqlite3
import numpy as np
import pandas as pd

RELAY = "file:D:/stockdb/tushare_relay.db?mode=ro"


def connect_ro(path=RELAY):
    return sqlite3.connect(path, uri=True)


def load_calendar(con=None):
    close = con is None
    if close:
        con = connect_ro()
    df = pd.read_sql_query(
        "SELECT cal_date, is_open FROM trade_cal WHERE exchange='SSE' ORDER BY cal_date", con)
    if close:
        con.close()
    return df


def all_codes(con=None):
    close = con is None
    if close:
        con = connect_ro()
    codes = [r[0] for r in con.execute(
        "SELECT DISTINCT ts_code FROM stk_factor_pro")]
    if close:
        con.close()
    return sorted(codes)


def load_daily_adj(con, codes):
    """按 (ts_code, trade_date) 返回 daily 内连接 adj_factor 的长表（停牌日无行）。"""
    ph = ",".join("?" * len(codes))
    d = pd.read_sql_query(
        f"SELECT ts_code, trade_date, open, high, low, close, vol, amount "
        f"FROM daily WHERE ts_code IN ({ph})", con, params=codes)
    af = pd.read_sql_query(
        f"SELECT ts_code, trade_date, adj_factor FROM adj_factor WHERE ts_code IN ({ph})",
        con, params=codes)
    for col in ("open", "high", "low", "close", "vol", "amount"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    af["adj_factor"] = pd.to_numeric(af["adj_factor"], errors="coerce")
    m = d.merge(af, on=["ts_code", "trade_date"], how="inner")
    m = m.sort_values(["ts_code", "trade_date"], kind="mergesort").reset_index(drop=True)
    return m


def qfq_ref_factors(adj_long: pd.DataFrame, ref_date: str = "20260930") -> pd.Series:
    """每只股票在 ref_date（默认全库末日 20260930）的复权因子；缺失则取其最后可得值。"""
    at_ref = adj_long[adj_long["trade_date"] == ref_date][["ts_code", "adj_factor"]]
    last = adj_long.sort_values("trade_date").groupby("ts_code")["adj_factor"].last()
    s = at_ref.set_index("ts_code")["adj_factor"]
    s = s.reindex(last.index).fillna(last)
    return s


def basis_fields(long_df: pd.DataFrame, base: str, qfq_ref: pd.Series, vol_adjust=False):
    """构造给定口径的价格/量数组（与 long_df 行对齐）。"""
    o = long_df["open"].to_numpy(float)
    h = long_df["high"].to_numpy(float)
    l = long_df["low"].to_numpy(float)
    c = long_df["close"].to_numpy(float)
    v = long_df["vol"].to_numpy(float)
    a = long_df["amount"].to_numpy(float)
    if base == "hfq":
        adj = long_df["adj_factor"].to_numpy(float)
        o, h, l, c = o * adj, h * adj, l * adj, c * adj
        if vol_adjust:
            v = v / adj
    elif base == "qfq":
        adj = long_df["adj_factor"].to_numpy(float)
        ref = qfq_ref.reindex(long_df["ts_code"]).to_numpy(float)
        ratio = adj / ref
        o, h, l, c = o * ratio, h * ratio, l * ratio, c * ratio
        if vol_adjust:
            v = v / ratio
    return {"open": o, "high": h, "low": l, "close": c, "vol": v, "amount": a}


def load_sfp(con, codes, columns=None):
    ph = ",".join("?" * len(codes))
    cols = "*" if columns is None else "ts_code, trade_date, " + ",".join(columns)
    df = pd.read_sql_query(
        f"SELECT {cols} FROM stk_factor_pro WHERE ts_code IN ({ph})", con, params=codes)
    df = df.sort_values(["ts_code", "trade_date"], kind="mergesort").reset_index(drop=True)
    return df
