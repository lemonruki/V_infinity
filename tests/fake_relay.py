# -*- coding: utf-8 -*-
"""临时 sqlite 冒充本机 tushare_relay.db（C0：让依赖写死路径的测试在云端也真的在跑）。

生产代码里多处写死 ``file:D:/stockdb/tushare_relay.db?mode=ro``（frozen / planfill /
jobs / notify / close_report / news.classify / data.lastpull）。C0 规定不改生产代码，
所以由 conftest 的 ``fake_relay`` 夹具在测试期间把指向该路径的 ``sqlite3.connect``
重定向到这里建出的临时库。

表结构照 docs/SCHEMA.md（全部 TEXT 列，日期 YYYYMMDD 字符串）；只建测试会读到的表，
只放少量手写的合成行。**交易日历是合成的**：周末 + 2026 年元旦、国庆两段休市，
够覆盖测试用到的日期（2026-01、2026-09/10），不能当真实日历用。
"""
import os
import sqlite3
from datetime import date, timedelta

RELAY_NAME = "tushare_relay.db"

# 合成日历范围与休市日（周末另算）
CAL_START, CAL_END = date(2025, 12, 1), date(2026, 12, 31)
HOLIDAYS = {
    "20260101", "20260102",                                     # 元旦
    "20261001", "20261002", "20261005", "20261006", "20261007",  # 国庆
}

SCHEMA = {
    "trade_cal": "exchange, cal_date, is_open, pretrade_date",
    "daily": "ts_code, trade_date, open, high, low, close, pre_close, change, "
             "pct_chg, vol, amount",
    "stk_limit": "ts_code, trade_date, pre_close, up_limit, down_limit",
    "suspend_d": "ts_code, trade_date, suspend_timing, suspend_type",
    "index_daily": "ts_code, trade_date, close, open, high, low, pre_close, "
                   "change, pct_chg, vol, amount",
    "stock_basic_L": "ts_code, name, industry, list_date, delist_date",
    "stock_basic_D": "ts_code, name, industry, list_date, delist_date",
    "stock_basic_P": "ts_code, name, industry, list_date, delist_date",
    "namechange": "ts_code, name, start_date, end_date, ann_date, change_reason",
    "index_member_all": "l1_code, l1_name, ts_code, name, in_date, out_date, is_new",
}

# 合成股票：(ts_code, 名称, 行业, 上市日)
STOCKS = [
    ("600000.SH", "合成银行", "银行", "19991110"),
    ("600001.SH", "合成钢铁", "钢铁", "19980101"),
    ("600002.SH", "合成石化", "石油", "19980101"),
    ("000001.SZ", "合成平安", "银行", "19910403"),
]
# 合成日线：最后两个交易日（20261008、20261009），收盘价 = 基准价 × 系数
DAILY_DATES = ("20261008", "20261009")
INDEXES = ("000001.SH", "399001.SZ", "000300.SH", "399006.SZ")


def trade_days():
    """合成日历的开市日列表（升序 YYYYMMDD）。"""
    out, d = [], CAL_START
    while d <= CAL_END:
        s = d.strftime("%Y%m%d")
        if d.weekday() < 5 and s not in HOLIDAYS:
            out.append(s)
        d += timedelta(days=1)
    return out


def build(path):
    """在 path 建合成 relay 库，返回 path。"""
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    try:
        for t, cols in SCHEMA.items():
            col_sql = ", ".join(f"{c.strip()} TEXT" for c in cols.split(","))
            con.execute(f"CREATE TABLE [{t}] ({col_sql})")
        open_days = set(trade_days())
        prev, d = None, CAL_START
        while d <= CAL_END:
            s = d.strftime("%Y%m%d")
            is_open = "1" if s in open_days else "0"
            for ex in ("SSE", "SZSE"):
                con.execute("INSERT INTO trade_cal VALUES (?,?,?,?)",
                            (ex, s, is_open, prev))
            if is_open == "1":
                prev = s
            d += timedelta(days=1)
        for i, (ts, name, ind, ld) in enumerate(STOCKS):
            con.execute("INSERT INTO stock_basic_L VALUES (?,?,?,?,NULL)",
                        (ts, name, ind, ld))
            con.execute("INSERT INTO namechange VALUES (?,?,?,NULL,?,?)",
                        (ts, name, ld, ld, "新股上市"))
            con.execute("INSERT INTO index_member_all VALUES (?,?,?,?,?,NULL,'Y')",
                        ("801780.SI" if ind == "银行" else "801040.SI",
                         ind, ts, name, ld))
            base = 10.0 + i
            pc = base
            for k, td in enumerate(DAILY_DATES):
                c = round(base * (1 + 0.01 * (k + 1)), 2)
                con.execute("INSERT INTO daily VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (ts, td, str(pc), str(c), str(pc), str(c), str(pc),
                             str(round(c - pc, 2)), str(round((c / pc - 1) * 100, 4)),
                             "10000", str(round(c * 10000 * 100 / 1000, 3))))
                con.execute("INSERT INTO stk_limit VALUES (?,?,?,?,?)",
                            (ts, td, str(pc), str(round(pc * 1.1, 2)),
                             str(round(pc * 0.9, 2))))
                pc = c
        con.execute("INSERT INTO stock_basic_D VALUES "
                    "('600003.SH','合成退市','钢铁','19980101','20200101')")
        for j, ts in enumerate(INDEXES):
            pc = 3000.0 + 100 * j
            for k, td in enumerate(DAILY_DATES):
                c = round(pc * 1.005, 2)
                con.execute("INSERT INTO index_daily VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (ts, td, str(c), str(pc), str(c), str(pc), str(pc),
                             str(round(c - pc, 2)), "0.5", "1", "1"))
                pc = c
        con.commit()
    finally:
        con.close()
    return path


def is_relay_target(database):
    """sqlite3.connect 的 database 参数是否指向本机 relay 库（写死路径的各种写法）。"""
    if not isinstance(database, (str, os.PathLike)):
        return False
    s = os.fspath(database)
    if isinstance(s, bytes):
        return False
    s = s.replace("\\", "/")
    if s.startswith("file:"):
        s = s[len("file:"):]
    s = s.split("?", 1)[0].lower()
    return s.endswith("/stockdb/" + RELAY_NAME)


def redirect(database, fake_path):
    """把指向 relay 的 database 参数改写成 fake_path，保留 URI 查询串（如 mode=ro）。"""
    s = os.fspath(database)
    fake = os.path.abspath(fake_path).replace("\\", "/")
    if s.startswith("file:"):
        q = s.split("?", 1)[1] if "?" in s else ""
        return f"file:{fake}" + (f"?{q}" if q else "")
    return fake
