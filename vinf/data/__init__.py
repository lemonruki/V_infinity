# -*- coding: utf-8 -*-
"""vinf.data — L0 数据访问层。

只读 relay 库；代码格式统一（6 位无后缀内部）；交易日历；股票池；复权；单位归一。
用法:
    import vinf.data as vd
    conn = vd.connect_ro()
    cal  = vd.calendar(conn, "20200101", "20231231")
    px   = vd.prices(conn, codes, "20200101", "20201231", adj="hfq")
    pool = vd.universe(conn, "20240104", min_list_days=60)
"""
from .core import (connect_ro, calendar, to_bare, to_suffix, resolve_codes,
                   universe, stock_list, prices, limit_prices, vwap, st_status,
                   industry, price_grid, long_frame)

__all__ = ["connect_ro", "calendar", "to_bare", "to_suffix", "resolve_codes",
           "universe", "stock_list", "prices", "limit_prices", "vwap", "st_status",
           "industry", "price_grid", "long_frame"]
