# -*- coding: utf-8 -*-
"""L2 重建模块测试：合成数据手算验证 7 因子 + 暖期/停牌剔除语义（runner L96-166）。"""
import sys, os, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf.factors.rebuild import rebuild_a1016_inputs


def _mk_db(n_days=130, suspend_at=None):
    """合成 relay 库：一只股票线性上涨，另一只横盘；指数日历即交易日历。"""
    con = sqlite3.connect(":memory:")
    dates = []
    d = 20240101
    for _ in range(n_days):
        d += 1
        if d % 100 > 60:
            d = (d // 100 + 1) * 100 + 1
        dates.append(d)
    con.execute("CREATE TABLE index_daily (ts_code TEXT, trade_date TEXT, close REAL)")
    for d_ in dates:
        con.execute("INSERT INTO index_daily VALUES ('399001.SZ', ?, 3000.0)", (str(d_),))
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, open REAL, close REAL, vol REAL)")
    con.execute("CREATE TABLE daily_basic (ts_code TEXT, trade_date TEXT, turnover_rate REAL)")
    for i, d_ in enumerate(dates):
        if suspend_at is None or i != suspend_at:      # 停牌只作用于 600001
            c_up = 10.0 + 0.1 * i
            con.execute("INSERT INTO daily VALUES ('600001.SH', ?, ?, ?, ?)",
                        (str(d_), c_up - 0.05, c_up, 1000.0 + i))    # vol 手
            con.execute("INSERT INTO daily_basic VALUES ('600001.SH', ?, ?)", (str(d_), 1.5 + i * 0.01))
        con.execute("INSERT INTO daily VALUES ('600002.SH', ?, 20.0, 20.0, 500.0)", (str(d_),))
        con.execute("INSERT INTO daily_basic VALUES ('600002.SH', ?, 2.0)", (str(d_),))
    con.commit()
    return con, dates


def test_factors_hand_computed():
    con, dates = _mk_db(130)
    out, _, _ = rebuild_a1016_inputs(con, start="00000000", end="99999999")
    up = out[out.code == "600001"].set_index("date")
    flat = out[out.code == "600002"].set_index("date")
    t = len(dates) - 1
    d_end = str(dates[t])
    i_end = t
    # 暖期：首个产出日 = 第 64 个指数日（1-based），之前无行
    assert min(up.index) == str(dates[63])
    # ret21/63（未复权 close，指数槽位）
    c = lambda i: 10.0 + 0.1 * i
    assert up.loc[d_end, "ret21"] == pytest.approx(c(i_end) / c(i_end - 21) - 1, rel=1e-12)
    assert up.loc[d_end, "ret63"] == pytest.approx(c(i_end) / c(i_end - 63) - 1, rel=1e-12)
    # rsi14：单调涨 → 100；横盘 → 50（L141 分母为 0）
    assert up.loc[d_end, "rsi14"] == pytest.approx(100.0)
    assert flat.loc[d_end, "rsi14"] == pytest.approx(50.0)
    # vol20：近 20 槽量均值（手→股 ×100）
    v20 = sum((1000.0 + i) * 100.0 for i in range(i_end - 19, i_end + 1)) / 20
    assert up.loc[d_end, "vol20"] == pytest.approx(v20, rel=1e-9)
    assert up.loc[d_end, "amount20"] == pytest.approx(v20 * c(i_end), rel=1e-9)
    # a101_6：open 与 vol 都严格递增 → corr=+1 → a101_6=-1
    assert up.loc[d_end, "a101_6"] == pytest.approx(-1.0, abs=1e-9)
    # turn5：daily_basic 当日值
    assert up.loc[d_end, "turn5"] == pytest.approx(1.5 + i_end * 0.01)
    con.close()


def test_suspension_excludes_row():
    """近 64 槽内停牌一次 → 停牌日起（含）整行剔除，直到滑出 64 槽窗口（runner L116 语义）。"""
    con, dates = _mk_db(130, suspend_at=100)
    out, _, _ = rebuild_a1016_inputs(con, start="00000000", end="99999999")
    up = out[out.code == "600001"]
    susp_date = str(dates[100])
    assert len(up) > 0 and all(d < susp_date for d in up.date)   # 停牌日起无行
    assert susp_date not in set(up.date)
    flat = out[out.code == "600002"]
    assert len(flat) > 0 and len(flat) > len(up)                 # 未停牌股票不受影响
    con.close()
