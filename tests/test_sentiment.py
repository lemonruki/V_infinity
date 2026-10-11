# -*- coding: utf-8 -*-
"""市场情绪指标测试（合成库手算；模块网格逻辑与 DATA_CONTRACT §9 定义一致）。"""
import sys, os, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd

from vinf.factors.sentiment import compute_series


def _mk_db():
    """6 日 × 4 股 + 指数日历。手算期望见断言。
    股 A：d1 涨停(10.00=up) → d2 再涨停(连板2) → d3 未涨停(炸板: high=up, close<up)
    股 B：d1 涨停 → d2 平盘 → d3 跌停(close=dn)
    股 C：三日常规上涨（d3 创 3 日新高——250 窗口不足不计，用于 up_n）
    股 D：d1-d2 停牌无行，d3 复牌涨停
    """
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE index_daily (ts_code TEXT, trade_date TEXT, close REAL)")
    days = ["20260105", "20260106", "20260107", "20260108", "20260109", "20260112"]
    for d in days:
        con.execute("INSERT INTO index_daily VALUES ('399001.SZ', ?, 3000.0)", (d,))
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, open REAL, high REAL, "
                "close REAL, pre_close REAL, amount REAL)")
    con.execute("CREATE TABLE stk_limit (ts_code TEXT, trade_date TEXT, up_limit REAL, down_limit REAL)")
    rows = {
        "A": [  # (open, high, close, pre)  up=11.0 dn=9.0（前收 10）
            (10.8, 11.0, 11.0, 10.0), (11.0, 12.1, 12.1, 11.0), (12.5, 13.31, 13.0, 12.1)],
        "B": [(5.5, 5.5, 5.5, 5.0), (5.5, 5.5, 5.5, 5.5), (4.5, 4.6, 4.5, 5.5)],
        "C": [(8.0, 8.2, 8.1, 8.0), (8.1, 8.4, 8.3, 8.1), (8.3, 8.7, 8.6, 8.3)],
    }
    ups = {"A": [11.0, 12.1, 13.31], "B": [5.5, 6.05, 6.05], "C": [8.8, 9.13, 9.13]}
    dns = {"B": [4.5, 4.95, 4.95]}
    for k, (c0, name) in enumerate([("A", "600001"), ("B", "600002"), ("C", "600003")]):
        ts = f"{name}.SH"
        for i, r in enumerate(rows[c0]):
            con.execute("INSERT INTO daily VALUES (?,?,?,?,?,?,?)",
                        (ts, days[i + 3], r[0], r[1], r[2], r[3], 1000.0))
            con.execute("INSERT INTO stk_limit VALUES (?,?,?,?)",
                        (ts, days[i + 3], ups[c0][i], ups[c0][i] * 0.9))
    # D：d1 无行（停牌），d2 复牌涨停 6.6=up（pre 6.0），d3 常规
    con.execute("INSERT INTO daily VALUES ('600004.SH',?,6.5,6.6,6.6,6.0,500.0)", (days[4],))
    con.execute("INSERT INTO stk_limit VALUES ('600004.SH',?,6.6,5.4)", (days[4],))
    con.execute("INSERT INTO daily VALUES ('600004.SH',?,6.6,7.26,7.0,6.6,500.0)", (days[5],))
    con.execute("INSERT INTO stk_limit VALUES ('600004.SH',?,7.26,5.94)", (days[5],))
    con.commit()
    return con, days


def test_sentiment_hand_computed():
    con, days = _mk_db()
    df = compute_series(con, days[3], days[5]).set_index("date")
    # ---- d1=20260105：涨停 A(11.0=up)+B(5.5=up)=2；D 停牌无行
    r1 = df.loc[days[3]]
    assert r1.limit_up_n == 2 and r1.limit_down_n == 0
    assert r1.broken_n == 0
    assert r1.up_n == 3 and r1.down_n == 0                  # C 8.1>8.0 涨
    # ---- d2=20260106：A 连板2(12.1=up)、D 复牌涨停(6.6=up)、B 平 → 涨停 2
    r2 = df.loc[days[4]]
    assert r2.limit_up_n == 2
    assert r2.streak_max == 2                               # A 连板 2（D 首板 1）
    assert r2.streak_2_n == 1
    assert r2.promo_rate == 0.5                             # 昨日涨停 {A,B}，A 晋级
    assert r2.promo_1to2 == 0.5
    # ---- d3=20260107：A 炸板(high 13.31=up, close 13.0)、B 跌停(4.5=dn)、D 涨停(7.0<7.26? 不——7.0<7.26 未停)
    #   D close 7.0 < up 7.26 → 未涨停；up 股：无？C 8.6 涨。→ 涨停 0，炸板 1（A）
    r3 = df.loc[days[5]]
    assert r3.limit_up_n == 0 and r3.limit_down_n == 1      # B 跌停
    assert r3.broken_n == 2 and r3.broken_rate == 1.0       # 涨停0+炸板2(A与D)
    assert r3.streak_max == 0
    # 昨日涨停今日表现：昨日 {A(12.1), D(6.6)}；A ret 13.0/12.1-1≈7.4%，D 7.0/6.6-1≈6.06%
    assert r3.lu_ret_1d == pytest.approx((13.0 / 12.1 - 1 + 7.0 / 6.6 - 1) / 2, rel=1e-9)
    assert r3.lu_open_premium == pytest.approx((12.5 / 12.1 - 1 + 6.6 / 6.6 - 1) / 2, rel=1e-9)
    # 成交额：4 股 ×1000 千元 + D 500×2 → 全额（A/B/C 各 3 日 + D 2 日）=(3×3+2)×1000 千元×1000 元/1e8
    assert r3.amount_all_yi == pytest.approx((3 * 1000.0 + 500.0) * 1000 / 1e8)
    # 新高新低：窗口 250 不满 → 0
    assert r3.new_high_250 == 0 and r3.new_low_250 == 0
    con.close()
