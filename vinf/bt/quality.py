# -*- coding: utf-8 -*-
"""B3 每日数据质检（SYSTEM_GAPS_ALPHA_READY）。

决策之前检查当天的数据是否齐全、是否异常。
不合格就输出"数据不全，今日不出计划"（SYSTEM_SPEC 3.1）。

用法：
  from vinf.bt.quality import daily_check
  report = daily_check(con, trade_date="20261008")
  if not report["ok"]:
      print("数据不全，今日不出计划")
"""
import sqlite3

from vinf.timeutil import now_cn


def daily_check(con: sqlite3.Connection, trade_date: str) -> dict:
    """检查指定交易日的数据完整性。返回 {"ok": bool, "checks": [...]}。"""
    checks = []

    def check(name, sql, params=None, min_rows=0, expect_exact=None):
        try:
            n = con.execute(sql, params or (trade_date,)).fetchone()[0]
            if expect_exact is not None:
                ok = n == expect_exact
                detail = f"{n}（期望 {expect_exact}）"
            else:
                ok = n >= min_rows
                detail = f"{n}（≥{min_rows}）"
            checks.append({"name": name, "ok": ok, "rows": n, "detail": detail})
        except Exception as e:
            checks.append({"name": name, "ok": False, "rows": 0,
                           "detail": f"查询失败: {e!r}"})

    # 1. 日线：当日应有 5000+ 只（含退市）
    check("daily", "SELECT COUNT(*) FROM daily WHERE trade_date=?",
          min_rows=4000)

    # 2. 复权因子
    check("adj_factor", "SELECT COUNT(*) FROM adj_factor WHERE trade_date=?",
          min_rows=4000)

    # 3. daily_basic（换手率/市值）
    check("daily_basic", "SELECT COUNT(*) FROM daily_basic WHERE trade_date=?",
          min_rows=4000)

    # 4. 涨跌停价
    check("stk_limit", "SELECT COUNT(*) FROM stk_limit WHERE trade_date=?",
          min_rows=4000)

    # 5. 停牌数据
    check("suspend_d", "SELECT COUNT(*) FROM suspend_d WHERE trade_date=?",
          min_rows=0)

    # 6. 指数日线（399001 深证成指）
    check("index_daily",
          "SELECT COUNT(*) FROM index_daily WHERE trade_date=? "
          "AND ts_code='399001.SZ'",
          min_rows=1)

    # 7. 涨跌停一致性：up_limit > close > down_limit（抽样）
    try:
        bad = con.execute(
            "SELECT COUNT(*) FROM daily d JOIN stk_limit s "
            "ON d.ts_code=s.ts_code AND d.trade_date=s.trade_date "
            "WHERE d.trade_date=? AND (CAST(d.close AS REAL) > CAST(s.up_limit AS REAL) + 0.01 "
            "OR CAST(d.close AS REAL) < CAST(s.down_limit AS REAL) - 0.01)",
            (trade_date,)).fetchone()[0]
        checks.append({"name": "limit_consistency", "ok": bad <= 5,
                       "rows": bad, "detail": f"{bad} 只超限（≤5）"})
    except Exception as e:
        checks.append({"name": "limit_consistency", "ok": False, "rows": -1,
                       "detail": f"查询失败: {e!r}"})

    all_ok = all(c["ok"] for c in checks)
    return {"ok": all_ok, "trade_date": trade_date,
            "checked_at": now_cn().isoformat(), "checks": checks}
