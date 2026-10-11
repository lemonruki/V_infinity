# -*- coding: utf-8 -*-
"""Q7.1：数据完整性门禁——daily 的每只股票在其余三表有行 + 当日行数 ≥ 前日 97%。

用在 pull 退出、factor_store_update、plan 三处。只读检查，返回 (ok, detail)。
"""
import sqlite3


def integrity_gate(con, target_date):
    """检查 target_date 的数据完整性。

    返回 (ok: bool, detail: dict)——ok=False 时 detail 含具体缺什么。
    检查项：
    1. daily 当日行数 ≥ 前一交易日行数的 97%
    2. daily 的每个 ts_code 在 adj_factor、daily_basic、stk_limit 当日都有行
    """
    detail = {"date": target_date}

    # 1. 行数比较
    prev = con.execute(
        "SELECT MAX(cal_date) FROM trade_cal "
        "WHERE CAST(is_open AS INTEGER)=1 AND cal_date<?",
        (target_date,)).fetchone()[0]
    if not prev:
        return True, detail
    n_prev = con.execute(
        "SELECT COUNT(*) FROM daily WHERE trade_date=?", (prev,)).fetchone()[0]
    n_today = con.execute(
        "SELECT COUNT(*) FROM daily WHERE trade_date=?", (target_date,)).fetchone()[0]
    detail["rows_prev"], detail["rows_today"] = n_prev, n_today
    if n_prev > 0 and n_today < n_prev * 0.97:
        detail["fail"] = f"daily 行数 {n_today} < 前日 {prev} 的 97%（{n_prev}）"
        return False, detail

    # 2. 四表 ts_code 一致性（只查 daily 有而其余三表缺的）
    for tbl, col in (("adj_factor", "adj_factor"),
                     ("daily_basic", "close"),
                     ("stk_limit", "up_limit")):
        n_missing = con.execute(
            f"SELECT COUNT(*) FROM daily d LEFT JOIN {tbl} x "
            f"ON x.ts_code=d.ts_code AND x.trade_date=d.trade_date "
            f"WHERE d.trade_date=? AND x.{col} IS NULL",
            (target_date,)).fetchone()[0]
        detail[f"missing_{tbl}"] = n_missing
        if n_missing > n_today * 0.01:   # 容忍 1%（BJ/新股等边缘情况）
            detail["fail"] = f"daily→{tbl} 缺 {n_missing} 行（>{n_today*0.01:.0f}）"
            return False, detail

    # 3. index_daily 当日有行（factor_store_update 依赖）
    n_idx = con.execute(
        "SELECT COUNT(*) FROM index_daily WHERE trade_date=? AND ts_code='399001.SZ'",
        (target_date,)).fetchone()[0]
    detail["index_daily"] = n_idx
    if n_idx == 0:
        detail["fail"] = "index_daily 399001.SZ 当日无行"
        return False, detail

    detail["pass"] = True
    return True, detail


def integrity_check_standalone(date8=None):
    """独立调用入口（给 pull/factor/plan 的 job 函数用）。"""
    if date8 is None:
        from vinf.timeutil import now_cn
        date8 = now_cn().strftime("%Y%m%d")
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    try:
        return integrity_gate(con, str(date8))
    finally:
        con.close()
