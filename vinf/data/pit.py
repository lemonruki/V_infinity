# -*- coding: utf-8 -*-
"""A4 按时点取数接口（SYSTEM_GAPS_ALPHA_READY）。

传入决策时刻 as_of，凡是可用时刻晚于 as_of 的数据一律不返回。
财务表返回当时最新的已公告版本（多个版本时取 ann_date ≤ as_of 的最新）。

用法：
    from vinf.data.pit import PITReader
    reader = PITReader(con)
    df = reader.query("daily", trade_date="20240101", as_of="20240101_1700")
    df = reader.query("income", ts_code="000001.SZ", as_of="20240301")
"""
import sqlite3

from .contract import UNIT_TEST_CASES  # 单位已在此校准

# 每张表的"可用时刻"规则（R3 修正：财务用 f_ann_date，dividend 用 imp_ann_date）
AVAILABILITY = {
    "daily":       ("trade_date", "same_day_1650"),
    "adj_factor":  ("trade_date", "same_day_1650"),
    "daily_basic": ("trade_date", "same_day_1650"),
    "stk_limit":   ("trade_date", "same_day_1650"),
    "suspend_d":   ("trade_date", "same_day_1650"),
    "index_daily": ("trade_date", "same_day_1650"),
    "namechange":  ("ann_date",   "on_ann_date_fallback_start"),  # ann_date 空则用 start_date
    "dividend":    ("imp_ann_date", "on_imp_ann_date"),           # 实施公告日
    "income":      ("f_ann_date", "on_f_ann_date_latest"),        # 实际公告日（非首次 ann_date）
    "fina_indicator": ("f_ann_date", "on_f_ann_date_latest"),
    "stock_basic": (None,          "always"),
    "trade_cal":   (None,          "always"),
}


class PITReader:
    """按时点只读查询接口。"""

    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def query(self, table: str, as_of: str, **filters) -> "list[tuple]":
        """查询指定表，只返回 as_of 时刻可用的行。

        table: 表名（必须是 AVAILABILITY 中登记过的）
        as_of: 决策时刻 YYYYMMDD_HHMM 或 YYYYMMDD
        filters: 附加 WHERE 条件（如 trade_date='20240101', ts_code='000001.SZ'）
        """
        if table not in AVAILABILITY:
            raise ValueError(f"表 {table} 未在 DATA_CONTRACT 中登记可用时刻规则")

        # A4 封存守卫（REVIEW_077 一.6 / MASTER_PLAN A4）：PIT 查询的观测时点落在
        # 封存段（2016-2019 或 2026+）时，先过 protocol.guard_range——未解封直接抛
        # ResearchSealedError。研究侧绕过本接口直连 sqlite 无守卫，属违规旁路
        # （测试见 tests/test_pit.py::test_sealed_guard_via_pitreader）。
        from vinf.research.protocol import guard_range
        guard_range(as_of[:8], as_of[:8])

        date_col, rule = AVAILABILITY[table]
        conditions = []
        params = []

        # 基础过滤
        for k, v in filters.items():
            conditions.append(f"{k}=?")
            params.append(v)

        # 时点过滤
        as_of_date = as_of[:8]  # YYYYMMDD
        as_of_time = as_of[9:] if len(as_of) > 8 else "0000"

        if rule == "same_day_1650":
            if date_col:
                if as_of_time and as_of_time < "1650":
                    conditions.append(f"{date_col} < ?")
                    params.append(as_of_date)
                else:
                    conditions.append(f"{date_col} <= ?")
                    params.append(as_of_date)

        elif rule == "on_ann_date_fallback_start":
            # R3：ann_date 为空时退回用 start_date（否则 ST 信息会被整行漏掉）
            if date_col:
                conditions.append(
                    f"(COALESCE(NULLIF({date_col}, ''), start_date) <= ?)")
                params.append(as_of_date)

        elif rule == "on_imp_ann_date":
            # R3：dividend 用 imp_ann_date（实施公告日）
            if date_col:
                conditions.append(
                    f"(COALESCE(NULLIF({date_col}, ''), ann_date) <= ?)")
                params.append(as_of_date)

        elif rule == "on_f_ann_date_latest":
            # R3：财务表用 f_ann_date（实际公告日），修订版沿用原 ann_date
            if date_col:
                conditions.append(
                    f"(COALESCE(NULLIF({date_col}, ''), ann_date) <= ?)")
                params.append(as_of_date)

        # 旧规则保留（向后兼容，不应再被使用）
        elif rule == "on_ann_date":
            if date_col:
                conditions.append(f"{date_col} <= ?")
                params.append(as_of_date)

        elif rule == "on_ann_date_latest":
            if date_col:
                conditions.append(f"{date_col} <= ?")
                params.append(as_of_date)

        # "always" 不加时间过滤

        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM {table}{where}"
        rows = self.con.execute(sql, params).fetchall()

        # 多版本去重（income/fina_indicator）
        if rule in ("on_f_ann_date_latest", "on_ann_date_latest"):
            rows = self._dedup_latest(rows, date_col, table)

        return rows

    def _dedup_latest(self, rows, date_col, table="income"):
        """每个 (ts_code, end_date/report_type) 只保留 f_ann_date 最大的行。
        R3 修复：PRAGMA table_info 返回 (cid, name, type, ...)，c[1] 才是列名。"""
        if not rows:
            return rows
        try:
            # R3 修复：c[1] 是列名，c[0] 是 cid（整数）
            col_idx = {c[1]: i for i, c in enumerate(
                self.con.execute(f"PRAGMA table_info({table})").fetchall())}
        except Exception:
            return rows
        ts_i = col_idx.get("ts_code", 0)
        end_i = col_idx.get("end_date", 2)
        # R3：财务表优先用 f_ann_date（实际公告日），缺失时退回 ann_date
        ann_i = col_idx.get(date_col, col_idx.get("ann_date", 1))
        best = {}
        for row in rows:
            key = (row[ts_i], row[end_i])
            ann = row[ann_i] if ann_i < len(row) else ""
            if key not in best:
                best[key] = row
            else:
                old_ann = best[key][ann_i] if ann_i < len(best[key]) else ""
                if ann and (not old_ann or ann > old_ann):
                    best[key] = row
        return list(best.values())

    def columns(self, table: str) -> list:
        return [r[1] for r in self.con.execute(f"PRAGMA table_info({table})")]
