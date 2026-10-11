# -*- coding: utf-8 -*-
"""L1 数据质检：按日体检。检查项见各函数 docstring。输出 out/qa/<date>.json。"""
import json, os, sys
import numpy as np
import pandas as pd
import sqlite3

from ..data.core import connect_ro, calendar, to_bare, to_suffix, limit_gap_stats

def _vol_ratio_check(con, date):
    """FM bars vs relay daily 的 vol 比值（按日）。比值≈100 → FM 存'股' relay 存'手'。
    比值≈1 → 两者同单位。比值乱 → 单位错乱或数据缺失。"""
    fm = sqlite3.connect("file:D:/stockdb/gpt262/full_market_daily.db?mode=ro", uri=True)
    fmv = pd.read_sql_query(
        "SELECT code, volume FROM bars WHERE date=?", fm, params=[date])
    fm.close()
    if fmv.empty:
        return {"status": "NO_FM_DATA"}
    fmv["bare"] = fmv.code.map(to_bare)
    r = pd.read_sql_query(
        "SELECT ts_code, vol FROM daily WHERE trade_date=?", con, params=[date])
    r["bare"] = r.ts_code.map(to_bare)
    m = fmv.merge(r[["bare","vol"]], on="bare")
    m["vol"] = pd.to_numeric(m.vol, errors="coerce")
    m = m[m.volume > 0].dropna(subset=["vol"])
    m["ratio"] = m.volume / m.vol
    if m.empty:
        return {"status": "NO_OVERLAP"}
    med = float(m.ratio.median())
    if 80 <= med <= 120:
        verdict = "FM_GU_RELAY_SHOU"   # FM 股 / relay 手
    elif 0.8 <= med <= 1.2:
        verdict = "SAME_UNIT"
    else:
        verdict = "MIXED_OR_ERROR"
    n_bad = int(((m.ratio < 80) & (m.ratio > 1.2)).sum())
    return {"median_ratio": round(med, 2), "n_overlap": len(m),
            "n_ambiguous": n_bad, "verdict": verdict}

def _coverage_check(con, date, cal):
    """relay daily 覆盖率：当日有行数 / 前一开市日有行数。"""
    n = con.execute("SELECT COUNT(*) FROM daily WHERE trade_date=?", (date,)).fetchone()[0]
    prev = [d for d in cal if d < date]
    prev_n = con.execute("SELECT COUNT(*) FROM daily WHERE trade_date=?", (prev[-1],)).fetchone()[0] if prev else 0
    return {"n_rows": n, "prev_n_rows": prev_n,
            "drop_pct": round((1 - n / prev_n) * 100, 2) if prev_n else None}

def _duplicate_keys(con, date):
    """daily 表 (ts_code, trade_date) 重复键。"""
    n = con.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT ts_code) FROM daily WHERE trade_date=?", (date,)).fetchone()[0]
    return {"n_dup": n}

def _closeday_write(con, date, cal):
    """休市日写入检查：date 是否为开市日。"""
    is_open = date in set(cal)
    n = con.execute("SELECT COUNT(*) FROM daily WHERE trade_date=?", (date,)).fetchone()[0]
    return {"is_open": is_open, "n_rows": n,
            "status": "OK" if (is_open or n == 0) else "WRITE_ON_CLOSED_DAY"}

def _stk_limit_coverage(con, date):
    """stk_limit 覆盖：该日有行数（若 ≥1000 视为可用）。"""
    n = con.execute("SELECT COUNT(*) FROM stk_limit WHERE trade_date=?", (date,)).fetchone()[0]
    return {"n_rows": n, "usable": n >= 1000}

def _limit_gaps(con, date):
    """涨跌停缺值统计（REVIEW_030 §五.1）：抽样 500 只 × 当日，
    raw_missing=stk_limit 原始缺格，missing_after_fallback=理论价回退后仍缺。"""
    codes = [to_bare(r[0]) for r in con.execute(
        "SELECT ts_code FROM daily WHERE trade_date=? LIMIT 500", (date,))]
    if not codes:
        return {"status": "NO_DAILY_ROWS"}
    st = limit_gap_stats(con, codes, [date])
    return st

def _coverage_gap_detail(con, date):
    """relay daily 覆盖缺口明细（REVIEW_033 §四.4）。
    检出方法（纯 relay 内部）：stk_limit@d 有行而 daily@d 无行 = 无日线（含真停牌）；
    其中**前后相邻交易日 daily 都有行**的（孤立洞）= 可疑 relay 缺口（如 600358@20250317，
    FM 有该日 bar 而 relay daily 缺，正是 L2 比对"仅 v2"396 行的成因）。
    daily_basic 对停牌日也不出数，不能作检出源（实测恒 0）。"""
    cal = calendar(con)
    prev = max((d for d in cal if d < date), default=None)
    nxt = min((d for d in cal if d > date), default=None)
    stk_codes = {to_bare(r[0]) for r in con.execute(
        "SELECT ts_code FROM stk_limit WHERE trade_date=?", (date,))}
    daily_codes = {to_bare(r[0]) for r in con.execute(
        "SELECT ts_code FROM daily WHERE trade_date=?", (date,))}
    gaps = sorted(c for c in (stk_codes - daily_codes)
                  if not c.startswith(("4", "8", "92")))
    prev_codes = ({to_bare(r[0]) for r in con.execute(
        "SELECT ts_code FROM daily WHERE trade_date=?", (prev,))} if prev else set())
    nxt_codes = ({to_bare(r[0]) for r in con.execute(
        "SELECT ts_code FROM daily WHERE trade_date=?", (nxt,))} if nxt else set())
    isolated = [c for c in gaps if c in prev_codes and c in nxt_codes]
    return {"n_stklimit_only": len(gaps),           # 含真停牌
            "n_isolated_gap": len(isolated),        # 前后都有行 → 可疑 relay 缺口
            "isolated_samples": sorted(isolated)[:10]}

def _stock_basic_columns(con, date=None):
    """stock_basic 列完整性（REVIEW_033 §四.4）：应有列缺失/关键列空值统计。
    官方 list_status/delist_date 在 relay 表中不存在（AutoClaw R31 发现）——列缺失即报。"""
    have = {r[1] for r in con.execute("PRAGMA table_info(stock_basic)")}
    want = ["ts_code", "name", "list_date", "list_status", "delist_date", "market", "exchange"]
    missing_cols = [c for c in want if c not in have]
    n = con.execute("SELECT COUNT(*) FROM stock_basic").fetchone()[0]
    n_listdate_empty = con.execute(
        "SELECT COUNT(*) FROM stock_basic WHERE list_date IS NULL OR list_date=''").fetchone()[0]
    return {"n_rows": n, "missing_columns": missing_cols,
            "list_date_empty": n_listdate_empty}

def _fina_update_flag(con, date=None):
    """fina_indicator 版本标记观测（REVIEW_035 §五）：update_flag 0/1/NULL 分布 +
    同 (ts_code,end_date,ann_date) 三键重复组数（v6r10 重拉后双版本并存 → 重复组>0 为预期）。
    重拉完成前 fina_indicator 不作任何结论依据。"""
    have = {r[1] for r in con.execute("PRAGMA table_info(fina_indicator)")}
    if "update_flag" not in have:
        return {"status": "NO_UPDATE_FLAG_COLUMN"}
    dist = {str(k): n for k, n in con.execute(
        "SELECT update_flag, COUNT(*) FROM fina_indicator GROUP BY 1")}
    dup = con.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM fina_indicator "
        "GROUP BY ts_code, end_date, ann_date HAVING COUNT(*)>1)").fetchone()[0]
    return {"flag_dist": dist, "dup_three_key_groups": dup,
            "pit_default": "COALESCE(update_flag,'0')='0'"}

def _freshness_gate(con, date):
    """数据新鲜度门（REVIEW_037 #6）：当日数据的最新日期必须等于当日，否则不出信号。"""
    out = {}
    for tbl, col in (("daily", "trade_date"), ("stk_limit", "trade_date"),
                     ("index_daily", "trade_date"), ("adj_factor", "trade_date")):
        mx = con.execute(f"SELECT MAX({col}) FROM {tbl}").fetchone()[0]
        out[tbl] = str(mx)
    ok = all(v == str(date) for v in out.values())
    return {"max_dates": out, "fresh": ok,
            "status": "OK" if ok else "DATA_STALE"}   # SPEC 3.1：不新鲜 → 今日不推荐


def sentiment_coverage(con, date=None):
    """情绪指标体检（DATA_CONTRACT §9）：当日行存在性、值域、与官方 limit_list_d 涨停数差。"""
    import os
    p = r"D:\stockdb\vinf_factors\out\factor_store\sentiment_v1\sentiment_daily.parquet"
    if not os.path.exists(p):
        return {"status": "NO_STORE"}
    df = pd.read_parquet(p)
    if date is None:
        date = df.date.max()
    row = df[df.date == str(date)]
    if row.empty:
        return {"status": "MISSING_DATE", "date": date, "last": df.date.max()}
    r = row.iloc[0]
    n_ll = con.execute(
        "SELECT COUNT(*) FROM limit_list_d WHERE trade_date=? AND ts_code NOT LIKE '%.BJ' "
        "AND \"limit\"='U'", (str(date),)).fetchone()[0]
    return {"date": date, "limit_up_n": int(r.limit_up_n),
            "limit_list_d_U": n_ll, "diff_vs_official": int(r.limit_up_n) - n_ll,
            "broken_rate_ok": bool(0 <= r.broken_rate <= 1),
            "promo_rate_ok": bool(0 <= r.promo_rate <= 1),
            "amount_all_yi": float(r.amount_all_yi)}


def extra_coverage(con, tables=None):
    """v6r11 新表覆盖体检（任务 3）：行数/起止/覆盖期数；fina 双版本与 block_trade
    dup_seq 观测。返回 {table: {...}}。"""
    from ..data.extra import TABLES
    out = {}
    have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for t, meta in (tables or TABLES).items():
        if t not in have:
            out[t] = {"status": "NOT_IN_DB"}
            continue
        dc = meta["date_col"]
        r = con.execute(f"SELECT COUNT(*), MIN({dc}), MAX({dc}), COUNT(DISTINCT {dc}) "
                        f"FROM [{t}]").fetchone()
        out[t] = {"rows": r[0], "span": f"{r[1]}~{r[2]}", "periods": r[3]}
    # 专项观测
    if "fina_indicator" in have:
        out["fina_indicator"] = {
            "flag_dist": {str(k): n for k, n in con.execute(
                "SELECT update_flag, COUNT(*) FROM fina_indicator GROUP BY 1")},
            "dup_three_key": con.execute(
                "SELECT COUNT(*) FROM (SELECT 1 FROM fina_indicator GROUP BY ts_code,"
                "end_date,ann_date HAVING COUNT(*)>1)").fetchone()[0],
            "pit_default": "COALESCE(update_flag,'0')='0'"}
    if "block_trade" in out:
        out["block_trade"]["dup_seq_dist"] = {str(k): n for k, n in con.execute(
            "SELECT _dup_seq, COUNT(*) FROM block_trade GROUP BY 1 ORDER BY 1 LIMIT 6")}
    return out


def lastpull_coverage(lp_con, relay_con):
    """中转快照库 18 张表覆盖体检（任务 2026-10-06）：行数、起止、覆盖日数、
    缺日明细（相对 relay trade_cal 在该表时间跨度内的开市日）。库冻结于 20260930。"""
    from ..data.lastpull import TABLES
    cal = [r[0] for r in relay_con.execute(
        "SELECT cal_date FROM trade_cal WHERE exchange='SSE' AND is_open=1 ORDER BY cal_date")]
    cal_set = set(cal)
    have_tables = {r[0] for r in lp_con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    out = {}
    for t, meta in TABLES.items():
        if t not in have_tables:                         # 夹具/未完成库：缺表跳过
            continue
        dc = meta["date_col"]
        if not dc:
            n = lp_con.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0]
            out[t] = {"rows": n, "kind": "snapshot(无日期列)"}
            continue
        mn, mx, nd = lp_con.execute(
            f"SELECT MIN({dc}), MAX({dc}), COUNT(DISTINCT {dc}) FROM [{t}]").fetchone()
        days = {str(r[0]) for r in lp_con.execute(
            f"SELECT DISTINCT {dc} FROM [{t}]")}
        expected = sorted(d for d in cal_set if (mn or "0") <= d <= (mx or "0"))
        missing = [d for d in expected if d not in days]
        out[t] = {"rows": lp_con.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0],
                  "span": f"{mn}~{mx}", "days": nd,
                  "expected_days": len(expected),
                  "missing_days": missing[:10], "n_missing": len(missing)}
    return out

def run_daily(con=None, date=None, *, output_dir="out/qa"):
    """运行当日全部检查。返回报告 dict。"""
    if con is None:
        con = connect_ro()
    if date is None:
        import datetime
        date = datetime.date.today().strftime("%Y%m%d")
    cal = calendar(con)
    report = {"date": date}
    report["vol_ratio"] = _vol_ratio_check(con, date)
    report["coverage"] = _coverage_check(con, date, cal)
    report["dup_keys"] = _duplicate_keys(con, date)
    report["closeday"] = _closeday_write(con, date, cal)
    report["stk_limit"] = _stk_limit_coverage(con, date)
    report["limit_gaps"] = _limit_gaps(con, date)
    report["coverage_gap_detail"] = _coverage_gap_detail(con, date)
    report["stock_basic_cols"] = _stock_basic_columns(con, date)
    report["fina_update_flag"] = _fina_update_flag(con, date)
    report["freshness"] = _freshness_gate(con, date)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{date}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report

def run_all(dates, **kw):
    """多日批量。"""
    return [run_daily(date=d, **kw) for d in dates]
