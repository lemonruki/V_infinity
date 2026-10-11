# -*- coding: utf-8 -*-
"""L0 中转快照库 relay_lastpull.db 读取层（REVIEW_029 定由 L0 直读，2026-10-06 实施）。

- **只读**（mode=ro），绝不写入；本库**冻结于 20260930，之后不再更新**（中转已停）。
  今晚 AutoClaw 仍在写 index_global 等新表——本模块只覆盖已完成的 18 张快照表，
  新表（index_global 等）完成后再接。
- 代码统一为平台内部 6 位（股票与板块后缀都剥除：.SZ/.SH/.BJ/.DC/.TI）；
  **北交所一律排除**（股票级表过滤 + 成分表过滤 con_code）。
- dc_member（东财板块成分）**有逐日历史**（20241220 起，含同板同股多快照重拉——
  读取按 `_pulled_at` 最新去重）；**ths_member 只有当前成分快照**（无日期列）——
  用于历史回测有**前视风险**，`ths_members()` 显式 warnings 告警（REVIEW 任务要求）。
- 单位（实测 20261030 抽样，详见 DATA_CONTRACT §8）：moneyflow_ths/ind_* = 万元；
  moneyflow_mkt_dc / dc_daily.amount / hm_detail = 元；dc_daily.vol = 股；
  ths_daily = 同花顺板块指数（.TI，非个股）日线。
"""
import sqlite3
import warnings

import numpy as np
import pandas as pd

LP_PATH = r"D:\stockdb\relay_lastpull.db"

# 表元数据：date_col（None=无日期快照表）、code_col（股票级表的股票列）、desc
TABLES = {
    "dc_daily":          {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "东财板块日线（BK####.DC）"},
    "dc_index":          {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "东财板块指数行情（领涨股/涨跌家数）"},
    "dc_member":         {"date_col": "trade_date", "code_col": "con_code", "stock": True,
                          "desc": "东财板块成分（逐日历史，20241220 起）"},
    "hm_detail":         {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                          "desc": "游资席位明细（元）"},
    "hm_list":           {"date_col": None, "code_col": None, "stock": False,
                          "desc": "游资名录（117 人，快照）"},
    "kpl_concept":       {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "开盘啦概念日行情（涨停数/上涨数）"},
    "kpl_concept_cons":  {"date_col": "trade_date", "code_col": "con_code", "stock": True,
                          "desc": "开盘啦概念成分（逐日）"},
    "limit_cpt_list":    {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                          "desc": "涨停胶囊（连板天梯）"},
    "limit_list_ths":    {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                          "desc": "同花顺涨停名单"},
    "limit_step":        {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                          "desc": "涨停阶梯"},
    "moneyflow_cnt_ths": {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "同花顺概念资金流（万元）"},
    "moneyflow_ind_dc":  {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "东财板块资金流（content_type=行业/概念/地域；万元）"},
    "moneyflow_ind_ths": {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "同花顺行业资金流（万元）"},
    "moneyflow_mkt_dc":  {"date_col": "trade_date", "code_col": None, "stock": False,
                          "desc": "东财全市场资金流（元；日一行）"},
    "moneyflow_ths":     {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                          "desc": "同花顺个股资金流（万元；与主库 moneyflow 同单位、数据商不同）"},
    "report_rc":         {"date_col": "report_date", "code_col": "ts_code", "stock": True,
                          "desc": "研报（评级/盈利预测）"},
    "ths_daily":         {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                          "desc": "同花顺板块指数日线（.TI，非个股）"},
    "ths_member":        {"date_col": None, "code_col": "con_code", "stock": True,
                          "desc": "同花顺板块成分（仅当前快照——历史回测有前视风险）"},
}


def connect_ro_lp(path: str = LP_PATH) -> sqlite3.Connection:
    """只读连接中转快照库。"""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _bare(c):
    return str(c).split(".")[0]


def _is_bj(c):
    c = str(c)
    return c.endswith(".BJ") or c.split(".")[0][:1] in ("4", "8") or c.split(".")[0][:2] == "92"


from functools import lru_cache


@lru_cache(maxsize=1)
def _open_days(cal_path="file:D:/stockdb/tushare_relay.db?mode=ro"):
    """relay trade_cal SSE 开市日集合（进程内缓存；供读取函数默认过滤非交易日行）。"""
    c = sqlite3.connect(cal_path, uri=True)
    days = frozenset(str(r[0]) for r in c.execute(
        "SELECT cal_date FROM trade_cal WHERE exchange='SSE' AND is_open=1"))
    c.close()
    return days


def read(table, start=None, end=None, *, code=None, board=None, content_type=None,
         con: sqlite3.Connection = None, open_only=True, cal_con=None):
    """通用读取：日期区间 + 可选股票(code)/板块(board)/content_type 过滤。
    返回 DataFrame：code 列为 6 位裸码（股票与板块后缀都剥除），数值列自动转 float。
    dc_member 自动按 _pulled_at 最新去重；股票级表排除北交所。

    open_only=True（默认）：date_col=trade_date 的表按 relay trade_cal 开市日过滤
    （ths_daily 实测含 61 个非交易日行，2026-10-06 裁定默认过滤；report_rc 的
    report_date 是发布日语义，不受此过滤）。open_only=False 关闭。"""
    meta = TABLES[table]
    con = con or connect_ro_lp()
    q = f"SELECT * FROM [{table}] WHERE 1=1"
    args = []
    if meta["date_col"]:
        if start:
            q += f" AND {meta['date_col']}>=?"
            args.append(str(start))
        if end:
            q += f" AND {meta['date_col']}<=?"
            args.append(str(end))
    if code is not None and meta["code_col"]:
        from .core import to_suffix
        q += f" AND {meta['code_col']} IN ({','.join('?' * len(code))})"
        args += [to_suffix(str(c)) for c in code]
    if board is not None:
        bcol = "ts_code"
        q += f" AND substr({bcol},1,instr({bcol}||'.','.')-1) IN ({','.join('?' * len(board))})"
        args += [str(b) for b in board]
    if content_type is not None:
        q += " AND content_type=?"
        args.append(content_type)
    df = pd.read_sql_query(q, con, params=args)
    if open_only and meta["date_col"] == "trade_date":
        if cal_con is not None:                            # 测试注入
            days = frozenset(str(r[0]) for r in cal_con.execute(
                "SELECT cal_date FROM trade_cal WHERE exchange='SSE' AND is_open=1"))
        else:
            days = _open_days()
        df = df[df[meta["date_col"]].astype(str).isin(days)]
    if table == "dc_member":                             # 同板同股多快照 → 保最新
        df = df.sort_values("_pulled_at").drop_duplicates(
            subset=["trade_date", "ts_code", "con_code"], keep="last")
    # 代码归一：股票级表 → code；板块型表（code 即板块码）→ board
    if meta["code_col"] and meta["code_col"] in df.columns:
        col = "board" if not meta.get("stock") else "code"
        df[col] = df[meta["code_col"]].map(_bare)
    if "ts_code" in df.columns and meta["code_col"] != "ts_code":
        df["board"] = df["ts_code"].map(_bare)
    if meta.get("stock") and "code" in df:
        df = df[~df["code"].map(_is_bj)]
    for c in df.columns:                                 # 数值列转 float（TEXT 存储）
        if c.startswith("_") or c in ("code", "board", "name", "con_name", "ts_name",
                                      "hm_name", "desc", "industry", "lead_stock",
                                      "leading_code", "classify", "report_title",
                                      "report_type", "org_name", "author_name", "rating",
                                      "quarter", "lu_desc", "tag", "status", "market_type",
                                      "content_type", "up_stat", "idx_type", "level",
                                      "leading", "category"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


# ---------------- 语义便捷函数 ----------------

def dc_members(date, con: sqlite3.Connection = None):
    """东财板块成分（按日期取**当时**成分，PIT 安全；dc_member 逐日历史 20241220 起）。
    返回 DataFrame[board, code, con_name]——dc_member 的 name 列即股票名
    （板块名不在本表，在 dc_index/kpl_concept）。"""
    df = read("dc_member", date, date, con=con)
    return df[["board", "code", "name"]].rename(columns={"name": "con_name"})


def ths_members(warn=True, con: sqlite3.Connection = None):
    """同花顺板块成分——**仅当前快照，无日期维度**。
    用于历史回测有前视风险（今天的成分≠历史当日成分），默认 warnings 显式告警
    （任务要求）。返回 DataFrame[board, code, con_name]。"""
    if warn:
        warnings.warn("ths_member 只有当前成分快照（无逐日历史）：用于历史回测存在前视风险，"
                      "历史口径请用 dc_member（逐日）。", stacklevel=2)
    df = read("ths_member", con=con)
    return df[["board", "code", "con_name"]]


def kpl_members(date, con: sqlite3.Connection = None):
    """开盘啦概念成分（按日期，kpl_concept_cons 逐日）。"""
    df = read("kpl_concept_cons", date, date, con=con)
    return df[["code", "name", "con_name"]]


def moneyflow_ths(codes=None, start=None, end=None, con: sqlite3.Connection = None):
    """同花顺个股资金流（万元；与主库 moneyflow 同单位、数据商口径差异见 DATA_CONTRACT §8）。"""
    return read("moneyflow_ths", start, end, code=codes, con=con)


def moneyflow_ind_dc(content_type="行业", start=None, end=None, con: sqlite3.Connection = None):
    """东财板块资金流（万元；content_type=行业/概念/地域）。
    与主库 moneyflow 的关系：主库是**个股**资金流（ts_code=股票）；本表是**板块聚合**。"""
    return read("moneyflow_ind_dc", start, end, content_type=content_type, con=con)
