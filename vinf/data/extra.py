# -*- coding: utf-8 -*-
"""L0 v6r11a/b 新表读取层（任务 3，2026-10-06）。全部只读 relay，TEXT 数值自动转 float。

关键口径：
- fina_indicator：v6r11a 重拉后**0/1 双版本并存**（实测 321,293 行、三键重复组 123,967），
  一律用 core.fina_indicators()（默认 COALESCE(update_flag,'0')='0' 原始披露版）；
- pledge_stat：**逐股逐期**（v6r11 键 ts_code+end_date，实测 174 万行）；
- block_trade：**_dup_seq=同(代码,日,价,量,买,卖)席位组合的第几笔**（实测 0=366,683 /
  ≥1=33,093，同键组 22,429）——**统计笔数与金额时不得去重**；
- share_float：v6r11 键补 share_type（664 万行）；
- fut_daily：v6r11b 后落库（当前不存在，届时接入）。
"""
import sqlite3

import pandas as pd

from .core import to_suffix, to_bare

# 表元数据：date_col / code_col / 备注（DATA_CONTRACT §10 详表）
TABLES = {
    "express":        {"date_col": "ann_date", "code_col": "ts_code", "stock": True,
                       "desc": "业绩快报（万元/元以实测列为准）"},
    "pledge_stat":    {"date_col": "end_date", "code_col": "ts_code", "stock": True,
                       "desc": "股权质押（逐股逐期，v6r11）"},
    "disclosure_date": {"date_col": "ann_date", "code_col": "ts_code", "stock": True,
                        "desc": "披露计划（pre_date 预约 / actual_date 实际；v6r11b 后完整）"},
    "cn_cpi":         {"date_col": "month", "code_col": None, "stock": False, "desc": "CPI（月）"},
    "cn_ppi":         {"date_col": "month", "code_col": None, "stock": False, "desc": "PPI（月，31 列分项）"},
    "cn_m":           {"date_col": "month", "code_col": None, "stock": False, "desc": "货币供应（M0/M1/M2）"},
    "sf_month":       {"date_col": "month", "code_col": None, "stock": False, "desc": "财政收支（月）"},
    "cn_pmi":         {"date_col": "month", "code_col": None, "stock": False,
                       "desc": "PMI 宽表 65 列（字段字典见 PMI_DICT）"},
    "shibor":         {"date_col": "date", "code_col": None, "stock": False, "desc": "SHIBOR（日，on~1y）"},
    "shibor_lpr":     {"date_col": "date", "code_col": None, "stock": False, "desc": "LPR（1y/5y）"},
    "margin":         {"date_col": "trade_date", "code_col": None, "stock": False,
                       "desc": "融资融券（按 exchange_id 汇总，rzrq 单位元）"},
    "moneyflow_hsgt": {"date_col": "trade_date", "code_col": None, "stock": False,
                       "desc": "沪深港通资金流（north/south 亿元）"},
    "hsgt_top10":     {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                       "desc": "港股通十大成交股"},
    "fund_share":     {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                       "desc": "场内基金份额（亿份）"},
    "fund_daily":     {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                       "desc": "场内基金日线"},
    "fut_daily":      {"date_col": "trade_date", "code_col": "ts_code", "stock": False,
                       "desc": "期货日线（v6r11b 后落库，当前不存在）"},
    "share_float":    {"date_col": "ann_date", "code_col": "ts_code", "stock": True,
                       "desc": "限售解禁（v6r11 键补 share_type）"},
    "block_trade":    {"date_col": "trade_date", "code_col": "ts_code", "stock": True,
                       "desc": "大宗交易（_dup_seq 见模块头——统计不去重）"},
}

# cn_pmi 字段字典（tushare 官方文档 doc_id=325，61 字段；生产 65 列=month+64，
# 官方字典未列的 4 列标注待数据侧确认）
PMI_DOC_FIELDS = {
    "month": "月份YYYYMM", "pmi010000": "制造业PMI",
    "pmi010100": "制造业PMI:企业规模/大型企业", "pmi010200": "制造业PMI:企业规模/中型企业",
    "pmi010300": "制造业PMI:企业规模/小型企业",
    "pmi010400": "制造业PMI:构成指数/生产指数", "pmi010401": "生产指数:大型企业",
    "pmi010402": "生产指数:中型企业", "pmi010403": "生产指数:小型企业",
    "pmi010500": "制造业PMI:构成指数/新订单指数", "pmi010501": "新订单指数:大型企业",
    "pmi010502": "新订单指数:中型企业", "pmi010503": "新订单指数:小型企业",
    "pmi010600": "制造业PMI:构成指数/供应商配送时间指数", "pmi010601": "供应商配送:大型企业",
    "pmi010602": "供应商配送:中型企业", "pmi010603": "供应商配送:小型企业",
    "pmi010700": "制造业PMI:构成指数/原材料库存指数", "pmi010701": "原材料库存:大型企业",
    "pmi010702": "原材料库存:中型企业", "pmi010703": "原材料库存:小型企业",
    "pmi010800": "制造业PMI:构成指数/从业人员指数", "pmi010801": "从业人员:大型企业",
    "pmi010802": "从业人员:中型企业", "pmi010803": "从业人员:小型企业",
    "pmi010900": "制造业PMI:其他/新出口订单", "pmi011000": "制造业PMI:其他/进口",
    "pmi011100": "制造业PMI:其他/采购量", "pmi011200": "制造业PMI:其他/主要原材料购进价格",
    "pmi011300": "制造业PMI:其他/出厂价格", "pmi011400": "制造业PMI:其他/产成品库存",
    "pmi011500": "制造业PMI:其他/在手订单", "pmi011600": "制造业PMI:其他/生产经营活动预期",
    "pmi011700": "制造业PMI:分行业/装备制造业", "pmi011800": "制造业PMI:分行业/高技术制造业",
    "pmi011900": "制造业PMI:分行业/基础原材料制造业", "pmi012000": "制造业PMI:分行业/消费品制造业",
    "pmi020100": "非制造业PMI:商务活动", "pmi020101": "商务活动:建筑业", "pmi020102": "商务活动:服务业",
    "pmi020200": "非制造业PMI:新订单指数", "pmi020201": "新订单:建筑业", "pmi020202": "新订单:服务业",
    "pmi020300": "非制造业PMI:投入品价格指数", "pmi020301": "投入品价格:建筑业",
    "pmi020302": "投入品价格:服务业", "pmi020400": "非制造业PMI:销售价格指数",
    "pmi020401": "销售价格:建筑业", "pmi020402": "销售价格:服务业",
    "pmi020500": "非制造业PMI:从业人员指数", "pmi020501": "从业人员:建筑业",
    "pmi020502": "从业人员:服务业", "pmi020600": "非制造业PMI:业务活动预期指数",
    "pmi020601": "业务活动预期:建筑业", "pmi020602": "业务活动预期:服务业",
    "pmi020700": "非制造业PMI:新出口订单", "pmi020800": "非制造业PMI:在手订单",
    "pmi020900": "非制造业PMI:存货", "pmi021000": "非制造业PMI:供应商配送时间",
    "pmi030000": "中国综合PMI:产出指数",
}


def read_extra(table, start=None, end=None, *, codes=None, con: sqlite3.Connection = None,
               dedup=False):
    """v6r11 新表通用读取。codes=6 位列表（股票级表）；返回 DataFrame（code 列 6 位、
    北交所排除、数值转 float）。**dedup 默认 False——block_trade 等统计不得去重**
    （_dup_seq 就是为此设计的；dedup=True 仅诊断用）。"""
    meta = TABLES[table]
    con = con or sqlite3.connect("file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    q = f"SELECT * FROM [{table}] WHERE 1=1"
    args = []
    if meta["date_col"]:
        if start:
            q += f" AND {meta['date_col']}>=?"
            args.append(str(start))
        if end:
            q += f" AND {meta['date_col']}<=?"
            args.append(str(end))
    if codes is not None and meta["code_col"]:
        ph = ",".join("?" * len(codes))
        q += f" AND {meta['code_col']} IN ({ph})"
        args += [to_suffix(str(c)) for c in codes]
    df = pd.read_sql_query(q, con, params=args)
    if meta["code_col"] and meta["code_col"] in df.columns:
        df["code"] = df[meta["code_col"]].map(to_bare)
        if meta.get("stock"):
            df = df[~df["code"].str.startswith(("4", "8", "92"))]
    for c in df.columns:
        if c in ("code", "name", "ts_code", "_dup_seq", "exchange_id", "market",
                 "fund_type", "holder_name", "share_type", "buyer", "seller"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


_AUDIT_COLS = {"ID": "审计列", "CREATE_BY": "审计列", "CREATE_TIME": "审计列",
               "UPDATE_BY": "审计列", "UPDATE_TIME": "审计列"}


def pmi_field_dict(con: sqlite3.Connection = None):
    """cn_pmi 字段字典：生产列为**大写**（PMI010000/MONTH/ID…），官方文档小写——
    按小写对照；审计列（ID/CREATE_BY/…）标注；官方未列者标'待数据侧确认'。
    生产 65 列 = 官方 60 个 PMI 指标 + MONTH + 5 审计列。"""
    con = con or sqlite3.connect("file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(cn_pmi)")]
    d = {}
    for c in cols:
        if c in _AUDIT_COLS:
            d[c] = "审计列（v6r11 拉取戳）"
        else:
            d[c] = PMI_DOC_FIELDS.get(c.lower(), "官方字典未列（待数据侧确认）")
    return d
