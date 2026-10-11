# -*- coding: utf-8 -*-
"""收盘日报（EMAIL_POLICY 第一节 close_report；REVIEW_085 一）。

16:00 左右发，内容：大盘、全市场、持仓表现、系统状态、固定说明。
板块数据等 sw_daily 接上以后再加（周六），现在写"板块数据周末接入"。
"""
import os
import sqlite3

from vinf.timeutil import now_cn

# 复用 notify 的发信闸门和辅助函数
from .notify import (_send_email, _system_status_line, FIXED_DISCLAIMER,
                     _holdings_today)


def _index_today(con, today):
    """大盘指数涨跌幅。返回 [(名称, 收盘, 涨跌幅%), ...]。"""
    idx = [("上证指数", "000001.SH"), ("深证成指", "399001.SZ"),
           ("沪深300", "000300.SH"), ("创业板指", "399006.SZ")]
    out = []
    for name, code in idx:
        r = con.execute(
            "SELECT close FROM index_daily WHERE ts_code=? AND trade_date=?",
            (code, today)).fetchone()
        prev = con.execute(
            "SELECT close FROM index_daily WHERE ts_code=? AND trade_date<? "
            "ORDER BY trade_date DESC LIMIT 1", (code, today)).fetchone()
        if r and prev:
            close, pc = float(r[0]), float(prev[0])
            chg = (close / pc - 1) * 100 if pc else 0
            out.append((name, close, chg))
        else:
            out.append((name, None, None))
    return out


def _market_breadth(con, today):
    """全市场：成交额 + 涨跌停家数。"""
    total_amt = con.execute(
        "SELECT SUM(CAST(amount AS REAL)) FROM daily WHERE trade_date=?",
        (today,)).fetchone()[0] or 0
    # 涨跌停（一分钱容差，REVIEW_079 口径）
    up = con.execute("""
        SELECT COUNT(*) FROM daily d JOIN stk_limit s
        ON d.ts_code=s.ts_code AND d.trade_date=s.trade_date
        WHERE d.trade_date=? AND CAST(d.close AS REAL) >= CAST(s.up_limit AS REAL) - 0.01
    """, (today,)).fetchone()[0]
    dn = con.execute("""
        SELECT COUNT(*) FROM daily d JOIN stk_limit s
        ON d.ts_code=s.ts_code AND d.trade_date=s.trade_date
        WHERE d.trade_date=? AND CAST(d.close AS REAL) <= CAST(s.down_limit AS REAL) + 0.01
    """, (today,)).fetchone()[0]
    return total_amt / 1e9, up, dn    # 万亿（amount 列千元→万亿=÷1e9）


def build_body(preview=False):
    """生成收盘日报正文。preview=True 时不发信。"""
    today = now_cn().strftime("%Y%m%d")
    con = sqlite3.connect("file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)

    lines = ["V∞ 收盘日报", f"{now_cn().strftime('%F %T')}", ""]

    # 大盘
    lines.append("大盘：")
    for name, close, chg in _index_today(con, today):
        if close:
            lines.append(f"  {name}: {close:.2f} ({chg:+.2f}%)")
        else:
            lines.append(f"  {name}: 数据待更新")
    lines.append("")

    # 全市场
    amt_tn, n_up, n_dn = _market_breadth(con, today)
    lines.append(f"全市场：成交额 {amt_tn:.2f} 万亿；涨停 {n_up} 家，跌停 {n_dn} 家")
    lines.append("")

    # 持仓
    lines.append("持仓表现：")
    lines.extend(_holdings_today())
    lines.append("")

    # 板块（等 sw_daily）
    lines.append("板块数据周末接入")
    lines.append("")

    # 系统状态
    lines.append(_system_status_line())
    lines.append(FIXED_DISCLAIMER)
    con.close()
    return "\n".join(lines)


def send_close_report():
    """16:00 发送收盘日报。"""
    body = build_body()
    return _send_email("收盘日报", body, "一般", sender="close_report")
