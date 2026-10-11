# -*- coding: utf-8 -*-
"""个股诊断 v2（SPEC 3.3b；REVIEW 后任务 1，2026-10-06）。

v1 基础上接入：fina_indicators（带 update_flag 风险标记）、disclosure_date（下次披露日）、
pledge_stat（质押比例与变化）、share_float（未来 90 天解禁）、block_trade（近 30 日大宗，
含折溢价；**统计不去重**）、hsgt_top10、margin_detail（融资余额与变化）、市场情绪指标、
Regime5。新闻部分等采集上线后接入（news 占位）。
CLI：scripts/diagnose.py <代码> → markdown 报告。
"""
import json
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

from ..data.core import (connect_ro, to_suffix, fina_indicators,
                         benchmark_index)
from ..data.extra import read_extra
from .schema import DiagnosisReport

SENT_P = r"D:\stockdb\vinf_factors\out\factor_store\sentiment_v1\sentiment_daily.parquet"
A1016_P = r"D:\stockdb\vinf_factors\out\factor_store\a1016_inputs"


def _days_before(ymd, n):
    y, m, d = int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])
    d -= n
    while d <= 0:
        m -= 1
        d += 30
    return f"{y:04d}{m:02d}{d:02d}"


def _days_after(ymd, n):
    y, m, d = int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])
    d += n
    while d > 30:
        m += 1
        d -= 30
        if m > 12:
            y, m = y + 1, 1
    return f"{y:04d}{m:02d}{d:02d}"


def diagnose(code: str, con: sqlite3.Connection = None, asof: str = None) -> DiagnosisReport:
    """code=6 位。返回 SPEC 3.3b 固定格式（to_dict 可 JSON 化）。"""
    con = con or connect_ro()
    ts = to_suffix(code)
    if ts.endswith(".BJ"):
        raise ValueError("北交所不在诊断范围（用户决定）")
    asof = asof or con.execute("SELECT MAX(trade_date) FROM daily").fetchone()[0]
    r = DiagnosisReport(code=code, name="", asof=asof)

    # ---- 基本信息 ----
    from ..data.core import stock_list
    sl = stock_list(con)
    me_sl = sl[sl.bare == code]
    ld = str(me_sl.iloc[0].list_date) if len(me_sl) else ""
    nc = con.execute(
        "SELECT name FROM namechange WHERE ts_code=? AND ? BETWEEN start_date "
        "AND CASE WHEN end_date IS NULL OR end_date='' THEN '99999999' ELSE end_date END",
        (ts, asof)).fetchone()
    cur_name = nc[0] if nc else (str(me_sl.iloc[0]["name"]) if len(me_sl) else "")
    from vinf.data.st import is_st as _is_st
    is_st = _is_st(cur_name or "")
    mv = con.execute(
        "SELECT total_mv, circ_mv, turnover_rate FROM daily_basic WHERE ts_code=? "
        "AND trade_date=?", (ts, asof)).fetchone()
    ind = con.execute(
        "SELECT l1_name FROM index_member_all WHERE ts_code=?", (ts,)).fetchone()
    age_days = (int(asof[:4]) * 372 + int(asof[4:6]) * 31 + int(asof[6:8])) - \
               (int(ld[:4]) * 372 + int(ld[4:6]) * 31 + int(ld[6:8])) if ld else None
    r.name = cur_name
    r.basic = {"name": cur_name, "industry_sw_l1": ind[0] if ind else None,
               "total_mv_yi": float(mv[0]) / 1e4 if mv and mv[0] else None,
               "circ_mv_yi": float(mv[1]) / 1e4 if mv and mv[1] else None,
               "list_date": ld, "listed_days": age_days, "is_st": is_st}

    # ---- 价格与量能 ----
    df = pd.read_sql_query(
        "SELECT trade_date, open, high, low, close, pre_close, vol, amount FROM daily "
        "WHERE ts_code=? AND trade_date<=? ORDER BY trade_date DESC LIMIT 60",
        con, params=[ts, asof]).iloc[::-1].reset_index(drop=True)
    for c in ("open", "high", "low", "close", "pre_close", "vol", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    idx = pd.read_sql_query(
        "SELECT trade_date, close FROM index_daily WHERE ts_code='399001.SZ' AND "
        "trade_date<=? ORDER BY trade_date DESC LIMIT 61", con, params=[asof])
    idx["close"] = pd.to_numeric(idx.close, errors="coerce")
    c = df.close.to_numpy()
    r.price_volume = {
        "last_close": float(c[-1]),
        "ret_5d": float(c[-1] / c[-6] - 1) if len(c) >= 6 else None,
        "ret_20d": float(c[-1] / c[-21] - 1) if len(c) >= 21 else None,
        "hi_60": float(df.high.max()), "lo_60": float(df.low.min()),
        "ma20": float(df.close.tail(20).mean()) if len(df) >= 20 else None,
        "ma60": float(c.mean()),
        "rel_vs_index_20d": (float(c[-1] / c[max(0, len(c) - 21)] - 1) -
                             float(idx.close.iloc[0] / idx.close.iloc[-1] - 1))
        if len(idx) >= 2 else None,
        "turnover_rate": float(mv[2]) if mv and mv[2] else None,
        "amount_yi": float(df.amount.iloc[-1]) * 1000 / 1e8,
        "dist_to_hi60_pct": float(c[-1] / df.high.max() - 1)}
    lp = con.execute(
        "SELECT up_limit, down_limit FROM stk_limit WHERE ts_code=? AND trade_date=?",
        (ts, asof)).fetchone()
    if lp and len(df):
        r.price_volume["dist_to_limit_up_pct"] = float(float(lp[0]) / float(df.close.iloc[-1]) - 1)
        r.price_volume["dist_to_limit_dn_pct"] = float(float(lp[1]) / float(df.close.iloc[-1]) - 1)

    # ---- 因子与信号 ----
    if os.path.isdir(A1016_P):
        p = os.path.join(A1016_P, f"year={asof[:4]}", "data.parquet")
        if os.path.exists(p):
            xs = pd.read_parquet(p)
            xs = xs[xs.date == asof]
            me = xs[xs.code == code]
            if len(me):
                f = me.iloc[0]
                r.factors = {"in_a1016_inputs": True,
                             "a101_6": float(f.a101_6) if pd.notna(f.a101_6) else None,
                             "ret63": float(f.ret63) if pd.notna(f.ret63) else None,
                             "rsi14": float(f.rsi14) if pd.notna(f.rsi14) else None,
                             "rank_a101_6": int((xs.a101_6 > (f.a101_6 if pd.notna(f.a101_6) else -9e9)).sum() + 1),
                             "n_cross": int(len(xs))}
            else:
                r.factors = {"in_a1016_inputs": False,
                             "reason": "当日无截面（停牌/上市不足/被 64 槽规则剔除）"}

    # ---- 市场环境（Regime5 + 情绪）----
    from ..strategies.regime5 import ref_label
    cl = idx.close.tolist()[::-1]
    lab, env, hv, det = ref_label(cl)
    r.market_env = {"regime5": lab, "close_399001": float(cl[-1]) if cl else None}
    if os.path.exists(SENT_P):
        s = pd.read_parquet(SENT_P)
        row_s = s[s.date == asof]
        if len(row_s):
            row_s = row_s.iloc[0]
            r.market_env.update({"limit_up_n": int(row_s.limit_up_n),
                                 "limit_down_n": int(row_s.limit_down_n),
                                 "broken_rate": float(row_s.broken_rate),
                                 "streak_max": int(row_s.streak_max),
                                 "promo_rate": float(row_s.promo_rate),
                                 "amount_all_yi": float(row_s.amount_all_yi)})

    # ---- 基本面（fina v2 口径，带 flag）+ 下次披露日 ----
    fi = fina_indicators(con, codes=[code], asof=asof,
                         columns=("eps", "roe", "netprofit_yoy", "or_yoy"))
    if len(fi):
        last = fi.iloc[-1]
        r.basic["fina_latest"] = {
            "end_date": str(last.end_date), "ann_date": str(last.ann_date),
            "eps": None if pd.isna(last.eps) else float(last.eps),
            "roe": None if pd.isna(last.roe) else float(last.roe),
            "netprofit_yoy": None if pd.isna(last.netprofit_yoy) else float(last.netprofit_yoy),
            "update_flag": str(last.update_flag),
            "flag_warning": "1=可能为公告日后更正值（更正时间不可知）" if str(last.update_flag) == "1" else ""}
    dd = con.execute(
        "SELECT end_date, pre_date, actual_date FROM disclosure_date WHERE ts_code=? "
        "AND (actual_date IS NULL OR actual_date='') AND end_date>=? "
        "ORDER BY end_date LIMIT 1", (ts, asof)).fetchone()
    if dd is None:
        dd = con.execute(
            "SELECT end_date, pre_date, actual_date FROM disclosure_date WHERE ts_code=? "
            "ORDER BY end_date DESC LIMIT 1", (ts,)).fetchone()
    if dd:
        r.basic["next_disclosure"] = {"end_date": str(dd[0]), "pre_date": str(dd[1] or ""),
                                      "actual_date": str(dd[2] or "")}

    # ---- 质押（比例与变化）----
    pl = read_extra("pledge_stat", codes=[code], con=con).sort_values("end_date")
    if len(pl):
        last2 = pl.iloc[-1]
        prev2 = pl.iloc[-2] if len(pl) >= 2 else None
        r.risks_pledge = {"end_date": str(last2.end_date),
                          "pledge_ratio": float(last2.pledge_ratio) if pd.notna(last2.pledge_ratio) else None,
                          "delta": (float(last2.pledge_ratio) - float(prev2.pledge_ratio))
                          if prev2 is not None and pd.notna(last2.pledge_ratio) and pd.notna(prev2.pledge_ratio) else None}

    # ---- 未来 90 天解禁 ----
    sf = read_extra("share_float", codes=[code], con=con)
    sf["float_date"] = sf.float_date.astype(str)
    sf = sf[(sf.float_date > asof) & (sf.float_date <= _days_after(asof, 90))]
    if len(sf):
        r.risks_float = [{"float_date": str(x.float_date),
                          "float_share_yi": float(x.float_share) / 1e4
                          if pd.notna(x.float_share) else None,
                          "float_ratio_pct": float(x.float_ratio) if pd.notna(x.float_ratio) else None}
                         for _, x in sf.iterrows()]

    # ---- 近 30 日大宗（含折溢价；不去重）----
    bt = read_extra("block_trade", _days_before(asof, 30), asof, codes=[code], con=con)
    if len(bt):
        px_last = float(df.close.iloc[-1])
        r.events["block_trades_30d"] = {
            "n": int(len(bt)), "amount_wan": float(bt.amount.sum()),
            "avg_premium_pct": float((bt.price / px_last - 1).mean() * 100)}

    # ---- 港股通十大 / 融资余额 ----
    hg = read_extra("hsgt_top10", _days_before(asof, 30), asof, codes=[code], con=con)
    if len(hg):
        r.events["hsgt_top10_30d"] = {"n_days": int(hg.trade_date.nunique()),
                                      "net_amount_wan": float(hg.net_amount.sum())}
    md = pd.read_sql_query(
        "SELECT trade_date, rzye FROM margin_detail WHERE ts_code=? AND trade_date>=? "
        "AND trade_date<=? ORDER BY trade_date", con,
        params=[ts, _days_before(asof, 10), asof])
    if len(md):
        md["rzye"] = pd.to_numeric(md.rzye, errors="coerce")
        r.events["margin"] = {"rzye_last_yi": float(md.rzye.iloc[-1]) / 1e8,
                              "rzye_delta_10d_yi": float(md.rzye.iloc[-1] - md.rzye.iloc[0]) / 1e8}

    # ---- 近期公告（namechange）----
    ann = []
    for d, nm2 in con.execute(
            "SELECT end_date, name FROM namechange WHERE ts_code=? AND end_date>=? "
            "ORDER BY end_date DESC LIMIT 5", (ts, _days_before(asof, 60))):
        ann.append({"date": str(d), "type": "名称变更", "title": nm2})
    r.events.setdefault("announcements", ann)

    # ---- 风险提示（规则生成）----
    risks = []
    if is_st:
        risks.append("ST/风险警示股（默认排除口径）")
    if r.basic.get("listed_days") and r.basic["listed_days"] < 375:
        risks.append(f"上市未满一年（{r.basic['listed_days']} 天）")
    if r.price_volume.get("amount_yi") is not None and r.price_volume["amount_yi"] < 0.3:
        risks.append("日成交额低于 3000 万（流动性不足）")
    susp = con.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM daily WHERE trade_date IN "
        "(SELECT trade_date FROM index_daily WHERE ts_code='399001.SZ' AND trade_date<=? "
        "ORDER BY trade_date DESC LIMIT 10) AND ts_code=?)", (asof, ts)).fetchone()[0]
    if susp < 10:
        risks.append(f"近 10 个交易日有 {10 - susp} 日无行情（停牌）")
    pr = getattr(r, "risks_pledge", {}).get("pledge_ratio")
    if pr is not None and pr > 30:
        risks.append(f"股权质押比例 {pr:.1f}%（>30%，经验阈值，未经检验）")
    if getattr(r, "risks_float", None):
        tot = sum(x.get("float_ratio_pct") or 0 for x in r.risks_float)
        if tot > 5:
            risks.append(f"未来 90 天解禁比例合计 {tot:.1f}%（>5%，经验阈值，未经检验）")
    bt_prem = r.events.get("block_trades_30d", {}).get("avg_premium_pct")
    if bt_prem is not None and bt_prem < -5:
        risks.append(f"近 30 日大宗折价均值 {bt_prem:.1f}%（<-5%，经验阈值，未经检验）")
    r.risks = risks

    # ---- 结论（规则 v2）----
    if is_st:
        action, why = "观望", "ST 股（默认排除口径）"
    elif r.factors.get("in_a1016_inputs") and r.factors.get("a101_6") is not None \
            and r.factors["rank_a101_6"] <= 20 and lab in ("Strong", "Recovery"):
        action = "买入"
        why = f"A101_6 全市场第 {r.factors['rank_a101_6']} 名且市场状态 {lab}"
    elif lab in ("Panic", "Weak") and r.market_env.get("broken_rate", 0) > 0.45:
        action, why = "观望", "市场状态弱且炸板率高（情绪冰点口径）"
    else:
        action, why = "观望", "未命中任何已注册策略的买入条件"
    c_last = r.price_volume.get("last_close")
    r.conclusion = {"action": action, "reason": why,
                    "buy_range": [round(c_last * 0.99, 2), round(c_last * 1.02, 2)]
                    if action == "买入" and c_last else None,
                    "stop_loss": round(c_last * 0.92, 2) if action == "买入" and c_last else None,
                    "max_hold_days": 10 if action == "买入" else None,
                    "wait_condition": None if action == "买入" else why,
                    "note": "结论仅代表系统依据现有数据的判断（数据日期 " + asof + "）"}
    if con is None:
        con.close()
    return r


def to_markdown(r: DiagnosisReport) -> str:
    """3.3b 固定格式 → markdown（语言模型成文的素材基础；数值全部来自数据）。"""
    d = r.to_dict()
    L = []
    L.append(f"# 个股诊断：{d['code']} {d['name']}（数据日期 {d['asof']}）")
    b = d["basic"]
    L.append("\n## 基本信息")
    L.append(f"- 申万一级行业：{b.get('industry_sw_l1')}｜总市值 {b.get('total_mv_yi'):.0f} 亿｜"
             f"流通 {b.get('circ_mv_yi'):.0f} 亿｜上市 {b.get('listed_days')} 天｜"
             f"{'**ST**' if b.get('is_st') else '非 ST'}")
    if b.get("fina_latest"):
        f = b["fina_latest"]
        L.append(f"- 最新财报：{f['end_date']}（披露 {f['ann_date']}，EPS {f['eps']}，"
                 f"ROE {f['roe']}，净利同比 {f['netprofit_yoy']}，update_flag={f['update_flag']}"
                 f"{(' ⚠' + f['flag_warning']) if f['flag_warning'] else ''}）")
    if b.get("next_disclosure"):
        n = b["next_disclosure"]
        L.append(f"- 下次披露：报告期 {n['end_date']}，预约 {n['pre_date'] or '未知'}")
    pv = d["price_volume"]
    L.append("\n## 价格与量能")
    L.append(f"- 收盘 {pv['last_close']}｜5日 {pv['ret_5d']:+.1%}｜20日 {pv['ret_20d']:+.1%}｜"
             f"相对大盘20日 {pv['rel_vs_index_20d']:+.1%}")
    L.append(f"- 60日高低 {pv['hi_60']}/{pv['lo_60']}｜MA20 {pv['ma20']:.2f}｜"
             f"距涨停 {pv.get('dist_to_limit_up_pct', float('nan')):+.1%}｜"
             f"距跌停 {pv.get('dist_to_limit_dn_pct', float('nan')):+.1%}")
    L.append(f"- 换手 {pv['turnover_rate']}%｜成交额 {pv['amount_yi']:.2f} 亿")
    fc = d["factors"]
    L.append("\n## 因子与信号")
    if fc.get("in_a1016_inputs"):
        L.append(f"- A101_6={fc['a101_6']:.4f}（全市场第 {fc['rank_a101_6']}/{fc['n_cross']}）｜"
                 f"RSI14 {fc['rsi14']:.1f}｜ret63 {fc['ret63']:+.1%}")
    else:
        L.append(f"- 当日不在因子截面：{fc.get('reason')}")
    env = d["market_env"]
    L.append("\n## 市场环境")
    L.append(f"- Regime5：**{env.get('regime5')}**｜涨停 {env.get('limit_up_n')} 家｜"
             f"跌停 {env.get('limit_down_n')} 家｜炸板率 {env.get('broken_rate', 0):.0%}｜"
             f"连板高度 {env.get('streak_max')}｜晋级率 {env.get('promo_rate', 0):.0%}｜"
             f"两市成交 {env.get('amount_all_yi', 0):.0f} 亿")
    L.append("\n## 事件与资金")
    ev = d["events"]
    if ev.get("block_trades_30d"):
        x = ev["block_trades_30d"]
        L.append(f"- 大宗（30日，未去重）：{x['n']} 笔 {x['amount_wan']:.0f} 万元，"
                 f"折溢价均值 {x['avg_premium_pct']:+.1f}%")
    if ev.get("hsgt_top10_30d"):
        x = ev["hsgt_top10_30d"]
        L.append(f"- 港股通十大上榜（30日）：{x['n_days']} 天，净额 {x['net_amount_wan']:.0f} 万元")
    if ev.get("margin"):
        x = ev["margin"]
        L.append(f"- 融资余额 {x['rzye_last_yi']:.2f} 亿（10日变化 {x['rzye_delta_10d_yi']:+.2f} 亿）")
    pr = getattr(r, "risks_pledge", None)
    if pr:
        L.append(f"- 质押比例 {pr['pledge_ratio']}%（期末 {pr['end_date']}"
                 f"{'，变化 ' + format(pr['delta'], '+.1f') + 'pp' if pr['delta'] is not None else ''}）")
    fl = getattr(r, "risks_float", None)
    if fl:
        L.append("- 未来 90 天解禁：" + "；".join(
            f"{x['float_date']} {x['float_ratio_pct']:.1f}%" for x in fl))
    L.append("\n## 风险提示")
    L.extend(f"- {x}" for x in d["risks"]) if d["risks"] else L.append("- 无规则触发的风险项")
    L.append("\n## 结论")
    cc = d["conclusion"]
    L.append(f"- **{cc['action']}**——{cc['reason']}")
    if cc["action"] == "买入":
        L.append(f"- 买点区间 {cc['buy_range']}｜止损 {cc['stop_loss']}｜"
                 f"持有期上限 {cc['max_hold_days']} 个交易日")
    else:
        L.append(f"- 等待条件：{cc['wait_condition']}")
    L.append(f"\n> {cc['note']}")
    return "\n".join(L)
