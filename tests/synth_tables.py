# -*- coding: utf-8 -*-
"""C3a 合成原始表（sqlite，列名照 docs/SCHEMA.md，全 TEXT），并模拟发布延迟。

每行多一列 _pub（'YYYYMMDD HHMM'，真实发布时刻）。真实库没有这一列，PITGrids 也不读它；
测试用 snapshot_db 按“决策时刻之前已发布”截取快照，复现当时库里能看到的内容。

模拟的延迟：
- daily_basic：t 日 17:30 入库（close_t，早于 21:35）；
- moneyflow：t 日 19:00 入库（close_t），字段名按 Tushare 官方文档，金额万元、量手；
- margin_detail：沪市 t+1 日 08:30，深市 t+1 日 18:30；sz_t2_frac（默认 0.3）的深市数据
  拖到 t+2 日 08:30（SCHEMA 记载的“深市 T+1~T+2”，所以深市要滞后 2 日）；
- top10_holders：ann_date 当天不同时刻公告（07:30 盘前 / 12:00 / 19:30 盘后 / 23:30 深夜）；
- income：实际公告日 f_ann_date，部分行 ann_date 早于 f_ann_date，部分 f_ann_date 为空；
  一部分报告期在之后更正（同报告期、更晚公告、数值不同）；
- index_member_all（C8，申万一级行业成分，Tushare 字段名）：部分股票在窗口内调整行业。调整公告一半提前
  2 个交易日 18:00 发布，一半在生效日（in_date）当天 23:30 才发布（晚于 21:35）；旧记录的 out_date
  一半等于新记录的 in_date、一半是它的前一个自然日（两种口径都要能处理）。旧记录被“改写”出 out_date，
  用 _key 表示同一条记录的不同版本（load_into 只保留截止时刻前最后一版）；
- R1b 信息面（Tushare 字段名）：forecast（同一报告期 1–2 次预告，第二次是修正）、express、stk_holdertrade、
  share_float（解禁安排在解禁日前 5–200 天公告，可以早于窗口）都在公告日当天不同时刻发布（含 23:30）；
  pledge_stat 每 5 个交易日一期，截止日后 1–4 个交易日 18:00 才发布（所以 PIT 规则要滞后 5 个交易日）；
- R1c：stk_holdernumber（季度户数，公告时刻含 23:30，少数旧报告期晚到）；top_inst（约 3% 的股票-日上榜，
  每次 2–6 个席位，含“机构专用”，同一席位因两个上榜理由重复列出；当晚 19:00 或 23:30 发布）；
- R1c2：stk_surv（每次调研 1–15 家机构，调研后 1–4 个交易日 18:00 才发布）；repurchase（预案 → 实施 → 完成，
  部分预案没有 amount、只有价格上限和数量上限）；block_trade（成交价相对当天收盘 −12%～+2%，当晚 17:30 或 23:30
  发布，需要 truth 才生成）；cyq_perf（每个有行情的股票-日，次日 08:00 才可得）。
"""
import os
import sqlite3
import warnings

import numpy as np
import pandas as pd

from vinf.data.core import to_suffix

TIMES_ANN = ("0730", "1200", "1930", "2330")


def _quarter_ends(first_year, last_year):
    return [f"{y}{md}" for y in range(first_year, last_year + 1)
            for md in ("0331", "0630", "0930", "1231")]


def make_synth_tables(base, seed=0, *, sz_t2_frac=0.3, margin_frac=0.6,
                      correction_frac=0.15, fin_years_before=1, truth=None):
    """返回 {表名: DataFrame}。base 来自 synth_base.make_synth_base。
    fin_years_before：公告类表（十大股东、财报）从窗口第一年往前几年开始生成报告期。
    truth：make_synth_base 返回的明细；给了就另生成 daily（含最高价）、stk_limit、limit_list_d。"""
    rng = np.random.default_rng(seed)
    dates, codes = list(base["dates"]), [str(c) for c in base["codes"]]
    T, N = base["T"], base["N"]
    ts = [to_suffix(c) for c in codes]
    traded = base["traded"]
    nxt = {dates[k]: dates[k + 1] for k in range(T - 1)}
    nxt2 = {dates[k]: dates[k + 2] for k in range(T - 2)}

    # ---- daily_basic（close_t）----
    tt, jj = np.where(traded)
    db = pd.DataFrame({
        "ts_code": np.array(ts)[jj], "trade_date": np.array(dates)[tt],
        "turnover_rate": np.round(np.exp(rng.normal(0.5, 0.8, len(tt))), 4),
        "volume_ratio": np.round(np.exp(rng.normal(0.0, 0.3, len(tt))), 4),
        "pe_ttm": np.round(np.exp(rng.normal(3.0, 0.6, len(tt))), 4),
        "pb": np.round(np.exp(rng.normal(0.7, 0.5, len(tt))), 4),
        "circ_mv": np.round(base["total_mv"][tt, jj] * rng.uniform(0.3, 1.0, len(tt)), 4),
        "total_mv": np.round(base["total_mv"][tt, jj], 4),
    })
    db["float_share"] = np.round(db["circ_mv"] / base["raw_close"][tt, jj], 2)   # 万股（不消耗随机数）
    db["_pub"] = db["trade_date"] + " 1730"

    # ---- moneyflow（close_t，Tushare 官方字段名）----
    mf = pd.DataFrame({"ts_code": db["ts_code"], "trade_date": db["trade_date"]})
    amt_wan = base["amount"][tt, jj] / 1e4                       # 元 → 万元
    for size, share in (("sm", 0.35), ("md", 0.30), ("lg", 0.20), ("elg", 0.15)):
        for side in ("buy", "sell"):
            a = amt_wan * share * rng.uniform(0.8, 1.2, len(tt)) / 2
            mf[f"{side}_{size}_amount"] = np.round(a, 2)
            mf[f"{side}_{size}_vol"] = np.round(a * 1e4 / base["raw_close"][tt, jj] / 100, 0)  # 手
    mf["net_mf_amount"] = np.round(sum(mf[f"buy_{s}_amount"] - mf[f"sell_{s}_amount"]
                                       for s in ("sm", "md", "lg", "elg")), 2)
    mf["net_mf_vol"] = 0
    mf["_pub"] = mf["trade_date"] + " 1900"

    # ---- margin_detail（滞后发布）----
    elig = rng.random(N) < margin_frac
    m = traded & elig[None, :]
    tt, jj = np.where(m)
    rzye = np.exp(rng.normal(10.0, 1.0, N))[jj] * (1 + 0.001 * tt) * 1e4   # 元（SCHEMA 2026-10-12 更正）
    md = pd.DataFrame({
        "ts_code": np.array(ts)[jj], "trade_date": np.array(dates)[tt],
        "rzye": np.round(rzye * np.exp(rng.normal(0, 0.02, len(tt))), 2),
        "rzmre": np.round(rzye * rng.uniform(0.01, 0.1, len(tt)), 2),
    })
    is_sz = md["ts_code"].str.endswith(".SZ").to_numpy()
    nd = md["trade_date"].map(nxt)
    pub = np.where(is_sz, nd + " 1830", nd + " 0830")
    late = is_sz & (rng.random(len(md)) < sz_t2_frac)
    pub = np.where(late, md["trade_date"].map(nxt2) + " 0830", pub)
    md["_pub"] = pub
    md = md[md["_pub"].notna() & ~md["_pub"].astype(str).str.startswith("nan")]

    # ---- top10_holders / income（公告类）----
    y0, y1 = int(dates[0][:4]) - fin_years_before, int(dates[-1][:4])
    qends = _quarter_ends(y0, y1)
    rows_t10, rows_inc = [], []
    for j, code in enumerate(codes):
        if base["delist"][0, j]:
            continue
        ni_level = np.exp(rng.normal(8.0, 1.0))
        rev_level = ni_level * np.exp(rng.normal(2.0, 0.3))
        ytd = rev_ytd = 0.0
        for q in qends:
            ann_day = (pd.Timestamp(q) + pd.Timedelta(days=int(rng.integers(15, 115)))).strftime("%Y%m%d")
            if ann_day > dates[-1]:
                continue
            tm = TIMES_ANN[int(rng.integers(len(TIMES_ANN)))]
            # 十大股东：每个报告期 10 行
            ratios = np.sort(rng.dirichlet(np.ones(10)) * rng.uniform(30, 80))[::-1]
            for k in range(10):
                rows_t10.append((ts[j], ann_day, q, f"股东{k}", round(float(ratios[k]) * 1e3, 2),
                                 round(float(ratios[k]), 4), "公司", f"{ann_day} {tm}"))
            # 财报：累计口径（一季度清零）
            if q.endswith("0331"):
                ytd = rev_ytd = 0.0
            ytd += ni_level * (1 + rng.normal(0.02, 0.2))
            rev_ytd += rev_level * (1 + rng.normal(0.02, 0.08))
            v, rv = round(ytd, 2), round(rev_ytd, 2)
            ann_early = (pd.Timestamp(ann_day) - pd.Timedelta(days=int(rng.integers(0, 6)))).strftime("%Y%m%d")
            f_ann = "" if rng.random() < 0.1 else ann_day
            rows_inc.append((ts[j], ann_early if f_ann else ann_day, f_ann, q, "1",
                             v, rv, f"{ann_day} {tm}"))
            if rng.random() < correction_frac:      # 之后更正：同报告期，更晚公告，数值不同
                c_day = (pd.Timestamp(ann_day) + pd.Timedelta(days=int(rng.integers(20, 200)))).strftime("%Y%m%d")
                if c_day <= dates[-1]:
                    cv = round(v * (1 + rng.normal(0, 0.3)), 2)
                    crv = round(rv * (1 + rng.normal(0, 0.05)), 2)
                    rows_inc.append((ts[j], c_day, c_day, q, "1", cv, crv,
                                     f"{c_day} {TIMES_ANN[int(rng.integers(4))]}"))
    t10 = pd.DataFrame(rows_t10, columns=["ts_code", "ann_date", "end_date", "holder_name",
                                          "hold_amount", "hold_ratio", "holder_type", "_pub"])
    inc = pd.DataFrame(rows_inc, columns=["ts_code", "ann_date", "f_ann_date", "end_date",
                                          "report_type", "n_income_attr_p", "revenue", "_pub"])
    out = {"daily_basic": db, "moneyflow": mf, "margin_detail": md,
           "top10_holders": t10, "income": inc,
           "index_member_all": _sw_member_table(dates, ts, seed),
           **_info_tables(dates, ts, seed, base), **_behavior_tables(dates, ts, seed),
           **_market_tables(base, dates, ts, seed, with_block=truth is not None)}
    if truth is not None:
        out.update(_price_limit_tables(base, truth, ts, dates, rng))
    return out


def _price_limit_tables(base, truth, ts, dates, rng):
    """daily（原价 OHLC、pre_close、vol 手、amount 千元，16:50 入库）、adj_factor（chfq / 原价收盘）、stk_limit（涨跌停价，09:00 发布）、
    limit_list_d（18:00 发布，fd_amount 封单金额元）：limit=U 收盘涨停；Z 炸板（触及涨停、收盘未封住）；
    D 收盘跌停。Z / D 行的 fd_amount 取一个很大的定值（5 亿元），混进涨停特征就会被测出来；
    不消耗随机数，不改变其他表。"""
    tt, jj = np.where(base["traded"])
    d = np.array(dates)[tt]
    code = np.array(ts)[jj]
    c = np.where(base["traded"], np.asarray(base["chfq"], float), np.nan)
    prev = pd.DataFrame(c).ffill().shift(1).to_numpy()
    rc = np.asarray(base["raw_close"], float)
    amt = np.asarray(base["amount"], float)[tt, jj] if "amount" in base else np.full(len(tt), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        pre = np.round(base["raw_close"] * prev / base["chfq"], 2)     # 除权后前收：前一交易日收盘按除权调整
        daily = pd.DataFrame({"ts_code": code, "trade_date": d,
                              "open": base["raw_open"][tt, jj], "high": truth["high"][tt, jj],
                              "low": truth["low"][tt, jj], "close": rc[tt, jj],
                              "pre_close": pre[tt, jj], "vol": amt / rc[tt, jj] / 100.0,    # 手
                              "amount": amt / 1000.0,                                      # 千元
                              "_pub": [x + " 1650" for x in d]})
        adj = pd.DataFrame({"ts_code": code, "trade_date": d,                              # 后复权因子
                            "adj_factor": np.asarray(base["chfq"], float)[tt, jj] / rc[tt, jj],
                            "_pub": [x + " 1650" for x in d]})
    m = np.isfinite(truth["up_limit"][tt, jj])
    stk = pd.DataFrame({"ts_code": code[m], "trade_date": d[m],
                        "up_limit": truth["up_limit"][tt, jj][m],
                        "down_limit": truth["down_limit"][tt, jj][m],
                        "_pub": [x + " 0900" for x in d[m]]})
    lt, lj = np.where(base["close_lu"])
    ll = pd.DataFrame({"ts_code": np.array(ts)[lj], "trade_date": np.array(dates)[lt],
                       "limit": "U",
                       "fd_amount": np.round(np.exp(rng.normal(17.0, 1.0, len(lt))), 0),
                       "open_times": rng.integers(0, 4, len(lt)),
                       "_pub": [dates[k] + " 1800" for k in lt]})
    up, dn = truth["up_limit"], truth["down_limit"]
    with np.errstate(invalid="ignore"):
        zmask = (base["traded"] & np.isfinite(up) & ~base["close_lu"]
                 & (np.round(truth["high"], 2) >= np.round(up, 2) - 1e-9))
        dmask = (base["traded"] & np.isfinite(dn) & ~base["close_lu"]
                 & (np.round(base["raw_close"], 2) <= np.round(dn, 2) + 1e-9))
    extra = []
    for kind, msk in (("Z", zmask), ("D", dmask)):
        kt, kj = np.where(msk)
        extra.append(pd.DataFrame({"ts_code": np.array(ts)[kj], "trade_date": np.array(dates)[kt],
                                   "limit": kind, "fd_amount": 5e8, "open_times": 0,
                                   "_pub": [dates[k] + " 1800" for k in kt]}))
    ll = pd.concat([ll, *extra], ignore_index=True)
    return {"daily": daily, "adj_factor": adj, "stk_limit": stk, "limit_list_d": ll}


def _market_tables(base, dates, ts, seed, with_block=True):
    """R1c2 的四张表（见模块说明）。独立的随机数流。"""
    rng = np.random.default_rng([seed, 11])
    T, N = len(dates), len(ts)
    sv, rp, bt = [], [], []
    for j, code in enumerate(ts):
        for k in np.flatnonzero(rng.random(T) < 0.01):
            kp = min(T - 1, k + int(rng.integers(1, 5)))
            for o in range(int(rng.integers(1, 16))):
                sv.append((code, dates[k], f"机构{int(rng.integers(500))}", f"{dates[kp]} 1800"))
        if rng.random() < 0.1:
            k = int(rng.integers(0, T))
            amt = float(rng.uniform(5e6, 5e8)) if rng.random() < 0.7 else np.nan
            hl, vol = float(rng.uniform(5, 50)), float(rng.uniform(1e5, 1e7))
            rp.append((code, dates[k], "董事会预案", amt, vol, hl, f"{dates[k]} {TIMES_ANN[int(rng.integers(4))]}"))
            for stage in ("实施", "完成"):
                k = min(T - 1, k + int(rng.integers(5, 60)))
                rp.append((code, dates[k], stage, np.nan, np.nan, np.nan, f"{dates[k]} 1930"))
        if with_block:
            for k in np.flatnonzero((rng.random(T) < 0.006) & base["traded"][:, j]):
                for _ in range(int(rng.integers(1, 3))):
                    px = float(base["raw_close"][k, j]) * float(rng.uniform(0.88, 1.02))
                    bt.append((code, dates[k], round(px, 2), float(rng.uniform(1e6, 5e7)),
                               f"{dates[k]} {'1730' if rng.random() < 0.6 else '2330'}"))
    tt, jj = np.where(base["traded"])
    w = base["raw_close"][tt, jj] * rng.uniform(0.8, 1.2, len(tt))
    nxt = np.minimum(tt + 1, T - 1)
    cyq = pd.DataFrame({"ts_code": np.array(ts)[jj], "trade_date": np.array(dates)[tt],
                        "winner_rate": np.round(rng.uniform(0, 100, len(tt)), 2),
                        "weight_avg": np.round(w, 3), "cost_15pct": np.round(w * 0.85, 3),
                        "cost_50pct": np.round(w * rng.uniform(0.95, 1.05, len(tt)), 3),
                        "cost_85pct": np.round(w * 1.15, 3),
                        "_pub": [f"{dates[k]} 0800" if k > t else f"{dates[t]} 2359" for t, k in zip(tt, nxt)]})
    out = {"stk_surv": pd.DataFrame(sv, columns=["ts_code", "surv_date", "rece_org", "_pub"]),
           "repurchase": pd.DataFrame(rp, columns=["ts_code", "ann_date", "proc", "amount", "vol", "high_limit",
                                                   "_pub"]),
           "cyq_perf": cyq}
    if with_block:
        out["block_trade"] = pd.DataFrame(bt, columns=["ts_code", "trade_date", "price", "amount", "_pub"])
    return out


def _behavior_tables(dates, ts, seed):
    """R1c 的两张表（见模块说明）。独立的随机数流。"""
    rng = np.random.default_rng([seed, 10])
    T = len(dates)
    hn, ti = [], []
    years = sorted({d[:4] for d in dates})
    for code in ts:
        n = float(rng.uniform(2e4, 2e5))
        for y in years:
            for q in ("0331", "0630", "0930", "1231"):
                end = y + q
                k0 = int(np.searchsorted(dates, end, side="right"))
                if k0 >= T:
                    continue
                n *= float(np.exp(rng.normal(0, 0.08)))
                k = min(T - 1, k0 + int(rng.integers(5, 40)))
                if rng.random() < 0.1:                          # 少数旧报告期晚到
                    k = min(T - 1, k + int(rng.integers(40, 120)))
                hn.append((code, dates[k], end, round(n), f"{dates[k]} {TIMES_ANN[int(rng.integers(4))]}"))
        for k in np.flatnonzero(rng.random(T) < 0.03):
            pub = f"{dates[k]} {'1900' if rng.random() < 0.6 else '2330'}"
            for s_ in range(int(rng.integers(2, 7))):
                seat = "机构专用" if rng.random() < 0.3 else f"营业部{int(rng.integers(50))}"
                buy, sell = float(rng.uniform(0, 5e7)), float(rng.uniform(0, 5e7))
                row = (code, dates[k], seat, round(buy, 2), round(sell, 2), round(buy - sell, 2), pub)
                ti.append(row)
                if rng.random() < 0.2:                          # 同一席位因第二个上榜理由重复列出
                    ti.append(row)
    return {"stk_holdernumber": pd.DataFrame(hn, columns=["ts_code", "ann_date", "end_date", "holder_num", "_pub"]),
            "top_inst": pd.DataFrame(ti, columns=["ts_code", "trade_date", "exalter", "buy", "sell", "net_buy",
                                                  "_pub"])}


def _info_tables(dates, ts, seed, base=None):
    """R1b 的五张信息面表（见模块说明）。独立的随机数流，不改变其他表。"""
    rng = np.random.default_rng([seed, 9])
    T = len(dates)

    def pub(day):
        return f"{day} {TIMES_ANN[int(rng.integers(len(TIMES_ANN)))]}"

    def cal(day, k):
        return (pd.Timestamp(day) + pd.Timedelta(days=int(k))).strftime("%Y%m%d")

    fc, ex, ht, sf, pl = [], [], [], [], []
    if base is not None:                                     # 解禁股数按流通股本的 0.5%–15% 生成（万股）
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # 从未交易的股票：整列 NaN
            typ_float = np.nanmedian(np.where(base["traded"], base["total_mv"] * 0.6 / base["raw_close"], np.nan),
                                     axis=0)
        typ_float = np.where(np.isfinite(typ_float), typ_float, 1e4)
    else:
        typ_float = np.full(len(ts), 1e4)
    years = sorted({d[:4] for d in dates})
    for code in ts:
        for y in years:
            for q in ("0331", "0630", "0930", "1231"):
                end = y + q
                if end > dates[-1] or rng.random() > 0.35:
                    continue
                k = int(rng.integers(0, T))
                if dates[k] <= end:
                    continue
                lo = float(np.round(rng.normal(20, 60), 2))
                hi = float(np.round(lo + rng.uniform(10, 40), 2))
                fc.append((code, dates[k], end, "预增" if lo > 0 else "预减", lo, hi, pub(dates[k])))
                if rng.random() < 0.4 and k + 5 < T:            # 修正预告：更晚公告、区间移动
                    k2 = int(rng.integers(k + 1, min(T, k + 25)))
                    sh = float(np.round(rng.normal(0, 30), 2))
                    fc.append((code, dates[k2], end, "修正", lo + sh, hi + sh, pub(dates[k2])))
                if rng.random() < 0.3 and k + 3 < T:
                    k3 = int(rng.integers(k + 1, min(T, k + 40)))
                    ex.append((code, dates[k3], end, float(np.round(rng.normal(15, 60), 2)), pub(dates[k3])))
        for _ in range(int(rng.poisson(len(years) * 1.5))):
            k = int(rng.integers(0, T))
            ht.append((code, dates[k], "GPC"[int(rng.integers(3))], "IN" if rng.random() < 0.45 else "DE",
                       float(np.round(rng.uniform(0.01, 3.0), 4)), pub(dates[k])))
        if rng.random() < 0.3:
            for _ in range(int(rng.integers(1, 3))):
                fd = dates[int(rng.integers(0, T))]
                ann = cal(fd, -int(rng.integers(5, 200)))
                scale = typ_float[ts.index(code)]                      # 该股的典型流通股本（万股）
                # share_float.float_share 是“股”（补充二十一）：万股 × 1e4；holder_name、share_type 是去重键的一部分
                sf.append((code, ann, fd, float(np.round(rng.uniform(0.005, 0.15) * scale, 2)) * 1e4,
                           f"holder{len(sf)}", "首发原股东限售股份", pub(ann)))
        r = float(rng.uniform(0, 40))
        for k in range(0, T, 5):
            r = float(np.clip(r + rng.normal(0, 2), 0, 80))
            k_pub = min(T - 1, k + int(rng.integers(1, 5)))
            pl.append((code, dates[k], round(r, 3), f"{dates[k_pub]} 1800"))
    return {
        "forecast": pd.DataFrame(fc, columns=["ts_code", "ann_date", "end_date", "type",
                                              "p_change_min", "p_change_max", "_pub"]),
        "express": pd.DataFrame(ex, columns=["ts_code", "ann_date", "end_date", "yoy_net_profit", "_pub"]),
        "stk_holdertrade": pd.DataFrame(ht, columns=["ts_code", "ann_date", "holder_type", "in_de",
                                                     "change_ratio", "_pub"]),
        "share_float": pd.DataFrame(sf, columns=["ts_code", "ann_date", "float_date", "float_share", "holder_name",
                                                 "share_type", "_pub"]),
        "pledge_stat": pd.DataFrame(pl, columns=["ts_code", "end_date", "pledge_ratio", "_pub"]),
    }


SW_L1 = ("801010.SI", "801030.SI", "801040.SI", "801050.SI", "801080.SI",
         "801110.SI", "801120.SI", "801150.SI")


def _sw_member_table(dates, ts, seed, reclass_frac=0.3, late_list_frac=0.1, ancient_frac=0.3):
    """申万一级成分表（见模块说明）。用独立的随机数流，不改变其他表。"""
    rng = np.random.default_rng([seed, 8])
    T = len(dates)
    rows = []

    def row(code, l1, in_d, out_d, pub, key):
        rows.append({"l1_code": l1, "l1_name": f"行业{l1[:6]}", "l2_code": l1[:5] + "1.SI",
                     "l2_name": "二级", "l3_code": l1[:5] + "2.SI", "l3_name": "三级",
                     "ts_code": code, "name": code[:6], "in_date": in_d, "out_date": out_d,
                     "is_new": "Y" if out_d is None else "N", "_pub": pub, "_key": key})

    for code in ts:
        l1 = SW_L1[int(rng.integers(len(SW_L1)))]
        if rng.random() < ancient_frac:                       # 窗口之前早已结束的旧记录（不应被读到）
            old = SW_L1[int(rng.integers(len(SW_L1)))]
            row(code, old, "20050104", "20091231", "20050101 0000", f"{code}|20050104")
        if rng.random() < late_list_frac:                     # 窗口内才有行业（例如新上市）
            k0 = int(rng.integers(5, T // 3))
            in0, pub0 = dates[k0], f"{dates[k0 - 1]} 1800"
        else:
            in0, pub0 = "20100104", "20100101 0000"
        if rng.random() < reclass_frac and T > 60:
            k = int(rng.integers(max(30, dates.index(in0) + 10 if in0 in dates else 30), T - 5))
            new = SW_L1[(SW_L1.index(l1) + 1 + int(rng.integers(len(SW_L1) - 1))) % len(SW_L1)]
            pub = f"{dates[k - 2]} 1800" if rng.random() < 0.5 else f"{dates[k]} 2330"
            out_d = dates[k] if rng.random() < 0.5 else \
                (pd.Timestamp(dates[k]) - pd.Timedelta(days=1)).strftime("%Y%m%d")
            row(code, l1, in0, None, pub0, f"{code}|{in0}")           # 旧记录第一版：还没有 out_date
            row(code, l1, in0, out_d, pub, f"{code}|{in0}")           # 旧记录第二版：写上 out_date
            row(code, new, dates[k], None, pub, f"{code}|{dates[k]}")
        else:
            row(code, l1, in0, None, pub0, f"{code}|{in0}")
    return pd.DataFrame(rows)


def load_into(con, tables):
    """把表写进已打开的 sqlite 连接（全部 TEXT 列，与真实库一致）。
    数值直接插入：TEXT 亲和列会把数字存成文本，NaN 存成 NULL（省掉逐格转字符串）。
    有 _key 列的表表示“同一条记录被改写过”：只保留每个 _key 按 _pub 最后的一版，并去掉 _key 列。"""
    for name, df in tables.items():
        if "_key" in df.columns:
            df = (df.sort_values("_pub", kind="stable").drop_duplicates("_key", keep="last")
                  .drop(columns="_key"))
        cols = ", ".join(f"[{c}] TEXT" for c in df.columns)
        con.execute(f"CREATE TABLE [{name}] ({cols})")
        rows = df.astype(object).where(df.notna(), None).to_numpy(dtype=object)
        con.executemany(f"INSERT INTO [{name}] VALUES ({','.join('?' * len(df.columns))})",
                        map(tuple, rows))
    con.commit()
    return con


def write_db(tables, path):
    """写成 sqlite 文件。"""
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    try:
        load_into(con, tables)
    finally:
        con.close()
    return path


def snapshot_db(tables, path, cutoff):
    """只保留 _pub ≤ cutoff（'YYYYMMDD HHMM'）的行：决策时刻库里能看到的内容。"""
    return write_db({k: v[v["_pub"] <= cutoff] for k, v in tables.items()}, path)
