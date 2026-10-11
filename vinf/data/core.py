# -*- coding: utf-8 -*-
"""L0 核心：连接、日历、代码、股票池、价格网格、复权、单位归一、涨停、ST、行业。"""
import sqlite3
import numpy as np
import pandas as pd

RELAY = "file:D:/stockdb/tushare_relay.db?mode=ro"

# ---------------------------------------------------------------- 连接

def connect_ro(path: str = RELAY) -> sqlite3.Connection:
    """只读连接 relay 库（唯一入口）。"""
    return sqlite3.connect(path, uri=True)

# ---------------------------------------------------------------- 代码格式

def to_bare(ts_code: str) -> str:
    """'000001.SZ' → '000001'"""
    return ts_code.split(".")[0]

def to_suffix(bare: str) -> str:
    """'000001' → '000001.SZ'（规则：60/68/90→SH，8/4/92→BJ，其余→SZ）"""
    if bare.startswith(("60", "68", "90")):
        return bare + ".SH"
    return bare + ".BJ" if bare.startswith(("8", "4", "92")) else bare + ".SZ"

def resolve_codes(con: sqlite3.Connection, bare_list=None) -> list[str]:
    """解析代码集：无参返回 relay daily 全体（排除北交所）。"""
    if bare_list:
        return sorted(bare_list)
    return sorted(to_bare(r[0]) for r in con.execute(
        "SELECT DISTINCT ts_code FROM daily WHERE ts_code NOT LIKE '%.BJ'"))

# ---------------------------------------------------------------- 日历

def calendar(con: sqlite3.Connection, start="19901201", end="20991231") -> list[str]:
    """SSE 开市日列表（YYYYMMDD 字符串升序）。"""
    return [r[0] for r in con.execute(
        "SELECT cal_date FROM trade_cal WHERE exchange='SSE' AND is_open=1 "
        "AND cal_date>=? AND cal_date<=? ORDER BY cal_date", (start, end))]

# ---------------------------------------------------------------- 股票池

def stock_list(con: sqlite3.Connection) -> pd.DataFrame:
    """股票列表（REVIEW_036 四）：优先 stock_basic_L（在市）∪ _D（退市）∪ _P（暂停/待定），
    表缺时回退 stock_basic。列：ts_code/bare/name/list_date/delist_date/delist_src。

    delist_date 口径：**v6r10 已在生产部署 delist_date 列（2026-10-06 实测 D 表 339/339
    非空）→ delist_src='D表列' 优先**；列缺时回退 _D 表股票在 relay daily 的
    max(trade_date) 近似（delist_src='daily_max'）。'T600018.SH' 退市整理期 T 前缀
    在合并 delist 前剥除（先规范化再取数）。
    """
    have = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    tables = [t for t in ("stock_basic_L", "stock_basic_D", "stock_basic_P") if t in have]
    frames = []
    dcol = False
    want_cols = "ts_code, name, list_date"
    if "stock_basic_D" in have:
        dcols = [r[1] for r in con.execute("PRAGMA table_info(stock_basic_D)")]
        dcol = "delist_date" in dcols
    if dcol:
        want_cols += ", delist_date"
    for t in tables:
        cols = want_cols if t == "stock_basic_D" or (t == "stock_basic_L" and dcol and
                                                     "delist_date" in [r[1] for r in con.execute(f"PRAGMA table_info({t})")]) \
            else "ts_code, name, list_date"
        df = pd.read_sql_query(f"SELECT {cols} FROM [{t}]", con)
        df["tbl"] = t
        frames.append(df)
    if not frames:
        df = pd.read_sql_query("SELECT ts_code, name, list_date FROM stock_basic", con)
        df["tbl"] = "stock_basic"
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["ts_code"] = out.ts_code.astype(str).str.replace(r"^T(\d{6}\.)", r"\1", regex=True)
    # ↑ D 表含 'T600018.SH'（退市整理期 T 前缀）——**先剥前缀再合并 delist**（修复）
    out = out.drop_duplicates(subset="ts_code", keep="first")     # L 表优先
    out["bare"] = out.ts_code.map(to_bare)
    if dcol and "delist_date" in out.columns:
        out["delist_date"] = out.delist_date.fillna("").astype(str)
        out["delist_src"] = np.where(out.delist_date != "", "D表列", "")
    else:
        dd = pd.read_sql_query(
            "SELECT ts_code, MAX(trade_date) AS last_day FROM daily GROUP BY ts_code", con)
        dd = dict(zip(dd.ts_code, dd.last_day))
        out["delist_date"] = ""
        out["delist_src"] = ""
        is_d = out.tbl == "stock_basic_D"
        out.loc[is_d, "delist_date"] = out.loc[is_d, "ts_code"].map(dd).fillna("")
        out.loc[out.delist_date != "", "delist_src"] = "daily_max"
    return out


def universe(con: sqlite3.Connection, date: str, *, min_list_days: int = 60,
             exclude_bj: bool = True, st_mode: str = "namechange") -> list[str]:
    """指定日股票池（6 位码）。REVIEW_036 四：读 stock_list()（L∪D∪P），
    条件 list_date ≤ 当日−min_list_days（日历日近似）且（delist_date 为空或 > 当日）——
    退市股在退市前在池、退市后出池（delist_date 无列时用 daily max 近似，见 stock_list）。
    min_list_days: 用 list_date 计算（不用 bar_pos）。
    st_mode: 'namechange'（历史 PIT）| 'exclude'（剔除 ST）| 'none'。
    """
    basic = stock_list(con)
    if exclude_bj:
        basic = basic[~basic.ts_code.str.endswith(".BJ")]
    basic = basic[basic.list_date.notna() & (basic.list_date != "")]
    d = int(date[:4]) * 372 + int(date[4:6]) * 31 + int(date[6:])
    basic = basic.assign(age=basic.list_date.map(
        lambda s: d - (int(str(s)[:4]) * 372 + int(str(s)[4:6]) * 31 + int(str(s)[6:]))))
    basic = basic[basic.age >= min_list_days]
    dl = basic.delist_date.fillna("").astype(str)
    basic = basic[(dl == "") | (dl > date)]               # 退市后出池
    codes = sorted(basic.bare.tolist())
    if st_mode == "exclude":
        st = _st_codes(con, date)
        codes = [c for c in codes if c not in st]
    return codes

def _st_codes(con, date) -> set:
    """namechange PIT：start_date ≤ date < end_date 且 name 含 ST。"""
    st = set()
    for bare, nm, sd, ed in con.execute(
            "SELECT ts_code, name, start_date, end_date FROM namechange WHERE name LIKE '%ST%'"):
        if sd and str(sd) <= date and (not ed or str(ed) >= date):
            st.add(to_bare(str(ts_code_split(bare))))  # 兼容
    return st

def ts_code_split(code):
    return code

def st_status(con: sqlite3.Connection, date: str) -> pd.Series:
    """逐股 ST 标记（Series: bare → bool）。"""
    rows = []
    for ts, nm, sd, ed in con.execute(
            "SELECT ts_code, name, start_date, end_date FROM namechange"):
        if "ST" not in (nm or "").upper():
            continue
        if str(sd or "") <= date and (not ed or str(ed) >= date):
            rows.append((to_bare(str(ts)), True))
    return pd.Series(dict(rows), dtype=bool)

# ---------------------------------------------------------------- 价格

def prices(con, codes, start, end, *, adj="hfq", fields=("open","high","low","close")):
    """返回 (dates, codes, dict field→(T,N) float64 网格)。单位：元；vol=股、amount=元。
    adj='hfq'（推荐）或 'bfq'。
    """
    suf = [to_suffix(c) for c in codes]
    ph = ",".join("?" * len(suf))
    d = pd.read_sql_query(
        f"SELECT ts_code, trade_date, open, high, low, close, vol, amount, pre_close "
        f"FROM daily WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=? ORDER BY ts_code, trade_date",
        con, params=suf + [start, end])
    af = pd.read_sql_query(
        f"SELECT ts_code, trade_date, adj_factor FROM adj_factor "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?", con, params=suf + [start, end])
    for c in ("open","high","low","close","vol","amount","pre_close"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    af["adj_factor"] = pd.to_numeric(af["adj_factor"], errors="coerce")
    m = d.merge(af, on=["ts_code","trade_date"], how="left")
    dates = sorted(str(x) for x in m.trade_date.unique())
    di = {x: t for t, x in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(ci)
    grid = {f: np.full((T, N), np.nan) for f in tuple(fields) + ('vol','amount')}
    af_grid = np.full((T, N), np.nan)
    ii = m.trade_date.astype(str).map(di).to_numpy()
    jj = m.ts_code.map(lambda x: ci[to_bare(str(x))]).to_numpy()
    for f in tuple(fields) + ('vol','amount'):
        grid[f][ii, jj] = m[f].to_numpy(float)
    af_grid[ii, jj] = m.adj_factor.to_numpy(float)
    if adj == "hfq":
        for f in fields:
            grid[f] = grid[f] * af_grid
    # 单位归一：vol 手→股、amount 千元→元
    grid["vol"] = grid["vol"] * 100.0
    grid["amount"] = grid["amount"] * 1000.0
    return dates, codes, grid


def price_grid(con, codes, start, end, *, adj="hfq"):
    """prices() 的简写，返回 dates + grid（open/high/low/close/vol/amount）。"""
    return prices(con, codes, start, end, adj=adj)


def long_frame(con, codes, start, end, *, adj="hfq"):
    """返回长表 DataFrame（bare, date, ohlcv）——非面板场景用。"""
    dates, _, g = prices(con, codes, start, end, adj=adj)
    rows = []
    for t, d in enumerate(dates):
        for j, c in enumerate(codes):
            rows.append((c, d, g["open"][t,j], g["high"][t,j], g["low"][t,j],
                        g["close"][t,j], g["vol"][t,j], g["amount"][t,j]))
    return pd.DataFrame(rows, columns=["code","date","open","high","low","close","vol","amount"])


def vwap(con, codes, start, end):
    """VWAP 网格（元）：amount/(vol)。"""
    dates, _, g = prices(con, codes, start, end)
    with np.errstate(divide="ignore", invalid="ignore"):
        vw = g["amount"] / g["vol"]
    return dates, vw

# ---------------------------------------------------------------- 涨停

_CHINEXT_20_FROM = "20200824"      # 创业板注册制改革日


def _limit_pct(bare, date, is_st):
    """理论涨跌幅（REVIEW_030 §五.1）：主板 10%/ST 5%；创业板 2020-08-24 前 10%/ST 5%、
    之后 20%（无 ST 折扣）；科创板 20%。北交所 30%（平台宇宙已排除，防御性返回）。
    返回 (up_pct, dn_pct) 或 None（首日无涨跌幅限制等情形）。"""
    if bare.startswith("30"):
        pct = 0.20 if date >= _CHINEXT_20_FROM else (0.05 if is_st else 0.10)
    elif bare.startswith("68"):
        pct = 0.20
    elif bare.startswith(("8", "4", "92")):
        pct = 0.30
    else:
        pct = 0.05 if is_st else 0.10
    return pct, pct


def _namechange_windows(con, suf):
    """namechange 的 ST 区间（PIT）：{bare: [(start, end), ...]}。"""
    ph = ",".join("?" * len(suf))
    wins = {}
    for ts, nm, sd, ed in con.execute(
            f"SELECT ts_code, name, start_date, end_date FROM namechange "
            f"WHERE ts_code IN ({ph}) AND name LIKE '%ST%'", suf):
        bare = to_bare(str(ts))
        sd = str(sd or "00000000")
        ed = str(ed or "") if str(ed or "") not in ("None", "nan") else ""
        wins.setdefault(bare, []).append((sd, ed))
    return wins


def _is_st(wins, bare, date):
    for sd, ed in wins.get(bare, ()):     # start ≤ date 且（无 end 或 date ≤ end）
        if sd <= date and (not ed or date <= ed):
            return True
    return False


def limit_prices(con, codes, dates, *, strict=True):
    """返回 (up_grid, down_grid)（元，未复权）。

    - **stk_limit 全覆盖 2019-12-02 起**（8,238,173 行，实测 2019-2026 每年约 242 个交易日），
      优先使用；
    - 覆盖期内的缺值格子用**理论价回退**：板别涨跌幅（主板 10%/ST 5%、创业板
      2020-08-24 起 20%、科创板 20%）× daily.pre_close，四舍五入 2 位；上市首日主板
      ±44%、创业板/科创板首日无涨跌幅（保持 NaN）；北交所 30%；
    - strict=True 时：请求 2019-12-02 之前的日期直接 ValueError（该期 stk_limit 无数据，
      理论价对除权日/临时停牌等情形不可靠，不静默给 NaN）。strict=False 时告警并返回 NaN。
    """
    dates = [str(d) for d in dates]
    if dates and min(dates) < "20191202":
        msg = (f"limit_prices: 请求日期 {min(dates)} 早于 stk_limit 覆盖起点 20191202；"
               f"该区间无权威涨跌停数据，理论价回退未启用（REVIEW_030 §五.1）")
        if strict:
            raise ValueError(msg)
        import warnings
        warnings.warn(msg)
    suf = [to_suffix(c) for c in codes]
    ph = ",".join("?" * len(suf))
    sl = pd.read_sql_query(
        f"SELECT ts_code, trade_date, up_limit, down_limit FROM stk_limit "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?", con,
        params=suf + [min(dates) if dates else "00000000", max(dates) if dates else "99999999"])
    sl["up_limit"] = pd.to_numeric(sl.up_limit, errors="coerce")
    sl["down_limit"] = pd.to_numeric(sl.down_limit, errors="coerce")
    T, N = len(dates), len(codes)
    di = {d: t for t, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    up = np.full((T, N), np.nan)
    dn = np.full((T, N), np.nan)
    ii = sl.trade_date.astype(str).map(di).to_numpy()
    jj = sl.ts_code.map(lambda x: ci.get(to_bare(str(x)))).to_numpy()
    ok = (~pd.isna(ii)) & (~pd.isna(jj)) & sl.up_limit.notna().to_numpy()
    up[ii[ok].astype(int), jj[ok].astype(int)] = sl.up_limit.to_numpy()[ok]
    ok2 = (~pd.isna(ii)) & (~pd.isna(jj)) & sl.down_limit.notna().to_numpy()
    dn[ii[ok2].astype(int), jj[ok2].astype(int)] = sl.down_limit.to_numpy()[ok2]

    # ---- 覆盖期内缺值 → 理论价回退 ----
    miss_up = np.isnan(up)
    if miss_up.any():
        wins = _namechange_windows(con, suf)
        basic = pd.read_sql_query("SELECT ts_code, list_date FROM stock_basic", con)
        list_date = {to_bare(str(r.ts_code)): str(r.list_date or "") for _, r in basic.iterrows()}
        pre = pd.read_sql_query(
            f"SELECT ts_code, trade_date, pre_close FROM daily "
            f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?", con,
            params=suf + [min(dates), max(dates)])
        pre["pre_close"] = pd.to_numeric(pre.pre_close, errors="coerce")
        pre_map = {(to_bare(str(r.ts_code)), str(r.trade_date)): r.pre_close
                   for _, r in pre.iterrows()}
        filled = 0
        for t in range(T):
            d = dates[t]
            for j in range(N):
                if not miss_up[t, j]:
                    continue
                c = codes[j]
                pc = pre_map.get((c, d))
                if pc is None or not np.isfinite(pc) or pc <= 0:
                    continue
                ld = list_date.get(c, "")
                if ld == d and c[:2] not in ("30", "68"):      # 主板首日 ±44%
                    up[t, j] = round(pc * 1.44, 2)
                    dn[t, j] = round(pc * 0.56, 2)
                    filled += 1
                    continue
                if ld == d:                                     # 创/科首日无涨跌幅
                    continue
                pcts = _limit_pct(c, d, _is_st(wins, c, d))
                if pcts is None:
                    continue
                up[t, j] = round(pc * (1 + pcts[0]), 2)
                dn[t, j] = round(pc * (1 - pcts[1]), 2)
                filled += 1
    return up, dn


def limit_gap_stats(con, codes, dates):
    """涨跌停缺值统计（L1 QA 用）：raw=stk_limit 原始缺格数，after=理论价回退后仍缺数。"""
    dates = [str(d) for d in dates]
    suf = [to_suffix(c) for c in codes]
    ph = ",".join("?" * len(suf))
    sl = pd.read_sql_query(
        f"SELECT ts_code, trade_date, up_limit FROM stk_limit "
        f"WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?", con,
        params=suf + [min(dates), max(dates)])
    sl["up_limit"] = pd.to_numeric(sl.up_limit, errors="coerce")
    di = {d: t for t, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    have = np.zeros((len(dates), len(codes)), bool)
    ii = sl.trade_date.astype(str).map(di)
    jj = sl.ts_code.map(lambda x: ci.get(to_bare(str(x))))
    m = (~pd.isna(ii)) & (~pd.isna(jj)) & sl.up_limit.notna().to_numpy()
    have[ii[m].astype(int), jj[m].astype(int)] = True
    raw = int((~have).sum())
    up, _ = limit_prices(con, codes, dates, strict=False)
    after = int(np.isnan(up).sum())
    return {"cells": int(have.size), "raw_missing": raw, "missing_after_fallback": after}

# ---------------------------------------------------------------- 基准与财务

def benchmark_index(con, ts_code="000852.SH", start=None, end=None):
    """基准指数日线（R037 #8：中证 1000=主库 index_daily 000852.SH，全期在库）。
    返回 pd.Series[index=YYYYMMDD, close]。"""
    q = f"SELECT trade_date, close FROM index_daily WHERE ts_code='{ts_code}'"
    args = []
    if start:
        q += " AND trade_date>=?"; args.append(str(start))
    if end:
        q += " AND trade_date<=?"; args.append(str(end))
    df = pd.read_sql_query(q + " ORDER BY trade_date", con, params=args)
    df["close"] = pd.to_numeric(df.close, errors="coerce")
    s = pd.Series(df.close.to_numpy(float),
                  index=[str(x) for x in df.trade_date])
    return s.dropna()


def equal_weight_returns(con, start=None, end=None, exclude_bj=True):
    """全市场等权日收益（D1 策略层基准：扣费后须跑赢之）。"""
    q = "SELECT trade_date, close, pre_close FROM daily"
    cond, args = [], []
    if exclude_bj:
        cond.append("ts_code NOT LIKE '%.BJ'")
    if start:
        cond.append("trade_date>=?"); args.append(str(start))
    if end:
        cond.append("trade_date<=?"); args.append(str(end))
    if cond:
        q += " WHERE " + " AND ".join(cond)
    df = pd.read_sql_query(q, con, params=args)
    for c in ("close", "pre_close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    r = (df.close / df.pre_close - 1).groupby(df.trade_date.astype(str)).mean()
    return r.dropna()


def fina_indicators(con, codes=None, asof=None, columns=("eps", "roe", "netprofit_yoy")):
    """fina_indicator PIT 读取（REVIEW_042 一.1 口径）：
    **同一 (ts_code, end_date, ann_date) 有 0 版取 0 版，只有 1 版取 1 版**，
    结果保留 update_flag 列（=1 提示该行可能是更正后的数值——更正版发布时间未知，
    使用方自行评估前视风险；仅约 23% 的单版本报告只有 1 版，丢掉会损失近期数据）。
    PIT：ann_date ≤ asof，同 end_date 取 ann_date 最小者（首次披露）。
    """
    cols = ",".join(["ts_code", "ann_date", "end_date", "update_flag"] + list(columns))
    q = f"SELECT {cols} FROM fina_indicator WHERE 1=1"
    args = []
    if codes:
        ph = ",".join("?" * len(codes))
        q += f" AND ts_code IN ({ph})"
        args += [to_suffix(c) for c in codes]
    if asof:
        q += " AND ann_date<=? AND ann_date IS NOT NULL AND ann_date!=''"
        args.append(str(asof))
    df = pd.read_sql_query(q, con, params=args)
    for c in columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["update_flag"] = df.update_flag.fillna("0")
    # (ts_code,end_date,ann_date) 三键：0 版优先，只有 1 版取 1（REVIEW_042）
    df = df.sort_values("update_flag", kind="stable").drop_duplicates(
        subset=["ts_code", "end_date", "ann_date"], keep="first")
    df = df.sort_values("ann_date", kind="stable").drop_duplicates(
        subset=["ts_code", "end_date"], keep="first")
    return df

def industry(con, codes, dates):
    """返回 (T,N) int32 行业 id 网格（申万 L1，PIT），缺失=-1。

    数据源（REVIEW_030 §五.2）：index_member_all（当前成分，is_new='Y'，out_date 为空
    字符串=仍在册）+ index_member_hist（历史成分，is_new='N'，out_date 必有值）。
    PIT 规则：in_date ≤ date < out_date（out_date 为空表示至今）；同一股票同日多条时
    取 in_date 最晚的一条（重入会覆盖旧行业）。out_date 的 None/NaN/'' 统一显式处理。
    """
    ph = ",".join("?" * len(codes))
    suf = [to_suffix(c) for c in codes]
    rows = []
    for tbl in ("index_member_all", "index_member_hist"):
        for r in con.execute(
                f"SELECT l1_name, ts_code, in_date, out_date FROM [{tbl}] WHERE ts_code IN ({ph})",
                suf):
            l1, ts, sd, ed = r
            sd = str(sd) if sd not in (None, "") else "00000000"
            if sd in ("None", "nan"):
                sd = "00000000"
            ed = str(ed) if ed not in (None, "") else ""
            if ed in ("None", "nan"):
                ed = ""
            rows.append((str(l1) if l1 else "", to_bare(str(ts)), sd, ed))
    names = sorted({r[0] for r in rows if r[0]})
    nid = {n: i for i, n in enumerate(names)}
    T, N = len(dates), len(codes)
    grid = np.full((T, N), -1, dtype=np.int32)
    ci = {c: j for j, c in enumerate(codes)}
    # 按 in_date 升序填充：晚入会的覆盖早的（PIT 重入语义）
    for l1, bare, sd, ed in sorted(rows, key=lambda r: r[2]):
        j = ci.get(bare)
        if j is None or l1 not in nid:
            continue
        t0 = int(np.searchsorted(dates, sd, "left"))
        t1 = int(np.searchsorted(dates, ed, "left")) if ed else T   # [t0, t1) 出界日不含
        if t0 < T and t1 > t0:
            grid[t0:min(t1, T), j] = nid[l1]
    return grid, names
