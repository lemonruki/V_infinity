# -*- coding: utf-8 -*-
"""AlphaPanel：日期×股票网格面板（第二段因子库的统一输入）。

- 价格一律后复权 hfq = 原值 × adj_factor（含 vwap）；vol/amount 用原始值（手/千元）。
- vwap = amount(千元)*1000 / (vol(手)*100)，vol=0 → NaN。
- 排除北交所（.BJ）。
- 停牌/缺行/上市前 → NaN；行业网格 ind：申万一级 id，缺失=-1。
"""
import numpy as np
import pandas as pd


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_industry_map(con, codes=None):
    """返回 DataFrame[con_code, index_code, industry_name, in_date, out_date]（申万 2021 一级）。"""
    q = ("SELECT m.con_code AS ts_code, m.index_code, c.industry_name, "
         "m.in_date, m.out_date FROM index_member m "
         "JOIN index_classify c ON m.index_code=c.index_code "
         "WHERE c.src='SW2021' AND c.level='L1'")
    if codes:
        ph = ",".join("?" * len(codes))
        q += f" AND m.con_code IN ({ph})"
        df = pd.read_sql_query(q, con, params=codes)
    else:
        df = pd.read_sql_query(q, con)
    df["in_date"] = df["in_date"].fillna("00000000")
    df["out_date"] = df["out_date"].fillna("99999999")
    return df


def industry_grid(ind_map, dates, codes):
    """(T,N) 行业 id 网格（int, -1=缺失；按 in/out 日期取当时归属，重叠取 in_date 最新）。"""
    ind_map = ind_map.copy()
    ind_map["in_date"] = ind_map["in_date"].fillna("00000000")
    ind_map["out_date"] = ind_map["out_date"].fillna("99999999")
    dates = np.asarray(dates)
    T, N = len(dates), len(codes)
    out = np.full((T, N), -1, dtype=np.int32)
    names = sorted(ind_map["industry_name"].dropna().unique())
    name_id = {n: i for i, n in enumerate(names)}
    code_pos = {c: j for j, c in enumerate(codes)}
    di = {d: t for t, d in enumerate(dates)}
    sub = ind_map[ind_map.ts_code.isin(code_pos)].sort_values(["ts_code", "in_date"])
    for ts_code, g in sub.groupby("ts_code"):
        j = code_pos[ts_code]
        for _, row in g.iterrows():
            t0 = np.searchsorted(dates.astype(str), str(row["in_date"]), side="left")
            t1 = np.searchsorted(dates.astype(str), str(row["out_date"]), side="left")
            if row["out_date"] != "99999999":
                t1 = max(t1 - 1, t0 - 1)  # out_date 当日已剔除 → 覆盖到前一日
            if t1 >= t0 and t0 < T:
                out[t0:min(t1 + 1, T), j] = name_id.get(row["industry_name"], -1)
    return out, names


class AlphaPanel:
    """字段：open/high/low/close/vwap(hfq)、vol、amount、adj、ret、cap(total_mv)、
    turnover、pb、pe_ttm、ps_ttm、dv_ttm、circ_mv、ind、industry_names。"""

    def __init__(self, dates, codes, fields, ind, industry_names):
        self.dates = np.asarray(dates)
        self.codes = np.asarray(codes)
        self.f = fields
        self.ind = ind
        self.industry_names = industry_names

    def __getitem__(self, k):
        return self.f[k]

    def get(self, k, default=None):
        return self.f.get(k, default)

    def activate(self):
        """装入个股有效交易日上下文（时序算子按个股序列计算，与第一段一致）。"""
        from . import gridops as G
        G.set_context(~np.isnan(self.f["close"]))
        return self


def build_panel(con, codes=None, start="20191202", end="20260930",
                use_sample=False, sample_dir="sample"):
    """构造 AlphaPanel。use_sample=True 时从 sample/*.parquet 读取（30 只开发样本）。"""
    if use_sample:
        daily = pd.read_parquet(f"{sample_dir}/daily.parquet")
        adj = pd.read_parquet(f"{sample_dir}/adj_factor.parquet")
        db = pd.read_parquet(f"{sample_dir}/daily_basic.parquet")
        cal = pd.read_parquet(f"{sample_dir}/trade_cal.parquet")
    else:
        from ..data import load_calendar
        if codes is None:
            codes = [r[0] for r in con.execute(
                "SELECT DISTINCT ts_code FROM daily WHERE ts_code NOT LIKE '%.BJ'")]
            codes = sorted(codes)
        ph = ",".join("?" * len(codes))
        daily = pd.read_sql_query(
            f"SELECT ts_code, trade_date, open, high, low, close, vol, amount, pre_close "
            f"FROM daily WHERE ts_code IN ({ph})", con, params=codes)
        adj = pd.read_sql_query(
            f"SELECT ts_code, trade_date, adj_factor FROM adj_factor WHERE ts_code IN ({ph})",
            con, params=codes)
        db = pd.read_sql_query(
            f"SELECT ts_code, trade_date, turnover_rate, pb, pe_ttm, ps_ttm, dv_ttm, "
            f"total_mv, circ_mv FROM daily_basic WHERE ts_code IN ({ph})", con, params=codes)
        cal = load_calendar(con)
        codes = [c for c in codes if not c.endswith(".BJ")]

    daily = daily[~daily.ts_code.str.endswith(".BJ")]
    for c in ("open", "high", "low", "close", "vol", "amount", "pre_close"):
        daily[c] = _num(daily[c])
    adj["adj_factor"] = _num(adj["adj_factor"])
    db = db.drop(columns=["close"], errors="ignore")
    m = daily.merge(adj[["ts_code", "trade_date", "adj_factor"]], on=["ts_code", "trade_date"], how="left")
    for c in ("turnover_rate", "pb", "pe", "pe_ttm", "ps", "ps_ttm", "dv_ttm",
              "total_mv", "circ_mv", "float_mv"):
        if c in db.columns:
            db[c] = _num(db[c])
    m = m.merge(db, on=["ts_code", "trade_date"], how="left")
    m = m[(m.trade_date >= start) & (m.trade_date <= end)]

    cal = cal[(cal.is_open == "1") if "is_open" in cal.columns else slice(None)]
    dates = sorted(cal[(cal.cal_date >= start) & (cal.cal_date <= end)]["cal_date"].tolist())
    codes = sorted(m.ts_code.unique())
    T, N = len(dates), len(codes)
    di = {d: t for t, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}

    def grid(col):
        g = np.full((T, N), np.nan)
        r = m[m[col].notna()]
        ii = r["trade_date"].map(di).to_numpy()
        jj = r["ts_code"].map(ci).to_numpy()
        g[ii, jj] = r[col].to_numpy(float)
        return g

    adjg = grid("adj_factor")
    fields = {}
    for c in ("open", "high", "low", "close"):
        fields[c] = grid(c) * adjg
    vol = grid("vol"); amount = grid("amount")
    fields["vol"] = vol
    fields["amount"] = amount
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_raw = amount * 1000.0 / (vol * 100.0)
    fields["vwap"] = vwap_raw * adjg
    fields["adj"] = adjg
    ret = np.full((T, N), np.nan)
    cl = fields["close"]
    ret[1:] = cl[1:] / cl[:-1] - 1.0
    fields["ret"] = ret
    for c in ("turnover_rate", "pb", "pe", "pe_ttm", "ps", "ps_ttm", "dv_ttm", "float_mv"):
        if c in m.columns:
            fields[c] = grid(c)
    fields["cap"] = grid("total_mv")
    fields["circ_mv"] = grid("circ_mv")

    # 指数收益（沪深300，缺日用前值填充后取收益）
    try:
        idx = pd.read_sql_query(
            "SELECT trade_date, close FROM index_daily WHERE ts_code='000300.SH' "
            "AND trade_date>=? AND trade_date<=?", con, params=[start, end])
    except Exception:
        idx = None
    if idx is not None:
        idx["close"] = _num(idx["close"])
        idx = idx.sort_values("trade_date")
        ic = dict(zip(idx["trade_date"], idx["close"]))
        prev = None
        col = np.full(T, np.nan)
        for t, d in enumerate(dates):
            c = ic.get(d, np.nan)
            if not np.isnan(c):
                col[t] = c if prev is None else c / prev - 1
                prev = c
        fields["idx_ret"] = col
        fields["idx_close"] = np.full(T, np.nan)
        cl_ = [ic.get(d, np.nan) for d in dates]
        fields["idx_close"] = np.asarray(cl_, float)
    else:
        fields["idx_ret"] = np.full(T, np.nan)

    ind_map = load_industry_map(con, codes) if not use_sample else pd.read_parquet(
        f"{sample_dir}/sw_member.parquet").query("level=='L1' and src=='SW2021'")
    ind_map = ind_map[~ind_map.ts_code.str.endswith(".BJ")]
    ind, names = industry_grid(ind_map, dates, codes)
    return AlphaPanel(dates, codes, fields, ind, names)
