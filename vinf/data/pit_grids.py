# -*- coding: utf-8 -*-
"""C3a 按时点（PIT）的 T×N 网格接口：把日频/公告类表变成 base 里的网格，供特征读取。

决策约定：t 日收盘后决策（计划约 21:35 生成），t+1 开盘成交。网格第 t 行 = 第 t 日决策时
**已经可以知道**的信息。各表的可用规则（审查方 2026-10-12 定稿，改动须经审查方）：

| 表 | 规则 | 第 t 行用到的数据 |
|---|---|---|
| daily_basic（moneyflow 待 SCHEMA 补表后同此） | 当日收盘后发布，t 日决策可用（info_cutoff=close_t） | trade_date = t |
| margin_detail | t 日数据 t+1 早上才发布，深市更晚：沪市滞后 1 个交易日、深市滞后 2 个交易日 | 沪：t 的前 1 个交易日；深：前 2 个交易日 |
| top10_holders | 按 ann_date 对齐，公告日的**下一个交易日**起可用（盘后公告当天用不上） | ann_date < t |
| index_member_all（申万行业成分） | 进出都滞后一个交易日：in_date 的下一个交易日起生效；out_date 之后的第一个交易日仍沿用，再往后失效；同时有效取 in_date 最晚的 | in_date < t，且 out_date ≥ t 的前一个交易日 |
| forecast / express / stk_holdertrade（R1b：业绩预告、快报、股东增减持） | 按 ann_date 的下一个交易日落在事件行上（不向后延续） | ann_date < t |
| share_float（R1b：限售解禁） | 解禁安排在公告日的下一个交易日起可知；第 t 行汇总 float_date 落在 [dates[t] − 7 天, dates[t] + 30 天]（自然日）且已公告的解禁；比例 = 解禁股数（股 → 万股）÷ 公告前一交易日的 daily_basic.float_share（D-R1b-3）；汇总前按 6 列完全相同去重（补充二十一） | ann_date < t |
| pledge_stat（R1b：股权质押，周度） | 没有发布日期列：截止日 end_date 的下一个交易日再往后 PLEDGE_LAG（5）个交易日起可用，向后延续 | end_date 的下一交易日 + 5 ≤ t |
| daily 的 high / low（R1c：E1） | close_t，与 limit_touch 同源 | trade_date = t |
| stk_holdernumber（R1c：E2 股东户数） | 按 ann_date 的下一个交易日起可用，向后延续；变化只和公告时已公告的上一期比 | ann_date < t |
| top_inst（R1c：E3 龙虎榜席位） | 上榜日 trade_date 晚间才完整发布：按 trade_date 的下一个交易日落在事件行上 | trade_date < t |
| stk_surv（R1c2：E11 机构调研） | 没有发布日期：调研日 surv_date 的下一个交易日再往后 SURV_LAG（5）个交易日落在事件行上 | surv_date 的下一交易日 + 5 = t |
| repurchase（R1c2：E12 回购） | 按 ann_date 的下一个交易日落在事件行上；只取每个回购的预案公告 | ann_date < t |
| block_trade（R1c2：E13 大宗交易） | 交易日晚间发布：按 trade_date 的下一个交易日落在事件行上；折价用当天收盘价（daily.close）算 | trade_date < t |
| cyq_perf（R1c2：E14 筹码） | Tushare 盘后计算、次日才可得：trade_date 的数据从下一个交易日起用（滞后 1 个交易日） | trade_date = t 的前 1 个交易日 |
| income 等财报 | 按实际公告日（f_ann_date 优先，空则 ann_date）的下一个交易日起可用；更正从更正公告的下一个交易日起替换数值，之前的历史保留首次公告的值，**严禁回填** | 公告日 < t 的最新一次公告 |

close_t 假设（daily_basic、moneyflow）：这两张表在 t 日收盘后入库、早于 21:35 的计划生成。
**由 Zcode 在本机核对实际入库时间**；若有晚于 21:35 入库的日子，需改成滞后 1 日。

S10：构造 PITGrids 时必须显式给 family，并在这里统一过一次封存守卫：
- 窗口触碰 2016–2019 或 2026+ → protocol.guard_range（未登记解封直接报错）；
- 非 A1016 家族的窗口晚于 SEAL3_TO（20231229）→ protocol.check_holdout_access（一次性）；
- 公告类表要读窗口开始以前的历史（history_start 早于窗口）同样要过 guard_range；
  默认 history_start = 窗口第一天，不读窗口前的数据（窗口初期这些网格是 NaN，属预热）。
- 例外（审查方 2026-10-12 裁定）：**财报类表**（income / balancesheet / cashflow 及其公告日期）
  允许为特征输入回看窗口前的历史，用 fin_history_start 指定，最早到窗口起点前 3 年且不早于
  FIN_HISTORY_FLOOR（20170101）。这是特征输入的历史回看（SUE、同比的预热），**不是在封存段上
  做检验**：不读 2020 年以前的任何价格、收益、标签类数据，窗口前读取逐条记在 pre_window_reads。

每个网格都可以附带一个“信息日期”网格（return_info=True，键名后缀 __info，值为 YYYYMMDD 浮点），
记录该格用到的数据的日期（行情日或公告日）。audit_info_dates 用它核对 PIT 规则，
Zcode 可以直接在真实数据上跑。
"""
import numpy as np
import pandas as pd

from .core import to_suffix

DECISION_CUTOFF_HHMM = "2135"                 # 计划生成时刻（核对入库时间用）
MARGIN_LAG = {"SH": 1, "SZ": 2}               # 交易日；规则 1（2026-10-12 裁定）：沪市 1 日、深市 2 日
# C3d：涨停股列表（Tushare limit_list_d 官方字段名；SCHEMA 尚未收录，运行时缺列直接报错）
LIMIT_LIST_COLS = ("fd_amount",)              # 封单金额（元）
# limit_list_d 的 limit 字段：U 涨停、Z 炸板、D 跌停。三类分开读，不混用（2026-10-12 裁定）
LIMIT_KINDS = {"U": "涨停", "Z": "炸板", "D": "跌停"}
# C3c 财报派生指标：字段 → 简称（网格键 fin_<简称>_yoy / fin_<简称>_sue）
FIN_METRIC_FIELDS = {"n_income_attr_p": "ni", "revenue": "rev"}
SUE_LOOKBACK = 8                              # SUE 分母：此前最多 8 个季度的同比差
SUE_MIN_QUARTERS = 4                          # 至少 4 个才计算
FIN_HISTORY_FLOOR = "20170101"                # 财报回看的最早日期（裁定，见模块说明）
FIN_HISTORY_MAX_YEARS = 3                     # 财报回看最多到窗口起点前几年
PRE_WINDOW_YEARS = 3                          # 判断“是否首次公告”时最多往窗口前看几年（只看日期）

DAILY_BASIC_COLS = ("turnover_rate", "volume_ratio", "pe_ttm", "pb", "circ_mv")
# moneyflow：表与字段名按 Tushare 官方文档（SCHEMA 尚未收录，运行时缺列直接报错）。
# 金额单位万元，量单位手；sm/md/lg/elg = 小单/中单/大单/特大单。
MONEYFLOW_COLS = ("buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount",
                  "buy_sm_amount", "sell_sm_amount", "buy_md_amount", "sell_md_amount",
                  "net_mf_amount")
FIN_TABLES = ("income", "balancesheet", "cashflow")
# R1b（E6–E9）：信息面事件表，Tushare 官方表名与字段名；SCHEMA 尚未收录，运行时缺列直接报错
FORECAST_COLS = ("ts_code", "ann_date", "end_date", "type", "p_change_min", "p_change_max")
EXPRESS_COLS = ("ts_code", "ann_date", "end_date", "yoy_net_profit")
HOLDERTRADE_COLS = ("ts_code", "ann_date", "holder_type", "in_de", "change_ratio")
FLOAT_COLS = ("ts_code", "ann_date", "float_date", "float_share", "holder_name", "share_type")   # float_share：股（补充二十一）
# 补充二十一：汇总前去重——这 6 列完全相同的行只保留一条（本机诊断：同一键重复 3,096,510 行）。
FLOAT_DEDUP_KEY = ("ts_code", "ann_date", "float_date", "float_share", "holder_name", "share_type")
FLOAT_BASE_COLS = ("ts_code", "trade_date", "float_share")   # D-R1b-8：窗口前的 daily_basic 只读这三列
PLEDGE_COLS = ("ts_code", "end_date", "pledge_ratio")
PLEDGE_LAG = 5                                  # 交易日：周度质押统计没有发布日期，按截止日后 5 个交易日才可用
# 带报告期、且“公告日早于报告期末”不可能成立的表（审查方 10-18 15:50，补充七第 3 条）：源数据里这样的行是日期错误，
# 读取时剔除并计数（period_drops）。forecast（业绩预告）不在内：预告可以早于报告期末公告。
PERIOD_TABLES = ("top10_holders", "stk_holdernumber", "express", "income", "balancesheet", "cashflow")
# 解禁比例（补充七第 3 条）：share_float.float_share 换算成万股的系数。Zcode 10-19 用 scripts/diag_unlock_ratio.py 在本机
# 确认（设计期 20200102..20231229，implied ÷ 表内 float_ratio 的中位数 9905 ≈ 1e4）：float_share 的单位是“股”，
# daily_basic.float_share 是万股，所以系数是 1e-4（补充二十一；以前的 1.0 把比例放大了 1 万倍）。
# UNLOCK_RATIO_CAP：单格解禁比例之和的上限（占流通盘 %），超过的截到上限并计数。
FLOAT_SHARE_TO_WAN = 1e-4
UNLOCK_RATIO_CAP = 300.0
UNLOCK_BEFORE_DAYS, UNLOCK_AFTER_DAYS = 30, 7   # 自然日：解禁前约 20 个交易日到解禁后约 5 个交易日
# R1c（E1–E3）
HOLDERNUM_COLS = ("ts_code", "ann_date", "end_date", "holder_num")
TOP_INST_COLS = ("ts_code", "trade_date", "exalter", "buy", "sell", "net_buy")
INST_SEAT = "机构专用"                            # 龙虎榜机构席位的营业部名称
# R1c2（E10–E14）
SURV_COLS = ("ts_code", "surv_date", "rece_org")
SURV_LAG = 5                                    # 交易日：调研记录没有发布日期，保守滞后
REPURCHASE_COLS = ("ts_code", "ann_date", "proc", "amount", "vol", "high_limit")
REPURCHASE_PLAN = "预案"                         # proc 含“预案”的公告视为回购计划的首次公告
BLOCK_COLS = ("ts_code", "trade_date", "price", "amount")
BLOCK_DEEP = -0.05                              # 折价 ≥ 5%
CYQ_LAG = 1                                     # 交易日：Tushare 盘后计算，次日才可得
BLOCK_LAG = 1                                   # 交易日：大宗交易在交易日晚间发布
CYQ_COLS = ("winner_rate", "weight_avg", "cost_15pct", "cost_50pct", "cost_85pct")
SW_TABLE = "index_member_all"                  # 申万行业成分（Tushare 官方表名与字段名；SCHEMA 尚未收录）
SW_LEVELS = ("l1",)                            # C8 只做一级行业


def _is_a1016(family):
    return family == "A1016" or str(family).startswith("A1016_")


def s10_guard(family, start, end, history_start=None):
    """PIT 网格读取的封存守卫（见模块说明）。family 必填。"""
    from vinf.research import protocol as P
    if not family or not isinstance(family, str):
        raise ValueError("PITGrids 需要显式传 family（S10）")
    P.guard_range(str(start), str(end))
    if history_start is not None and str(history_start) < str(start):
        P.guard_range(str(history_start), str(start), unseal=True,
                      purpose="pit_history", study=family)
    if not _is_a1016(family) and str(end) > P.SEAL3_TO:
        P.check_holdout_access(family)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _ann_col(df):
    """实际公告日：f_ann_date 优先，空则 ann_date。"""
    if "f_ann_date" in df.columns:
        f = df["f_ann_date"].astype("string").fillna("").str.strip()
        a = df["ann_date"].astype("string").fillna("").str.strip()
        return f.where(f != "", a)
    return df["ann_date"].astype("string").fillna("").str.strip()


def next_trade_idx(dates, day):
    """严格晚于 day 的第一个交易日在 dates 里的下标（= 公告日的下一个交易日）。"""
    return np.searchsorted(np.asarray(dates), np.asarray(day, dtype=object), side="right")


def audit_info_dates(info, dates, *, strict):
    """核对信息日期网格：strict=True 要求 info < dates[t]（滞后/公告类），
    False 要求 info ≤ dates[t]（close_t 类）。返回违规格数（0 = 通过）。"""
    d = np.array([float(x) for x in dates])[:, None]
    ok = np.isnan(info) | ((info < d) if strict else (info <= d))
    return int((~ok).sum())


class PITGrids:
    """按 PIT 规则从只读连接构造 T×N 网格。dates 是升序交易日（base["dates"]），codes 是 6 位裸码。"""

    def __init__(self, con, dates, codes, *, family, history_start=None, fin_history_start=None):
        self.con = con
        self.dates = [str(d) for d in dates]
        self.codes = [str(c) for c in codes]
        self.T, self.N = len(self.dates), len(self.codes)
        self.family = family
        self.history_start = str(history_start) if history_start else self.dates[0]
        s10_guard(family, self.dates[0], self.dates[-1], self.history_start)
        self.pre_window_reads = []                       # (表, 起点)：窗口前读取的审计记录
        self.period_drops = {}                           # 表 → 剔除的“公告日早于报告期末”的行数
        self.unlock_stats = {}                           # 解禁比例的分布与截断计数
        self.fin_start = self.history_start
        if fin_history_start is not None:
            fs = str(fin_history_start)
            lo = (pd.Timestamp(self.dates[0])
                  - pd.DateOffset(years=FIN_HISTORY_MAX_YEARS)).strftime("%Y%m%d")
            if fs < FIN_HISTORY_FLOOR or fs < lo:
                raise ValueError(f"fin_history_start={fs} 早于允许的最早日期 "
                                 f"max({FIN_HISTORY_FLOOR}, 窗口起点前 {FIN_HISTORY_MAX_YEARS} 年={lo})")
            self.fin_start = min(fs, self.history_start)
        self._di = {d: t for t, d in enumerate(self.dates)}
        self._ci = {c: j for j, c in enumerate(self.codes)}
        self._suf = [to_suffix(c) for c in self.codes]

    # ---------- 通用 ----------
    def _drop_ann_before_period(self, table, df, ann_col="ann"):
        """剔除公告日早于报告期末的行（源数据日期错误；补充七第 3 条），并记下行数。只对 PERIOD_TABLES。"""
        if table not in PERIOD_TABLES or not len(df):
            self.period_drops.setdefault(table, 0)
            return df
        end = df["end_date"].astype("string").fillna("").str.strip()
        ann = df[ann_col].astype("string").fillna("").str.strip()
        bad = ((ann != "") & (end != "") & (ann < end)).to_numpy(bool)
        self.period_drops[table] = self.period_drops.get(table, 0) + int(bad.sum())
        return df[~bad]

    def _columns(self, table):
        return {r[1] for r in self.con.execute(f"PRAGMA table_info([{table}])")}

    def _need(self, table, cols):
        have = self._columns(table)
        miss = [c for c in cols if c not in have]
        if miss:
            raise KeyError(f"{table} 缺少列 {miss}（以 docs/SCHEMA.md 与 PRAGMA table_info 为准，不猜列名）")

    def _read(self, table, cols, where, params, *, distinct=False):
        out = []
        for i in range(0, len(self._suf), 500):
            batch = self._suf[i:i + 500]
            ph = ",".join("?" * len(batch))
            out.append(pd.read_sql_query(
                f"SELECT {'DISTINCT ' if distinct else ''}{', '.join(cols)} FROM [{table}] "
                f"WHERE ts_code IN ({ph}) AND {where}",
                self.con, params=batch + list(params)))
        df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)
        df["j"] = df["ts_code"].astype(str).str[:6].map(self._ci)
        return df[df["j"].notna()].assign(j=lambda x: x["j"].astype(int))

    def _prior_keys(self, table, has_f_ann, keys, start=None):
        """裁定 3：[start − PRE_WINDOW_YEARS 年, start) 之间公告过的 (股票, 报告期[, 报告类型]) 集合。
        只选键列、只按日期列过滤，不读任何数值列（_prior_keys_sql 有 sqlite 授权回调测试）。
        财报表的下界另受 FIN_HISTORY_FLOOR 约束（2017 年以前一律不读，日期也不读）。"""
        start = start or self.history_start
        lo = (pd.Timestamp(start) - pd.DateOffset(years=PRE_WINDOW_YEARS)).strftime("%Y%m%d")
        if table in FIN_TABLES:
            lo = max(lo, FIN_HISTORY_FLOOR)
        if lo >= start:
            return set()
        sql_cols, where = _prior_keys_sql(has_f_ann, keys)
        df = self._read(table, sql_cols, where, (lo, start), distinct=True)
        return set(zip(*(df[c].astype(str) for c in ("ts_code", *keys))))

    def _daily_grids(self, table, cols, lag_by_exch, return_info):
        self._need(table, ("ts_code", "trade_date", *cols))
        df = self._read(table, ("ts_code", "trade_date", *cols),
                        "trade_date>=? AND trade_date<=?", (self.dates[0], self.dates[-1]))
        df["t"] = df["trade_date"].astype(str).map(self._di)
        df = df[df["t"].notna()]
        t = df["t"].astype(int).to_numpy()
        j = df["j"].to_numpy()
        exch = np.array([s[-2:] for s in self._suf])
        lag = np.array([lag_by_exch.get(e, max(lag_by_exch.values())) for e in exch])
        out = {}
        raw_info = np.full((self.T, self.N), np.nan)
        raw_info[t, j] = [float(self.dates[k]) for k in t]
        for c in cols:
            raw = np.full((self.T, self.N), np.nan)
            raw[t, j] = _num(df[c]).to_numpy(float)
            out[c] = self._shift_rows(raw, lag)
        if return_info:
            out["__info"] = self._shift_rows(raw_info, lag)
        return out

    def _shift_rows(self, g, lag):
        """按列把网格往后挪 lag[j] 行（第 t 行用第 t-lag 行的数据），前 lag 行为 NaN。"""
        out = np.full_like(g, np.nan)
        for k in np.unique(lag):
            cols = lag == k
            if k == 0:
                out[:, cols] = g[:, cols]
            else:
                out[k:, cols] = g[:-k, cols]
        return out

    def _events_to_grid(self, j, avail_date, values, order):
        """事件 → 网格：每条事件从 avail_date 的下一个交易日起生效，向后延续到被同股更新的事件替换。
        values: {名字: 数组}；order：同一天生效多条时，order 大的覆盖小的。"""
        eff = next_trade_idx(self.dates, avail_date.astype(object))
        keep = eff < self.T
        ev = pd.DataFrame({"t": eff[keep], "j": j[keep], "o": np.asarray(order)[keep]})
        for k, v in values.items():
            ev[k] = np.asarray(v, float)[keep]
        ev = ev.sort_values(["j", "t", "o"]).drop_duplicates(["j", "t"], keep="last")
        out = {}
        for k in values:
            g = np.full((self.T, self.N), np.nan)
            g[ev["t"].to_numpy(), ev["j"].to_numpy()] = ev[k].to_numpy()
            out[k] = pd.DataFrame(g).ffill().to_numpy()
        return out

    # ---------- 各表 ----------
    def daily_basic(self, cols=DAILY_BASIC_COLS, *, return_info=False):
        """close_t：第 t 行 = trade_date t 的 daily_basic（收盘后发布，21:35 前入库的假设由 Zcode 核对）。"""
        g = self._daily_grids("daily_basic", tuple(cols), {"SH": 0, "SZ": 0}, return_info)
        return self._rename(g, {c: c for c in cols}, "daily_basic")

    def moneyflow(self, cols=MONEYFLOW_COLS, *, return_info=False):
        """规则 2：close_t，第 t 行 = trade_date t 的 moneyflow（收盘后发布，21:35 前入库的假设由 Zcode 核对）。
        键名 mf_<列>（万元）。"""
        g = self._daily_grids("moneyflow", tuple(cols), {"SH": 0, "SZ": 0}, return_info)
        return self._rename(g, {c: f"mf_{c}" for c in cols}, "moneyflow")

    def limit_touch(self, *, return_info=False):
        """C3d：盘中触及涨停（最高价 ≥ 涨停价，原价比较，按分取整）。close_t：daily 与 stk_limit
        都在 t 日收盘后入库（与 load_base 同源）。键名 touch_lu，1.0 / 0.0，无行情为 NaN。
        与 base 的 close_lu 合用可得“炸板”（触及涨停但收盘未封住）。"""
        hi = self._daily_grids("daily", ("high",), {"SH": 0, "SZ": 0}, return_info)
        up = self._daily_grids("stk_limit", ("up_limit",), {"SH": 0, "SZ": 0}, False)
        h, u = hi["high"], up["up_limit"]
        ok = np.isfinite(h) & np.isfinite(u)
        out = {"touch_lu": np.where(ok, (np.round(h, 2) >= np.round(u, 2) - 1e-9).astype(float),
                                    np.nan)}
        if return_info:
            out["limit_touch__info"] = hi["__info"]
        return out

    def limit_list(self, cols=LIMIT_LIST_COLS, *, kind="U", return_info=False):
        """C3d：涨停股列表 limit_list_d（Tushare 官方表名与字段名；SCHEMA 尚未收录，运行时缺列直接报错）。
        按 limit 字段只取一类行：kind="U" 涨停（默认）、"Z" 炸板、"D" 跌停，三类不混用；
        close_t（收盘后发布，21:35 前入库的假设待 Zcode 核对）。
        键名：U 为 ll_<列>，Z / D 为 ll_z_<列> / ll_d_<列>；当天没有该类行 → NaN（特征里按 0 处理）。
        fd_amount 为封单金额（元）；U 行是涨停价上的买单，D 行是跌停价上的卖单，含义不同。"""
        if kind not in LIMIT_KINDS:
            raise ValueError(f"kind 只能是 {tuple(LIMIT_KINDS)}（U 涨停、Z 炸板、D 跌停）：{kind!r}")
        self._need("limit_list_d", ("ts_code", "trade_date", "limit", *cols))
        df = self._read("limit_list_d", ("ts_code", "trade_date", *cols),
                        "trade_date>=? AND trade_date<=? AND [limit]=?",
                        (self.dates[0], self.dates[-1], kind))
        df["t"] = df["trade_date"].astype(str).map(self._di)
        df = df[df["t"].notna()]
        t, j = df["t"].astype(int).to_numpy(), df["j"].to_numpy()
        pre = "ll_" if kind == "U" else f"ll_{kind.lower()}_"
        out = {}
        for c in cols:
            g = np.full((self.T, self.N), np.nan)
            g[t, j] = _num(df[c]).to_numpy(float)
            out[f"{pre}{c}"] = g
        if return_info:
            info = np.full((self.T, self.N), np.nan)
            info[t, j] = [float(self.dates[k]) for k in t]
            out["limit_list__info" if kind == "U" else f"limit_list_{kind.lower()}__info"] = info
        return out

    def margin(self, cols=("rzye",), *, lag=None, return_info=False):
        """规则 1：第 t 行 = 沪市前 1 个、深市前 2 个交易日的 margin_detail（单位元，见 SCHEMA 的 2026-10-12 更正）。
        键名 margin_<列>_lag。lag 默认 MARGIN_LAG（按交易所），任何交易所小于 1 都拒绝。
        rzye 在 SCHEMA 里；rzmre 等其他列按 Tushare 官方字段名，运行时缺列直接 KeyError。"""
        lag = dict(MARGIN_LAG if lag is None else lag)
        if min(lag.values()) < 1:
            raise ValueError("margin_detail 必须至少滞后 1 个交易日（PIT 规则 1）")
        g = self._daily_grids("margin_detail", tuple(cols), lag, return_info)
        return self._rename(g, {c: f"margin_{c}_lag" for c in cols}, "margin")

    def top10(self, *, return_info=False):
        """规则 3：十大股东按 ann_date 的下一个交易日起可用。
        top10_ratio：该报告期前十大股东持股比例合计（%）；
        top10_ratio_chg：与同股上一个报告期之差（上一期必须在本期公告时已公告）。
        同一报告期多次公告时只用第一次公告的名单。"""
        self._need("top10_holders", ("ts_code", "ann_date", "end_date", "hold_ratio"))
        df = self._read("top10_holders", ("ts_code", "ann_date", "end_date", "hold_ratio"),
                        "ann_date>=? AND ann_date<=?", (self.history_start, self.dates[-1]))
        df = self._drop_ann_before_period("top10_holders", df, "ann_date")
        prior = self._prior_keys("top10_holders", False, ("end_date",))
        if prior:                                  # 窗口前已公告过的报告期：不是首次公告，整期不用
            key = zip(df["ts_code"].astype(str), df["end_date"].astype(str))
            df = df[np.array([k not in prior for k in key], dtype=bool)]   # 空表时也按行过滤
        df["ann"] = df["ann_date"].astype(str)
        df["hold_ratio"] = _num(df["hold_ratio"])
        first = df.groupby(["j", "end_date"])["ann"].transform("min")
        df = df[df["ann"] == first]
        rep = (df.groupby(["j", "end_date"], as_index=False)
                 .agg(ann=("ann", "first"), ratio=("hold_ratio", "sum"))
                 .sort_values(["j", "end_date"]))
        rep["chg"] = _change_vs_known_previous(rep)
        rep["info"] = rep["ann"].astype(float)
        # 晚到的旧报告期不覆盖新报告期（与 fin 相同）
        rep["eff"] = next_trade_idx(self.dates, rep["ann"].to_numpy(object))
        rep["end_f"] = rep["end_date"].astype(float)
        rep = rep.sort_values(["j", "eff", "end_f"])
        rep = rep[rep["end_f"] >= rep.groupby("j")["end_f"].cummax()]
        g = self._events_to_grid(rep["j"].to_numpy(), rep["ann"].to_numpy(),
                                 {"top10_ratio": rep["ratio"], "top10_ratio_chg": rep["chg"],
                                  "__info": rep["info"]},
                                 order=rep["end_date"].astype(float))
        if not return_info:
            g.pop("__info")
        else:
            g["top10__info"] = g.pop("__info")
        return g

    def fin_events(self, table, fields, *, report_type="1"):
        """财报的公告事件表（首次公告 + 更正），每行一次公告：
        j、end_date、ann（实际公告日，f_ann_date 优先）、eff（生效行 = 公告日的下一个交易日）、
        is_first（是否该报告期的第一次公告）、各字段数值。
        is_first 的判定会查“窗口前（最多 PRE_WINDOW_YEARS 年）是否已公告过同一报告期”，
        只读日期列，不读数值。C3c 的增速、SUE 用这张表。"""
        if table not in FIN_TABLES:
            raise ValueError(f"未登记的财报表 {table}")
        cols = ["ts_code", "ann_date", "end_date", "report_type", *fields]
        has_f = "f_ann_date" in self._columns(table)
        if has_f:
            cols.insert(2, "f_ann_date")
        self._need(table, cols)
        ann_sql = _ann_sql(has_f)
        if self.fin_start < self.dates[0]:
            self.pre_window_reads.append((table, self.fin_start))
        df = self._read(table, cols, f"report_type=? AND {ann_sql}>=? AND {ann_sql}<=?",
                        (str(report_type), self.fin_start, self.dates[-1]))
        prior = self._prior_keys(table, has_f, ("end_date", "report_type"), start=self.fin_start)
        df["_prior"] = np.array([k in prior for k in zip(df["ts_code"].astype(str),
                                                         df["end_date"].astype(str),
                                                         df["report_type"].astype(str))],
                                dtype=bool)                  # 空表时也是布尔列（否则 df[~...] 变成选列）
        df["ann"] = _ann_col(df)
        df = df[df["ann"] != ""].copy()
        df = self._drop_ann_before_period(table, df).copy()      # 实际公告日（f_ann_date 优先）早于报告期末
        df["is_first"] = False
        first = first_announcements(df[~df["_prior"]])
        df.loc[first.index, "is_first"] = True
        df["eff"] = next_trade_idx(self.dates, df["ann"].to_numpy(object))
        df["end_f"] = df["end_date"].astype(float)
        for f in fields:
            df[f] = _num(df[f])
        return df.drop(columns=["_prior"]).sort_values(["j", "eff", "end_f", "ann"])

    def fin(self, table, fields, *, report_type="1", return_info=False):
        """规则 4（审查方 2026-10-12 裁定）：财报（累计口径，按报告期）。
        - 首次公告从公告日（f_ann_date 优先）的下一个交易日起可用；
        - 更正从**更正公告**的下一个交易日起替换数值；更正之前的历史保留首次公告的值，严禁回填；
        - 第 t 行给出“t 日已知的最新报告期”的当时最新数值；晚到的旧报告期（及其更正）不覆盖新报告期。
        键名 fin_<字段>，另给 fin_end_date（报告期 YYYYMMDD 浮点）。"""
        ev = self.fin_events(table, fields, report_type=report_type)
        ev = ev[ev["end_f"] >= ev.groupby("j")["end_f"].cummax()]
        vals = {f"fin_{f}": ev[f] for f in fields}
        vals["fin_end_date"] = ev["end_f"]
        vals["__info"] = ev["ann"].astype(float)
        g = self._events_to_grid(ev["j"].to_numpy(), ev["ann"].to_numpy(), vals,
                                 order=ev["end_f"] * 1e8 + ev["ann"].astype(float))
        info = g.pop("__info")
        if return_info:
            g["fin__info"] = info
        return g

    def fin_metrics(self, table="income", fields=FIN_METRIC_FIELDS, *, report_type="1",
                    return_info=False):
        """C3c：按公告日对齐的增速与 SUE（规则 4、5）。
        对每只股票按公告日先后处理全部公告（首次 + 更正）：每个公告日先把当天公告的数值写进
        “截至当日已知的各报告期数值”，再只用这份状态计算最新已知报告期 L 的指标，
        从公告日的下一个交易日起生效。更正因此从自己的公告日起进入计算，不回填。
        - fin_<简称>_yoy：累计口径同比 = (YTD(L) − YTD(L−4)) / |YTD(L−4)|；
        - fin_<简称>_sue：季节性随机游走 SUE。单季值 sq（一季度 = YTD，其余 = YTD − 上一季 YTD），
          d(q) = sq(q) − sq(q−4)；SUE = d(L) / std(d(L−1..L−SUE_LOOKBACK))（ddof=1），
          分母只用公告时已知的历史季度，至少 SUE_MIN_QUARTERS 个。
        默认只有窗口内的公告进入状态，窗口初期需要 1–2 年预热；构造时给 fin_history_start
        （最早 20170101、且不早于窗口前 3 年）则窗口前的财报公告也进入状态（只读财报表）。"""
        ev = self.fin_events(table, tuple(fields), report_type=report_type)
        ev = ev[ev["end_date"].astype(str).str[4:].isin(("0331", "0630", "0930", "1231"))]
        keys = [(f"fin_{s}_yoy", f"fin_{s}_sue") for s in fields.values()]
        out_j, out_ann, out = [], [], {k: [] for pair in keys for k in pair}
        for j, g in ev.sort_values(["j", "ann"], kind="stable").groupby("j", sort=False):
            state = {}                                   # 季度序号 → {字段: 截至当日已知的 YTD}
            final = _final_state(g, fields)              # 只给泄漏测试的变体用
            for day, rows in g.groupby("ann", sort=True):
                for _, r in rows.iterrows():
                    state[_qidx(r["end_date"])] = {f: r[f] for f in fields}
                st = _state_for_metrics(state, final)
                L = max(state)
                out_j.append(j)
                out_ann.append(day)
                for f, (k_yoy, k_sue) in zip(fields, keys):
                    out[k_yoy].append(_yoy(st, L, f))
                    out[k_sue].append(_sue(st, L, f))
        vals = {k: np.asarray(v, float) for k, v in out.items()}
        ann = np.asarray(out_ann, dtype=object)
        vals["__info"] = ann.astype(float) if len(ann) else np.array([], float)
        g = self._events_to_grid(np.asarray(out_j, int), ann, vals,
                                 order=vals["__info"])
        info = g.pop("__info")
        if return_info:
            g["fin_metrics__info"] = info
        return g

    def industry(self, level="l1", *, return_info=False):
        """C8：PIT 申万行业网格，键名 sw_<level>（如 sw_l1），值为行业代码的 6 位数字（如 801010.0），
        缺失为 NaN。用 Tushare index_member_all 的 ts_code、<level>_code、in_date、out_date
        （运行时缺列直接报错）。

        规则：进出都滞后一个交易日。一条成分记录在 in_date 的**下一个交易日**起生效（与公告类表相同，
        in_date 当天的计划用不上）；退出同样晚一个交易日——out_date 之后的第一个交易日仍沿用旧记录，
        再往后才失效（调整当晚才发布时，当天的计划看到的还是旧行业；out_date 记成新 in_date 当天或前一天
        两种口径都不会留出空档）；out_date 为空表示仍然有效。即第 t 行用 in_date < dates[t] 且
        out_date ≥ dates[t−1] 的记录（第 0 行用 out_date ≥ dates[0]）；同一股票有多条同时有效时取 in_date
        最晚的一条（调整日的新旧重叠由新记录覆盖）。只读窗口内有效过的记录（in_date 早于窗口末日、
        out_date 不早于窗口首日），这些记录的 in_date 可以早于窗口——那是行业归属的起始日，不是行情或标签。
        行业代码转成数字而不是按出现顺序编号，截断窗口后同一行业的值不变（截断一致）。

        **已知限制（D-C8-5，2026-10-12 本机证实）**：本机 index_member_all 只有当前截面——out_date 全空，
        2021 年以前按 2021 版回填。上面的规则在这份数据上等于“用当前分类回填全部历史”，sw_l1 **不是 PIT**。
        因此 walk_forward_predict 默认不做行业中性化（要用必须显式传 industry），事件研究用到 sw_l1 时
        报告标注“行业 = 当前截面”。sw_l1 不进 ALLOWED_INPUTS。"""
        if level not in SW_LEVELS:
            raise ValueError(f"industry 只支持 {SW_LEVELS}")
        col = f"{level}_code"
        self._need(SW_TABLE, ("ts_code", col, "in_date", "out_date"))
        df = self._read(SW_TABLE, ("ts_code", col, "in_date", "out_date"),
                        "in_date < ? AND (out_date IS NULL OR out_date = '' OR out_date >= ?)",
                        (self.dates[-1], self.dates[0]))
        code = df[col].astype(str).str.strip()
        bad = ~code.str.match(r"^\d{6}")
        if bad.any():
            raise ValueError(f"{SW_TABLE}.{col} 有不是 6 位数字开头的代码：{sorted(set(code[bad]))[:5]}")
        ind = df["in_date"].astype(str).str.strip()
        out = df["out_date"].astype("string").fillna("").str.strip()
        t0 = next_trade_idx(self.dates, ind.to_numpy(dtype=object))               # 生效：in_date 的下一个交易日
        # 失效：最后一个 ≤ out_date 的交易日再往后一个交易日仍有效（第 0 行不往前借）
        last = np.searchsorted(np.asarray(self.dates), out.to_numpy(dtype=object), side="right")
        t1 = np.where(out == "", self.T, np.minimum(np.where(last > 0, last + 1, 0), self.T))
        val = code.str[:6].astype(float).to_numpy()
        g = np.full((self.T, self.N), np.nan)
        info = np.full((self.T, self.N), np.nan)
        order = np.lexsort((ind.to_numpy(dtype=str), df["j"].to_numpy()))        # 同股按 in_date 升序，后者覆盖
        jj, ind_f = df["j"].to_numpy(), ind.astype(float).to_numpy()
        for r in order:
            a, b = int(t0[r]), int(t1[r])
            if a < b:
                g[a:b, jj[r]] = val[r]
                info[a:b, jj[r]] = ind_f[r]
        res = {f"sw_{level}": g}
        if return_info:
            res[f"sw_{level}__info"] = info
        return res

    # ---------- R1c2：E10–E14 ----------
    def survey(self):
        """E11：surv_inst_n = 一次调研（股票、调研日）的来访机构条数，落在调研日的下一个交易日再往后
        SURV_LAG 个交易日的行上（同一行多次相加）；其余 NaN。"""
        self._need("stk_surv", SURV_COLS)
        df = self._read("stk_surv", SURV_COLS, "surv_date>=? AND surv_date<=?",
                        (self.history_start, self.dates[-1]))
        eff = next_trade_idx(self.dates, df["surv_date"].astype(str).to_numpy(object)) + SURV_LAG
        return {"surv_inst_n": self._on_event_rows(df["j"].to_numpy(), eff, np.ones(len(df)))}

    def repurchase_events(self):
        """E12：回购预案公告（proc 含“预案”），同一股票同一天只算一次；planned_amt = amount（元），
        缺失时用 high_limit × vol（回购价上限 × 数量上限）。"""
        self._need("repurchase", REPURCHASE_COLS)
        df = self._read("repurchase", REPURCHASE_COLS, "ann_date>=? AND ann_date<=?",
                        (self.history_start, self.dates[-1]))
        df = df[df["proc"].astype(str).str.contains(REPURCHASE_PLAN, regex=False)].copy()
        df["ann"] = df["ann_date"].astype(str).str.strip()
        amt = _num(df["amount"])
        df["planned_amt"] = amt.where(amt > 0, _num(df["high_limit"]) * _num(df["vol"]))
        df = df.drop_duplicates(["j", "ann"], keep="first")
        df["eff"] = next_trade_idx(self.dates, df["ann"].to_numpy(object))
        return df.reset_index(drop=True)

    def repurchase(self):
        """E12：ev_repurchase_amt = 预案计划回购金额（元），落在公告日的下一个交易日的行上。"""
        ev = self.repurchase_events()
        return {"ev_repurchase_amt": self._on_event_rows(ev["j"].to_numpy(), ev["eff"].to_numpy(),
                                                         ev["planned_amt"].to_numpy(float))}

    def block_trade(self):
        """E13：折价 = 成交价 / 当天收盘价（daily.close，原价）− 1；折价 ≤ BLOCK_DEEP 的为深度折价。
        ev_block_deep_amt（元）、ev_block_deep_n（笔数）落在交易日的下一个交易日的行上；其余 NaN。"""
        self._need("block_trade", BLOCK_COLS)
        df = self._read("block_trade", BLOCK_COLS, "trade_date>=? AND trade_date<=?",
                        (self.dates[0], self.dates[-1]))
        close = self._daily_grids("daily", ("close",), {"SH": 0, "SZ": 0}, False)["close"]
        t = df["trade_date"].astype(str).map(self._di)
        df = df[t.notna()].assign(t=t[t.notna()].astype(int))
        px = close[df["t"].to_numpy(), df["j"].to_numpy()]
        with np.errstate(invalid="ignore", divide="ignore"):
            disc = _num(df["price"]).to_numpy(float) / px - 1
        deep = np.isfinite(disc) & (disc <= BLOCK_DEEP)
        d = df[deep]
        eff = d["t"].to_numpy() + BLOCK_LAG
        j = d["j"].to_numpy()
        return {"ev_block_deep_amt": self._on_event_rows(j, eff, _num(d["amount"]).to_numpy(float)),
                "ev_block_deep_n": self._on_event_rows(j, eff, np.ones(len(d)))}

    def cyq(self, *, return_info=False):
        """E14：cyq_perf 的筹码指标，滞后 1 个交易日（Tushare 盘后计算，次日才可得）。键名 cyq_<列>_lag。"""
        g = self._daily_grids("cyq_perf", CYQ_COLS, {"SH": CYQ_LAG, "SZ": CYQ_LAG}, return_info)
        return self._rename(g, {c: f"cyq_{c}_lag" for c in CYQ_COLS}, "cyq")

    # ---------- R1c：资金行为（E1–E3） ----------
    def daily_hl(self, *, return_info=False):
        """E1：raw_high / raw_low（未复权最高价、最低价，元）。close_t：trade_date = t 的 daily（与 limit_touch 同源）。"""
        g = self._daily_grids("daily", ("high", "low"), {"SH": 0, "SZ": 0}, return_info)
        out = {"raw_high": g["high"], "raw_low": g["low"]}
        if return_info:
            out["daily_hl__info"] = g["__info"]
        return out

    def daily_vol(self, *, return_info=False):
        """因子库（SO-20261012-02）：raw_vol = daily.vol（手，未复权）。close_t：trade_date = t 的 daily（与 daily_hl 同源）。
        设计期快照 v2（D1a v2）起才有这一列；缺列直接报错。"""
        self._need("daily", ("ts_code", "trade_date", "vol"))
        g = self._daily_grids("daily", ("vol",), {"SH": 0, "SZ": 0}, return_info)
        out = {"raw_vol": g["vol"]}
        if return_info:
            out["daily_vol__info"] = g["__info"]
        return out

    def pre_close(self, *, return_info=False):
        """R2（D-R2-5 裁定）：daily.pre_close，交易所给的除权后前收盘价（元）。第 t 行是 trade_date = t 的值。
        只在执行日（决策日的下一个交易日）开盘时和 raw_open 一起用（竞价跳过），与 limit_up_open 同属执行时点的
        信息，不是 t 日收盘的决策输入，不进 ALLOWED_INPUTS。缺列直接报错。"""
        self._need("daily", ("ts_code", "trade_date", "pre_close"))
        g = self._daily_grids("daily", ("pre_close",), {"SH": 0, "SZ": 0}, return_info)
        out = {"pre_close": g["pre_close"]}
        if return_info:
            out["pre_close__info"] = g["__info"]
        return out

    def holder_number(self, *, return_info=False):
        """E2：股东户数。holder_num_chg = 本期户数 / 上一期户数 − 1，上一期必须在本期公告时已公告
        （与 top10_ratio_chg 同一套 _change_vs_known_previous）；公告日的下一个交易日起可用，向后延续；
        同一报告期多次公告只用第一次；晚到的旧报告期不覆盖新报告期。"""
        self._need("stk_holdernumber", HOLDERNUM_COLS)
        df = self._read("stk_holdernumber", HOLDERNUM_COLS, "ann_date>=? AND ann_date<=?",
                        (self.history_start, self.dates[-1]))
        df["ann"] = df["ann_date"].astype(str).str.strip()
        df = self._drop_ann_before_period("stk_holdernumber", df)
        df["n"] = _num(df["holder_num"])
        df = df[np.isfinite(df["n"].to_numpy(float)) & (df["n"] > 0)]
        first = df.groupby(["j", "end_date"])["ann"].transform("min")
        df = df[df["ann"] == first].drop_duplicates(["j", "end_date"], keep="first")
        rep = df[["j", "end_date", "ann", "n"]].rename(columns={"n": "ratio"}).sort_values(["j", "end_date"])
        rep = rep.reset_index(drop=True)
        prev = rep["ratio"] - _change_vs_known_previous(rep)          # 已知的上一期户数
        rep["chg"] = rep["ratio"] / prev - 1
        rep["eff"] = next_trade_idx(self.dates, rep["ann"].to_numpy(object))
        rep["end_f"] = rep["end_date"].astype(float)
        rep = rep.sort_values(["j", "eff", "end_f"])
        rep = rep[rep["end_f"] >= rep.groupby("j")["end_f"].cummax()]
        g = self._events_to_grid(rep["j"].to_numpy(), rep["ann"].to_numpy(),
                                 {"holder_num_chg": rep["chg"], "__info": rep["ann"].astype(float)},
                                 order=rep["end_date"].astype(float))
        info = g.pop("__info")
        if return_info:
            g["holder_number__info"] = info
        return g

    def lhb(self):
        """E3：龙虎榜席位净买入（元），按 trade_date 的下一个交易日落在事件行上，不向后延续：
        - lhb_inst_net：营业部名称为“机构专用”的席位净买入之和；
        - lhb_hot_net：其他营业部（游资）净买入之和。
        同一席位因多个上榜理由重复列出时只算一次（按 交易日、股票、席位、买入额、卖出额 去重）。"""
        self._need("top_inst", TOP_INST_COLS)
        df = self._read("top_inst", TOP_INST_COLS, "trade_date>=? AND trade_date<=?",
                        (self.history_start, self.dates[-1]))
        df = df.drop_duplicates(["ts_code", "trade_date", "exalter", "buy", "sell"])
        net = _num(df["net_buy"]).fillna(_num(df["buy"]).fillna(0) - _num(df["sell"]).fillna(0))
        inst = df["exalter"].astype(str).str.strip() == INST_SEAT
        eff = next_trade_idx(self.dates, df["trade_date"].astype(str).to_numpy(object))
        j = df["j"].to_numpy()
        out = {}
        for key, m in (("lhb_inst_net", inst.to_numpy()), ("lhb_hot_net", ~inst.to_numpy())):
            out[key] = self._on_event_rows(j[m], eff[m], net.to_numpy(float)[m])
        return out

    # ---------- R1b：信息面事件（E6–E9） ----------
    def _ann_events(self, table, cols):
        """公告类事件表：窗口内（history_start..窗口末日）公告的行，加 ann、eff（公告日的下一个交易日）。"""
        self._need(table, cols)
        df = self._read(table, cols, "ann_date>=? AND ann_date<=?", (self.history_start, self.dates[-1]))
        df["ann"] = df["ann_date"].astype(str).str.strip()
        df["eff"] = next_trade_idx(self.dates, df["ann"].to_numpy(object))
        return df

    def forecast_events(self):
        """业绩预告（forecast）。每行一次预告：mid = 预告净利润同比变动幅度区间的中点（%，缺一端用另一端），
        upgrade = mid − 同一股票、同一报告期**更早公告**的上一次预告的 mid（没有更早的预告为 NaN；
        同一天多次预告按表内顺序取最后一条）。"""
        df = self._ann_events("forecast", FORECAST_COLS)
        lo, hi = _num(df["p_change_min"]), _num(df["p_change_max"])
        df["p_change_min"] = lo
        df["mid"] = np.where(lo.notna() & hi.notna(), (lo + hi) / 2, lo.fillna(hi))
        df = df.sort_values(["j", "end_date", "ann"], kind="stable")
        df = df.drop_duplicates(["j", "end_date", "ann"], keep="last")
        df["upgrade"] = df["mid"] - df.groupby(["j", "end_date"])["mid"].shift(1)
        return df.reset_index(drop=True)

    def express_events(self):
        """业绩快报（express）：yoy_net_profit = 归母净利润同比（%）。"""
        df = self._ann_events("express", EXPRESS_COLS)
        df = self._drop_ann_before_period("express", df)
        df["yoy_net_profit"] = _num(df["yoy_net_profit"])
        return df.reset_index(drop=True)

    def holdertrade_events(self):
        """股东增减持（stk_holdertrade）：signed_ratio = change_ratio（占流通股本 %）× (+1 增持 / −1 减持)；
        holder_type：G 高管、P 个人、C 公司（Tushare 口径）。"""
        df = self._ann_events("stk_holdertrade", HOLDERTRADE_COLS)
        sgn = df["in_de"].astype(str).str.upper().map({"IN": 1.0, "DE": -1.0})
        df["signed_ratio"] = _num(df["change_ratio"]) * sgn
        df["holder_type"] = df["holder_type"].astype(str).str.upper()
        return df[sgn.notna()].reset_index(drop=True)

    def float_events(self):
        """限售解禁（share_float）：解禁安排通常很早就公告（可以早于窗口，读的是安排、不是行情），
        所以按 float_date 选行：float_date 落在窗口前 UNLOCK_AFTER_DAYS 天到窗口后 UNLOCK_BEFORE_DAYS 天、
        且 ann_date 不晚于窗口末日。
        float_ratio（审查方裁定 D-R1b-3）= 解禁股数 float_share（股，× FLOAT_SHARE_TO_WAN 换算成万股）÷ **公告前一交易日**的
        daily_basic.float_share（流通股本，万股）× 100，即占流通盘的 %；前一交易日停牌时用此前最近一个有值的交易日。
        汇总前先去重：FLOAT_DEDUP_KEY 的 6 列完全相同的行只保留一条（补充二十一），去重前后的行数记在 unlock_stats。
        公告早于窗口时（用户裁定 D-R1b-8，与财报预热同一口径）：构造时给了 fin_history_start，就从窗口前
        [fin_start, 窗口第一天) 的 daily_basic 里**只读 ts_code、trade_date、float_share 三列**，取公告日之前最近
        的流通股本（base_src = "pre_window"），这次读取记在 pre_window_reads。公告日不晚于 fin_start
        （2017 年以前，或早于窗口前 3 年），或没给 fin_history_start、或预热段里没有值时，退回窗口第一天的
        流通股本（那天停牌则比例为 NaN），base_src = "window_first"、base_fallback = True；窗口第一天不晚于
        这条解禁可以被使用的任何决策日，没有未来信息。"""
        self._need("share_float", FLOAT_COLS)
        lo = (pd.Timestamp(self.dates[0]) - pd.Timedelta(days=UNLOCK_AFTER_DAYS)).strftime("%Y%m%d")
        hi = (pd.Timestamp(self.dates[-1]) + pd.Timedelta(days=UNLOCK_BEFORE_DAYS)).strftime("%Y%m%d")
        df = self._read("share_float", FLOAT_COLS, "float_date>=? AND float_date<=? AND ann_date<=?",
                        (lo, hi, self.dates[-1]))
        n_raw = int(len(df))
        df = df.drop_duplicates(list(FLOAT_DEDUP_KEY), keep="first").reset_index(drop=True)   # 补充二十一：汇总前去重
        self.unlock_stats.update({"rows_before_dedup": n_raw, "rows_after_dedup": int(len(df)),
                                  "dedup_dropped": n_raw - int(len(df)), "dedup_key": list(FLOAT_DEDUP_KEY)})
        df["ann"] = df["ann_date"].astype(str).str.strip()
        df["eff"] = next_trade_idx(self.dates, df["ann"].to_numpy(object))
        fs = self._daily_grids("daily_basic", ("float_share",), {"SH": 0, "SZ": 0}, False)["float_share"]
        fs_f = pd.DataFrame(fs).ffill().to_numpy()                 # 公告前一交易日停牌：用此前最近的值
        prev = np.searchsorted(np.asarray(self.dates), df["ann"].to_numpy(object), side="left") - 1
        j = df["j"].to_numpy(int)
        n = len(df)
        base = np.full(n, np.nan)
        src = np.full(n, "window", dtype=object)
        inw = prev >= 0
        base[inw] = fs_f[prev[inw], j[inw]]
        pre = ~inw
        if pre.any() and self.fin_start < self.dates[0]:
            pv = self._pre_window_float_share(df["ann"].to_numpy(object)[pre], j[pre])
            idx = np.flatnonzero(pre)
            got = np.isfinite(pv)
            base[idx[got]] = pv[got]
            src[idx[got]] = "pre_window"
        fb = pre & (src != "pre_window")
        base[fb] = fs[0, j[fb]]
        src[fb] = "window_first"
        df["base_src"] = src
        df["base_fallback"] = fb
        sh = _num(df["float_share"]).to_numpy(float) * FLOAT_SHARE_TO_WAN      # 股 → 万股（补充二十一）
        with np.errstate(invalid="ignore", divide="ignore"):
            df["float_ratio"] = np.where(base > 0, sh / base * 100, np.nan)
        r = df["float_ratio"].to_numpy(float)
        r = r[np.isfinite(r)]
        self.unlock_stats.update({
            "rows": int(len(df)), "rows_ratio": int(len(r)),
            "median": float(np.median(r)) if len(r) else np.nan,
            "p99": float(np.quantile(r, 0.99)) if len(r) else np.nan,
            "max": float(r.max()) if len(r) else np.nan,
            "rows_over_100": int((r > 100).sum()), "rows_over_cap": int((r > UNLOCK_RATIO_CAP).sum()),
            "fallback_rows": int(np.asarray(fb).sum())})
        return df.reset_index(drop=True)

    def _pre_window_float_share(self, anns, js):
        """D-R1b-8：窗口前公告的解禁，取公告日之前最近一个交易日的 daily_basic.float_share。
        只读 FLOAT_BASE_COLS 三列、trade_date 在 [fin_start, 窗口第一天) 之间（fin_start 已受
        FIN_HISTORY_FLOOR 与“窗口前 3 年”约束）；公告日不晚于 fin_start 的给 NaN（不往更早读）。"""
        self._need("daily_basic", FLOAT_BASE_COLS)
        db = self._read("daily_basic", FLOAT_BASE_COLS, "trade_date>=? AND trade_date<?",
                        (self.fin_start, self.dates[0]))
        self.pre_window_reads.append(("daily_basic.float_share", self.fin_start))
        out = np.full(len(anns), np.nan)
        db = db.assign(v=_num(db["float_share"]).to_numpy(float), d=db["trade_date"].astype(str).str.strip())
        db = db[np.isfinite(db["v"].to_numpy(float))]
        for j, g in db.groupby("j"):
            m = np.flatnonzero(js == j)
            if not len(m):
                continue
            g = g.sort_values("d")
            k = np.searchsorted(g["d"].to_numpy(object), np.asarray(anns, object)[m], side="left") - 1
            ok = k >= 0
            out[m[ok]] = g["v"].to_numpy(float)[k[ok]]
        return out

    def _on_event_rows(self, j, eff, val):
        """事件值落在生效行上（同一格多条相加）；其余 NaN。不向后延续。"""
        g = np.full((self.T, self.N), np.nan)
        ok = (eff < self.T) & np.isfinite(val)
        if ok.any():
            df = pd.DataFrame({"t": eff[ok], "j": j[ok], "v": val[ok]}).groupby(["t", "j"], as_index=False)["v"].sum()
            g[df["t"].to_numpy(), df["j"].to_numpy()] = df["v"].to_numpy()
        return g

    def info_event_grids(self):
        """E6、E7 的事件网格（只在事件生效行有值）：
        - ev_fcst_up：业绩预告相对同期上一次预告的上修幅度（mid 之差，百分点）；
        - ev_yoy_ann：当天公告的归母净利润同比（%）：快报 yoy_net_profit 优先，没有快报用预告下限 p_change_min；
        - ev_insider_net：当天公告的股东增减持合计（占流通股本 %，增持为正）。"""
        fc = self.forecast_events()
        ex = self.express_events()
        ht = self.holdertrade_events()
        out = {"ev_fcst_up": self._on_event_rows(fc["j"].to_numpy(), fc["eff"].to_numpy(),
                                                 fc["upgrade"].to_numpy(float))}
        yf = pd.DataFrame({"t": fc["eff"], "j": fc["j"], "v": fc["p_change_min"], "src": 0})
        ye = pd.DataFrame({"t": ex["eff"], "j": ex["j"], "v": ex["yoy_net_profit"], "src": 1})
        y = pd.concat([yf, ye], ignore_index=True)
        y = y[np.isfinite(y["v"].to_numpy(float)) & (y["t"] < self.T)]
        y = y.sort_values(["t", "j", "src"], kind="stable").drop_duplicates(["t", "j"], keep="last")
        g = np.full((self.T, self.N), np.nan)
        g[y["t"].to_numpy(int), y["j"].to_numpy(int)] = y["v"].to_numpy(float)
        out["ev_yoy_ann"] = g
        out["ev_insider_net"] = self._on_event_rows(ht["j"].to_numpy(), ht["eff"].to_numpy(),
                                                    ht["signed_ratio"].to_numpy(float))
        return out

    def unlock_ahead(self):
        """E8：unlock_ahead_ratio[t, j] = 已公告（ann_date < dates[t]）、且 float_date 落在
        [dates[t] − UNLOCK_AFTER_DAYS, dates[t] + UNLOCK_BEFORE_DAYS]（自然日）的解禁比例之和（占流通盘 %）；
        没有为 0；单格超过 UNLOCK_RATIO_CAP 的截到上限（个数记在 unlock_stats）。
        只用 dates[t] 本身定窗口，不用未来的交易日历（截断一致）。"""
        ev = self.float_events()
        g = np.zeros((self.T, self.N))
        d = np.asarray(self.dates)
        for j, eff, fd, r in zip(ev["j"], ev["eff"], ev["float_date"].astype(str), ev["float_ratio"]):
            if not np.isfinite(r):
                continue
            a = (pd.Timestamp(fd) - pd.Timedelta(days=UNLOCK_BEFORE_DAYS)).strftime("%Y%m%d")
            b = (pd.Timestamp(fd) + pd.Timedelta(days=UNLOCK_AFTER_DAYS)).strftime("%Y%m%d")
            t0 = max(int(np.searchsorted(d, a, side="left")), int(eff))
            t1 = int(np.searchsorted(d, b, side="right"))
            if t0 < t1:
                g[t0:t1, int(j)] += float(r)
        over = g > UNLOCK_RATIO_CAP                                     # 补充七第 3 条：上限，截断并计数
        self.unlock_stats["cells_capped"] = int(over.sum())
        self.unlock_stats["cap"] = UNLOCK_RATIO_CAP
        g[over] = UNLOCK_RATIO_CAP
        return {"unlock_ahead_ratio": g}

    def pledge(self):
        """E7 的风险过滤项：pledge_ratio_lag = 最新可用的质押比例（%）。pledge_stat 没有发布日期，
        截止日 end_date 的下一个交易日再往后 PLEDGE_LAG 个交易日起可用，向后延续到下一期替换。"""
        self._need("pledge_stat", PLEDGE_COLS)
        df = self._read("pledge_stat", PLEDGE_COLS, "end_date>=? AND end_date<=?",
                        (self.history_start, self.dates[-1]))
        end = df["end_date"].astype(str).str.strip()
        eff = next_trade_idx(self.dates, end.to_numpy(object)) + PLEDGE_LAG
        g = self._events_to_grid(df["j"].to_numpy(), np.asarray(
            [self.dates[min(e, self.T) - 1] if e > 0 else "0" for e in eff], dtype=object),
            {"pledge_ratio_lag": _num(df["pledge_ratio"])}, order=end.astype(float))
        return g

    @staticmethod
    def _rename(g, mapping, prefix):
        out = {mapping[k]: v for k, v in g.items() if k != "__info"}
        if "__info" in g:
            out[f"{prefix}__info"] = g["__info"]
        return out


def _change_vs_known_previous(rep):
    """每个报告期相对“上一期”的变化。上一期 = 本期公告时（ann ≤ 本期 ann）已公告、
    报告期早于本期的报告里报告期最晚的那个。不能简单按报告期排序取前一行：
    那样会用到“之后才公告的旧报告期”是否存在这一未来信息。"""
    out = np.full(len(rep), np.nan)
    pos = {i: k for k, i in enumerate(rep.index)}
    for _, g in rep.groupby("j"):
        end = g["end_date"].to_numpy(str)
        ann = g["ann"].to_numpy(str)
        ratio = g["ratio"].to_numpy(float)
        for a, i in enumerate(g.index):
            known = (end < end[a]) & (ann <= ann[a])
            if known.any():
                b = np.flatnonzero(known)[np.argmax(end[known])]
                out[pos[i]] = ratio[a] - ratio[b]
    return out


def _qidx(end_date):
    """报告期 YYYYMMDD（季末）→ 连续季度序号。"""
    s = str(end_date)
    return int(s[:4]) * 4 + int(s[4:6]) // 3 - 1


def _final_state(g, fields):
    """窗口内全部公告处理完以后的状态（含之后才公告的数值）。正常计算不用它。"""
    st = {}
    for _, r in g.sort_values("ann", kind="stable").iterrows():
        st[_qidx(r["end_date"])] = {f: r[f] for f in fields}
    return st


def _state_for_metrics(state, final):
    """计算指标时用哪份状态：截至公告日已知的 state（正确做法）。
    测试会把它换成 final（用到之后才公告的数值）来证明这种泄漏会被抓到。"""
    return state


def _ytd(st, q, f):
    v = st.get(q, {}).get(f, np.nan)
    return float(v) if v is not None and np.isfinite(v) else np.nan


def _sq(st, q, f):
    """单季值：一季度 = YTD；其余 = YTD − 上一季 YTD。"""
    if q % 4 == 0:
        return _ytd(st, q, f)
    return _ytd(st, q, f) - _ytd(st, q - 1, f)


def _yoy(st, L, f):
    cur, prev = _ytd(st, L, f), _ytd(st, L - 4, f)
    if not (np.isfinite(cur) and np.isfinite(prev)) or prev == 0:
        return np.nan
    return (cur - prev) / abs(prev)


def _sue(st, L, f):
    d = lambda q: _sq(st, q, f) - _sq(st, q - 4, f)      # noqa: E731
    cur = d(L)
    hist = np.array([d(L - k) for k in range(1, SUE_LOOKBACK + 1)], float)
    hist = hist[np.isfinite(hist)]
    if not np.isfinite(cur) or len(hist) < SUE_MIN_QUARTERS:
        return np.nan
    sd = hist.std(ddof=1)
    return cur / sd if sd > 0 else np.nan


def _ann_sql(has_f_ann, alias=""):
    """实际公告日的 SQL 表达式（f_ann_date 优先，空则 ann_date）。"""
    p = f"{alias}." if alias else ""
    return f"COALESCE(NULLIF({p}f_ann_date,''), {p}ann_date)" if has_f_ann else f"{p}ann_date"


def _prior_keys_sql(has_f_ann, keys):
    """裁定 3 的窗口前查询：返回 (SELECT 的列, WHERE 片段)。只选 ts_code 和报告期等键列，
    只按日期列过滤；占位符依次为下界、history_start（外加 _read 的 ts_code 批次）。"""
    ann = _ann_sql(has_f_ann)
    return ("ts_code", *keys), f"{ann} >= ? AND {ann} < ?"


def first_announcements(df):
    """同一 (股票 j, 报告期 end_date) 的多条记录里取实际公告日最早的一条（第一次公告）；
    同一天多条时取原表顺序第一条。df 需含 j、end_date、ann 列。"""
    df = df.reset_index(drop=True).assign(_row=lambda x: np.arange(len(x)))
    df = df.sort_values(["j", "end_date", "ann", "_row"])
    return df.drop_duplicates(["j", "end_date"], keep="first").drop(columns="_row")
