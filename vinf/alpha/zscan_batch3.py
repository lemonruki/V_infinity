# -*- coding: utf-8 -*-
r"""zscan_batch3.py — 批次3因子族(资金流/两融/龙虎榜, ZSCAN_BATCH3_DATAPREREG 2026-10-15 v2)。

v2 关键修正(PDR mini-base 抓到重复造轮子): 资金流与两融**复用既有PIT网格**
(白名单已有 mf_buy/sell_{sm,lg,elg}_amount@close_t 与 margin_rzye_lag/
margin_rzmre_lag@沪滞后1深滞后2) —— 原始表直读会丢披露滞后修正, 弃用。
仅龙虎榜事件旗标为净新增: attach_grids(base) 从 top_list 挂 3 个网格
(bb_flag/bb_net/bb_sell_dom, 20:00/22:00盘后更新→归t收盘, PIT安全)。

REVIEW_126 红线9修复: attach_grids 改为只通过 vinf.data.core.connect_ro
守卫接口读取, 不再直接 sqlite3.connect。调用方必须显式传 family。

因子 19 条: mf_*10 + mt_*5 + bb_*3(与s3的lhb净额类语义去重)。
符号先验烤进 compute 输出。
"""
import logging

import numpy as np
import pandas as pd

from .registry import Feature

BATCH3_REGISTRY = {}


def _feat(name, rationale, sources, lookback, fn, sign_prior):
    BATCH3_REGISTRY[name] = Feature(name=name, category="zscan_strata",
                                    rationale=rationale, sources=tuple(sources),
                                    lookback=lookback, fn=fn,
                                    sign_prior=sign_prior)
    return fn


# ---------- 龙虎榜网格挂载(唯一新增数据路径) ----------

def _pivot(df, base, col):
    codes = [str(c) for c in base["codes"]]
    dates = [str(d) for d in base["dates"]]
    ci = {c: j for j, c in enumerate(codes)}
    di = {d: i for i, d in enumerate(dates)}
    out = np.full((base["T"], base["N"]), np.nan)
    tc = df["ts_code"].str.split(".").str[0]
    rr = df["trade_date"].astype(str)
    m = tc.notna() & rr.isin(di) & tc.isin(ci)
    ii = rr[m].map(di).to_numpy()
    jj = tc[m].map(ci).to_numpy()
    out[ii, jj] = df.loc[m, col].astype(float).to_numpy()
    return out


# 多日累计类上榜原因：reason 含这个子串的行不用（审查方裁定 (a)，2026-10-20）。
# 依据：D:\stockdb\gpt405\bb_toplist_dups_20261020_0001\toplist_amount_mismatch_20200102_20200106.csv
# （sha256 f7e6723c613d0f7995caea11c590eb9710392b5e7386b9cd2c08786bf1f615e6）里 amount 不一致的 13 组，
# 每组较大的那条都是累计类原因，写法有两种：“连续三个交易日内，涨/跌幅偏离值累计达到20%的证券”
# 和“非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计达到20%的证券”。
MULTI_DAY_REASON_MARK = "连续三个交易日"

_log = logging.getLogger(__name__)


def merge_same_day(tl):
    """同一股票同一天多条上榜记录的合并（审查方裁定 (a)，取代 10-19 的“净买入额求和”）：
    1. 只用单日原因的行，reason 含 MULTI_DAY_REASON_MARK 的行排除；
    2. 同一（股票，日期）amount 与 net_amount 完全相同的单日行去重为一条；
    3. 去重后仍有多条且数值不同的，取 amount 最大的一条（amount 相同时取 net_amount 大的，只为结果确定），条数记进 stats；
    4. 只有累计类行的（股票，日期）不出现在结果里，挂网格后 bb_* 全部为缺失。
    返回 (合并后的 DataFrame, stats)。"""
    multi = tl["reason"].astype(str).str.contains(MULTI_DAY_REASON_MARK, regex=False, na=False)
    one = tl[~multi]
    dedup = one.drop_duplicates(["ts_code", "trade_date", "amount", "net_amount"])
    n = dedup.groupby(["ts_code", "trade_date"]).size()
    picked = (dedup.sort_values(["amount", "net_amount"], ascending=False, na_position="last", kind="stable")
              .drop_duplicates(["ts_code", "trade_date"], keep="first")
              .sort_values(["ts_code", "trade_date"], kind="stable"))
    only_multi = (tl[multi].set_index(["ts_code", "trade_date"]).index.unique()
                  .difference(one.set_index(["ts_code", "trade_date"]).index.unique()))
    stats = {"rows_in": int(len(tl)), "multi_day_rows_dropped": int(multi.sum()),
             "identical_single_day_rows_dropped": int(len(one) - len(dedup)),
             "groups_out": int(len(picked)), "only_multi_day_groups": int(len(only_multi)),
             "multi_distinct_groups": {f"{c}|{d}": int(k) for (c, d), k in n[n > 1].items()}}
    return picked[["ts_code", "trade_date", "net_amount", "amount"]].reset_index(drop=True), stats


def attach_grids(base, family):
    """top_list → bb_flag/bb_net/bb_sell_dom。幂等。
    REVIEW_128 最终修复:
    - family 为必填参数(无默认值)
    - 查询前:
      1) _s10_family_check(hi, family) — family 检查 + 2024+ 时 check_holdout_access
      2) guard_range(lo, hi, study=family) — 封存段日期守卫
    - connect_ro 使用 vinf.data.core 的只读连接(RELAY常量已含 mode=ro)
    日期取 min/max 自防乱序(PDR实测: trade_cal 无 ORDER BY 可能倒序,
    倒序下 lo>hi → SQL空集。生产 base 为正序, 此处双保险)。
    同一股票同一天多条记录按 merge_same_day 合并（裁定 (a)），合并统计写日志并作为返回值；已挂过返回 None。"""
    if "bb_flag" in base:
        return None
    from ..data.core import connect_ro as _connect_ro
    from ..research.protocol import guard_range as _guard_range
    ds = sorted(str(d) for d in base["dates"])
    lo, hi = ds[0], ds[-1]
    # S10 family检查: family=None报错; 非A1016读2024+须check_holdout_access
    from ..factors.store import _s10_family_check
    hi = _s10_family_check(hi, family)
    # 封存守卫: 日期范围与封存段相交时须study注册
    _guard_range(lo, hi, study=family)
    con = _connect_ro()  # 只读连接(RELAY=file:...?mode=ro)
    try:
        tl = pd.read_sql(
            "SELECT ts_code, trade_date, net_amount, amount, reason FROM top_list "
            "WHERE trade_date>=? AND trade_date<=?", con, params=(lo, hi))
    finally:
        con.close()
    # relay列可能以TEXT dtype返回(PDR实测 net_amount/amount 均str) → 强转数值
    tl["net_amount"] = pd.to_numeric(tl["net_amount"], errors="coerce")
    tl["amount"] = pd.to_numeric(tl["amount"], errors="coerce")
    tl, stats = merge_same_day(tl)        # 在往后移一个交易日之前合并
    _log.info("top_list 合并 %s..%s：%s", lo, hi, stats)
    tl["nb"] = tl.net_amount / tl.amount.replace(0, np.nan)
    tl["f"] = 1.0
    tl["sd"] = (tl.net_amount < 0).astype(float)
    # PIT: 龙虎榜 20:00/22:00 盘后公告, t 收盘(15:00)不可知 → 值前移到
    # 下一交易日行(与既有 lhb_inst_net 网格约定一致, registry.py R1c 注释)
    for key, col in (("bb_flag", "f"), ("bb_net", "nb"), ("bb_sell_dom", "sd")):
        g = _pivot(tl, base, col)
        g[1:] = g[:-1]
        g[0] = np.nan
        base[key] = g
    return stats


# ---------- 工具 ----------

def _rs(x, n, minp=None):
    return pd.DataFrame(x).rolling(n, min_periods=minp or n).sum().to_numpy()


def _r(x, n, minp=None):
    return pd.DataFrame(x).rolling(n, min_periods=minp or n).mean().to_numpy()


def _chg(x, n):
    return x / pd.DataFrame(x).shift(n).to_numpy() - 1.0


# ---------- mf_* 资金流 10 条(全部基于既有PIT网格) ----------

_MF = ("mf_buy_sm_amount", "mf_sell_sm_amount", "mf_buy_lg_amount",
       "mf_sell_lg_amount", "mf_buy_elg_amount", "mf_sell_elg_amount",
       "amount")


def _main_net(v):
    return (v["mf_buy_lg_amount"] + v["mf_buy_elg_amount"]
            - v["mf_sell_lg_amount"] - v["mf_sell_elg_amount"])


def _retail_net(v):
    return v["mf_buy_sm_amount"] - v["mf_sell_sm_amount"]


def _f(name, rat, src, lb, sign):
    return lambda fn: _feat(name, rat, src, lb, fn, sign) or fn


@_f("mf_main_ratio", "主力净流入占比(大+特大)", _MF, 1, +1)
def _(v):
    return _main_net(v) / v["amount"]


@_f("mf_jumbo_ratio", "特大单净占比(最锐主力)", _MF, 1, +1)
def _(v):
    return (v["mf_buy_elg_amount"] - v["mf_sell_elg_amount"]) / v["amount"]


@_f("mf_retail_ratio", "散户净流入反向", _MF, 1, -1)
def _(v):
    return -_retail_net(v) / v["amount"]


@_f("mf_persist5", "主力5日持续流入", _MF, 5, +1)
def _(v):
    return _rs(_main_net(v) / v["amount"], 5, 3)


@_f("mf_persist20", "主力20日持续流入", _MF, 20, +1)
def _(v):
    return _rs(_main_net(v) / v["amount"], 20, 12)


@_f("mf_diverge", "5日价升主力流出背离", ("chfq",) + _MF, 5, -1)
def _(v):
    ret5 = v["chfq"] / pd.DataFrame(v["chfq"]).shift(5).to_numpy() - 1.0
    return -np.sign(ret5) * (_main_net(v) / v["amount"])


@_f("mf_inout", "主力净额/主力总换手", _MF, 1, +1)
def _(v):
    churn = (np.abs(v["mf_buy_lg_amount"]) + np.abs(v["mf_sell_lg_amount"])
             + np.abs(v["mf_buy_elg_amount"]) + np.abs(v["mf_sell_elg_amount"]))
    return _main_net(v) / (churn + 1e-12)


@_f("mf_churn_lv", "主力活跃度20日水平", _MF, 20, 0)
def _(v):
    churn = (v["mf_buy_lg_amount"] + v["mf_sell_lg_amount"]
             + v["mf_buy_elg_amount"] + v["mf_sell_elg_amount"])
    return _r(churn / v["amount"], 20, 12)


@_f("mf_squeeze", "散户拥挤5日抬升反转预警", _MF, 5, -1)
def _(v):
    r = _retail_net(v) / (v["amount"] + 1e-12)
    return -(r - pd.DataFrame(r).shift(5).to_numpy())


@_f("mf_gap_fill", "隔夜缺口方向×主力回补", ("chfq",) + _MF, 1, +1)
def _(v):
    gap = v["chfq"] / pd.DataFrame(v["chfq"]).shift(1).to_numpy() - 1.0
    return -np.sign(gap) * (_main_net(v) / v["amount"])


# ---------- mt_* 两融 5 条(基于PIT滞后网格) ----------

_MT = ("margin_rzye_lag", "margin_rzmre_lag", "amount", "chfq")


@_f("mt_fin_chg5", "融资余额5日变化(杠杆情绪)", _MT, 5, 0)
def _(v):
    return _chg(v["margin_rzye_lag"], 5)


@_f("mt_fin_chg20", "融资余额20日变化(持续加杠杆)", _MT, 20, +1)
def _(v):
    return _chg(v["margin_rzye_lag"], 20)


@_f("mt_buy_ratio", "融资买入额占比", _MT, 1, 0)
def _(v):
    return v["margin_rzmre_lag"] / v["amount"]


@_f("mt_fin_liq", "融资余额/流动性(杠杆拥挤)", _MT, 20, -1)
def _(v):
    return -(v["margin_rzye_lag"] / _rs(v["amount"], 20, 12))


@_f("mt_diverge", "融资升价跌背离(多头陷阱)", _MT, 10, -1)
def _(v):
    ret10 = v["chfq"] / pd.DataFrame(v["chfq"]).shift(10).to_numpy() - 1.0
    return -np.sign(_chg(v["margin_rzye_lag"], 10)) * np.sign(ret10)


# ---------- bb_* 龙虎榜 3 条(事件旗标, 新增网格) ----------

_BB = ("bb_flag", "bb_net", "bb_sell_dom")


@_f("bb_freq20", "20日上榜次数(妖股化)", _BB, 20, -1)
def _(v):
    return -_rs(np.nan_to_num(v["bb_flag"], nan=0.0), 20, 10)


@_f("bb_sell_dom", "20日卖方主导上榜占比", _BB, 20, -1)
def _(v):
    return -_rs(np.nan_to_num(v["bb_sell_dom"], nan=0.0), 20, 10)


@_f("bb_cool5", "近5日上榜净买热度(冷却反转)", _BB, 5, -1)
def _(v):
    return -_rs(np.nan_to_num(v["bb_net"], nan=0.0), 5, 3)
