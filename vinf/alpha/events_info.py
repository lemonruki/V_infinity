# -*- coding: utf-8 -*-
"""R1b：信息面候选卡 E6–E8 的事件定义，输出给 C4 事件研究（vinf/alpha/event_study.py）。

每个函数只接收 PITGrids（带 S10 守卫）读出的事件表，返回 DataFrame[code, ann_date, …属性]。
event_study 按“ann_date 的下一个交易日”定决策日 td，所以这里的 ann_date 必须是**信息可知的日期**：
- E6、E7：就是公告日（盘后公告当天用不上，与 C3a、D-C4-1 一致）；
- E8：取 max(解禁安排的公告日, 解禁日 − 31 天)，决策日落在解禁前约 20 个交易日（窗口起点），
  并且一定晚于公告日。
参数网格事先写定（vinf/alpha/cards.py），网格大小计入试验次数。
"""
import numpy as np
import pandas as pd

from vinf.data.pit_grids import UNLOCK_BEFORE_DAYS

E6_KINDS = ("fcst_upgrade", "yoy_beat_50", "yoy_beat_100")
E7_KINDS = ("increase_any", "increase_exec", "decrease_any")
E8_MIN_RATIO = 5.0


def _codes(g, j):
    return np.asarray(g.codes, dtype=object)[np.asarray(j, int)]


def e6_events(g, kind):
    """E6 业绩超预期：
    - fcst_upgrade：业绩预告比同一报告期更早的上一次预告上修（mid 之差 > 0）；
    - yoy_beat_50 / yoy_beat_100：预告下限或快报的归母净利润同比 ≥ 50% / 100%；
      同一股票、同一报告期只取第一次达到门槛的公告（之后的重复公告不再算新事件）。"""
    if kind not in E6_KINDS:
        raise ValueError(f"E6 只有 {E6_KINDS}")
    fc = g.forecast_events()
    if kind == "fcst_upgrade":
        ev = fc[fc["upgrade"] > 0]
        return pd.DataFrame({"code": _codes(g, ev["j"]), "ann_date": ev["ann"].to_numpy(),
                             "end_date": ev["end_date"].astype(str).to_numpy(),
                             "magnitude": ev["upgrade"].to_numpy(float)})
    thr = 50.0 if kind == "yoy_beat_50" else 100.0
    ex = g.express_events()
    a = pd.DataFrame({"j": fc["j"], "ann": fc["ann"], "end_date": fc["end_date"].astype(str),
                      "v": fc["p_change_min"]})
    b = pd.DataFrame({"j": ex["j"], "ann": ex["ann"], "end_date": ex["end_date"].astype(str),
                      "v": ex["yoy_net_profit"]})
    x = pd.concat([a, b], ignore_index=True)
    x = x[x["v"] >= thr].sort_values(["j", "end_date", "ann"], kind="stable")
    x = x.drop_duplicates(["j", "end_date"], keep="first")
    return pd.DataFrame({"code": _codes(g, x["j"]), "ann_date": x["ann"].to_numpy(),
                         "end_date": x["end_date"].to_numpy(), "magnitude": x["v"].to_numpy(float)})


def e7_events(g, kind, pledge=None):
    """E7 重要股东增减持：同一股票同一公告日的多条合并为一个事件（比例相加）。
    - increase_any：合计为增持；increase_exec：董监高（holder_type=G）的增持；decrease_any：合计为减持。
    pledge：可选的 pledge_ratio_lag 网格（PITGrids.pledge），按决策日附在事件上作为风险过滤属性。"""
    if kind not in E7_KINDS:
        raise ValueError(f"E7 只有 {E7_KINDS}")
    ht = g.holdertrade_events()
    if kind == "increase_exec":
        ht = ht[(ht["holder_type"] == "G") & (ht["signed_ratio"] > 0)]
    agg = ht.groupby(["j", "ann", "eff"], as_index=False)["signed_ratio"].sum()
    if kind == "increase_any":
        agg = agg[agg["signed_ratio"] > 0]
    elif kind == "decrease_any":
        agg = agg[agg["signed_ratio"] < 0]
    out = pd.DataFrame({"code": _codes(g, agg["j"]), "ann_date": agg["ann"].to_numpy(),
                        "magnitude": agg["signed_ratio"].to_numpy(float)})
    if pledge is not None:
        eff, j = agg["eff"].to_numpy(int), agg["j"].to_numpy(int)
        ok = eff < g.T
        pr = np.full(len(agg), np.nan)
        pr[ok] = np.asarray(pledge, float)[eff[ok], j[ok]]
        out["pledge_ratio"] = pr
    return out


def e8_events(g, min_ratio=E8_MIN_RATIO):
    """E8 限售股解禁：同一股票同一解禁日的多条安排按公告先后累加（占流通盘 %），
    累计比例第一次达到 min_ratio 时算一个事件（只用当时已公告的安排，后来补公告的不回头改写）。
    ann_date = max(达到门槛的那次公告日, 解禁日 − (UNLOCK_BEFORE_DAYS + 1) 天)：
    决策日是解禁前约 20 个交易日的窗口起点，而且达到门槛的安排在那之前已经公告。"""
    ev = g.float_events()
    ev = ev[np.isfinite(ev["float_ratio"].to_numpy(float))]
    ev = ev.sort_values(["j", "float_date", "ann"], kind="stable")
    ev = ev.assign(cum=ev.groupby(["j", "float_date"])["float_ratio"].cumsum())
    hit = ev[ev["cum"] >= min_ratio].drop_duplicates(["j", "float_date"], keep="first")
    start = [(pd.Timestamp(str(fd)) - pd.Timedelta(days=UNLOCK_BEFORE_DAYS + 1)).strftime("%Y%m%d")
             for fd in hit["float_date"]]
    ann_eff = np.array([max(a, b) for a, b in zip(hit["ann"].astype(str), start)], dtype=object)
    return pd.DataFrame({"code": _codes(g, hit["j"]), "ann_date": ann_eff,
                         "float_date": hit["float_date"].astype(str).to_numpy(),
                         "magnitude": hit["cum"].to_numpy(float)})
