# -*- coding: utf-8 -*-
"""L5 内置信号：A1016 composite、E0058+W3、R3、Regime 五标签。"""
import numpy as np
import pandas as pd
from .registry import register, SignalContext, SignalResult
from .a1016_port import scores_from_grid, FACTORS7
from .regime5 import from_conn, ref_label
from .e0058_pool import scan_code, r3_fwd_candidates


@register("A1016", direction=1)
def a1016_signal(ctx: SignalContext, *, _min: int = 300) -> SignalResult:
    """composite = Σ rank 项 / 7（runner gpt286b_runner_p1.py L204-226 逐词语义）：
    a101_6 正向 + ret63/turn5/vol20/amount20/rsi14/ret21 反向；每因子在自身非空子集上
    独立排名（非空<_min 跳过该因子，缺项记 0，分母恒 7）；截面剔北交所后 ≥_min 且
    a101_6 非空 ≥_min 才有信号；a101_6 为空的股票也会得分。
    因子网格由 L2 legacy22 提供，行序须与 SQL 读序一致（同值并列按行序）。"""
    fg = ctx.factor_grid
    if fg is None or fg.empty:
        return SignalResult(candidates=pd.Series(dtype=float))
    try:
        score = scores_from_grid(fg, _min=_min)
    except KeyError as e:
        return SignalResult(candidates=pd.Series(dtype=float),
                            metadata={"error": str(e)})
    if score is None:
        return SignalResult(candidates=pd.Series(dtype=float),
                            metadata={"gate": "fail"})
    return SignalResult(candidates=score,
                        metadata={"n": int(len(score)), "gate": "pass"})


@register("E0058", direction=1)
def e0058_signal(ctx: SignalContext) -> SignalResult:
    """E0058 结构发现（权威 gpt247b_pool_daily.py L144-203，逐词端口 e0058_pool.scan_code）：
    近 5 日内存在结构日：close/20日high−1 < −0.12 且 vr=近5日均量/再前5日均量 < 0.7；
    生命周期（回踩信号日收盘价×0.98 后收回）由扫描给出。
    注意（R030-4 结论）：vr 依赖量的绝对口径，平台 FM bars（已归一为股）与旧 stockdb 日k
    的 vr 不可比——观察池日报的 vr/pool_b 无法从平台数据复现；pool_a 7/8 日可复现。
    输入 ctx.prices 需含 close/high/vol 网格（停牌日 NaN，每股自身序列语义）。"""
    g = ctx.prices
    if g is None or "close" not in g or "high" not in g or "vol" not in g:
        return SignalResult(candidates=pd.Series(dtype=float))
    close, high, vol = np.asarray(g["close"], float), np.asarray(g["high"], float), np.asarray(g["vol"], float)
    T, N = close.shape
    if ctx.codes is None or len(ctx.codes) != N:
        return SignalResult(candidates=pd.Series(dtype=float))
    dates_axis = [int(d) for d in g["dates"]] if g.get("dates") else list(range(T))
    try:
        D0 = int(ctx.date)
    except (TypeError, ValueError):
        return SignalResult(candidates=pd.Series(dtype=float))
    out = {}
    meta = []
    for j, code in enumerate(ctx.codes):
        m = np.isfinite(close[:, j]) & np.isfinite(high[:, j]) & np.isfinite(vol[:, j]) & (vol[:, j] > 0)
        if m.sum() < 70:
            continue
        dd = {"code": str(code), "dates": [dates_axis[i] for i in np.flatnonzero(m)],
              "closes": close[m, j].tolist(), "highs": high[m, j].tolist(), "vols": vol[m, j].tolist()}
        r = scan_code(dd, D0)
        if r is not None:
            out[str(code)] = -float(r["dd_pct"])          # 越深越好（E 槽按 dd_pct 升序=深优先）
            meta.append(r)
    if not out:
        return SignalResult(candidates=pd.Series(dtype=float))
    return SignalResult(candidates=pd.Series(out),
                        metadata={"n": len(out), "structures": meta})


@register("R3", direction=1)
def r3_signal(ctx: SignalContext) -> SignalResult:
    """**R3（② 门控，2026-10-05 重定义，REVIEW_032 裁定）**——不得称为原策略复现：
    选股算法照搬 gpt262_forward_daily.py L81-84（当日截面成交量后 1/3 × 输入序前 5），
    但门控原为 ③ 中文五态"修复"(999002，随用户 07:40 裁定归档)，现按 REVIEW_032 改用
    ② 五标签 Recovery。R3 无历史触发（协议自记零样本），无黄金基准。"""
    if ctx.conn is None:
        return SignalResult(candidates=pd.Series(dtype=float),
                            metadata={"gate": "unknown"})   # 无连接无法判定 Recovery，不产生信号
    g = ctx.prices
    if g is None or "vol" not in g or ctx.codes is None:
        return SignalResult(candidates=pd.Series(dtype=float))
    idx = pd.read_sql_query(
        "SELECT trade_date, close FROM index_daily WHERE ts_code='399001.SZ' "
        "AND trade_date<=? ORDER BY trade_date", ctx.conn, params=[str(ctx.date)])
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    cl = idx.dropna(subset=["close"])["close"].tolist()
    if len(cl) < 25 or ref_label(cl)[0] != "Recovery":
        return SignalResult(candidates=pd.Series(dtype=float),
                            metadata={"gate": "not_recovery"})
    vol = np.asarray(g["vol"], float)
    T = vol.shape[0]
    today = vol[T - 1] if T else np.array([])
    pairs = [(str(c), float(today[j])) for j, c in enumerate(ctx.codes)
             if j < len(today) and np.isfinite(today[j]) and today[j] > 0]
    picks = r3_fwd_candidates(pairs)
    if not picks:
        return SignalResult(candidates=pd.Series(dtype=float), metadata={"gate": "pass"})
    picked = dict(picks)
    return SignalResult(candidates=pd.Series({c: picked[c] for c in picks}),
                        metadata={"gate": "pass", "n": len(picks)})


@register("Regime5", direction=1)
def regime5_signal(ctx: SignalContext) -> SignalResult:
    """Regime ② 五标签（权威 gpt359_daily.py L13-41，用户 07:40 裁定）。
    vol20=最近 20 个日收益率的 pstdev(ddof=0)；上行&低波=Strong、上行&高波=Recovery、
    震荡&低波=Range、震荡&高波=Weak、下行&低波=Weak、下行&高波=Panic。
    实现在 strategies/regime5.py（含逐字参考函数 ref_label），数据只用 relay
    index_daily 的 399001.SZ。"""
    if ctx.conn is None:
        return SignalResult(candidates=pd.Series(dtype=float))
    got = from_conn(ctx.conn)
    if got is None:
        return SignalResult(candidates=pd.Series(dtype=float))
    d, lab, detail = got
    return SignalResult(
        candidates=pd.Series({lab: 1.0}),
        metadata={"date": d, "label": lab, **detail})
