# -*- coding: utf-8 -*-
"""Regime ② 五标签（权威：D:\\stockdb\\gpt354\\gpt359_daily.py L13-41，用户 2026-10-05 07:40 裁定）。

原件算法（L22-34）：
    ma20 = mean(cl[-20:]); ma20_5ago = mean(cl[-25:-5])
    rets = 最近 20 个日收益率（按时间正序）
    vol20 = pstdev(rets)          # 总体标准差 ddof=0，需 21 个收盘价
    c>ma20 且 ma20>ma20_5ago → 上行；c<ma20 且 ma20<ma20_5ago → 下行；否则 震荡
    hv = 1 if vol20 >= 0.0185 else 0
    上行&低波=Strong  上行&高波=Recovery  震荡&低波=Range
    震荡&高波=Weak   下行&低波=Weak      下行&高波=Panic

注意 vol20 是**收益率的**波动率（不是成交量均值——REVIEW_030 指出的旧版错误）。
数据只用 relay index_daily 的 399001.SZ 收盘价（原件用腾讯 qfq 日线，指数无复权差异，
个别日尾数可能有差；黄金测试 logs/22_regime5_golden_*.log 有逐日比对记录）。
"""
import statistics

import numpy as np
import pandas as pd

VOL_TH = 0.0185
VALID_FROM_MIN_ROWS = 25          # ma20_5ago=mean(cl[-25:-5]) 需要 25 根


def ref_label(cl):
    """L22-34 逐字照搬（仅把"腾讯取数"换成传入收盘价序列 cl，按时间正序）。
    返回 (label, env, hv, detail dict)；数据不足返回 None。"""
    if len(cl) < 25:
        return None
    ma20 = statistics.mean(cl[-20:])
    ma20_5ago = statistics.mean(cl[-25:-5])
    rets = [cl[-kk] / cl[-kk - 1] - 1 for kk in range(20, 0, -1)]
    vol20 = statistics.pstdev(rets)
    c = cl[-1]
    if c > ma20 and ma20 > ma20_5ago:
        env = "上行"
    elif c < ma20 and ma20 < ma20_5ago:
        env = "下行"
    else:
        env = "震荡"
    hv = 1 if vol20 >= VOL_TH else 0
    if env == "上行" and hv == 0:
        lab = "Strong"
    elif env == "上行" and hv == 1:
        lab = "Recovery"
    elif env == "震荡" and hv == 0:
        lab = "Range"
    elif (env == "震荡" and hv == 1) or (env == "下行" and hv == 0):
        lab = "Weak"
    else:
        lab = "Panic"
    return lab, env, hv, {"close": c, "ma20": ma20, "ma20_5ago": ma20_5ago, "vol20": vol20}


def labels(close: pd.Series) -> pd.Series:
    """向量化实现：输入按时间正序的 399001 收盘价 Series（index=trade_date str），
    返回逐日标签 Series（前 24 日为 NaN）。"""
    c = pd.Series(close, dtype=float).reset_index(drop=True)
    ret = c / c.shift(1) - 1
    ma20 = c.rolling(20).mean()
    vol20 = ret.rolling(20).std(ddof=0)          # pstdev: ddof=0
    ma20_5ago = ma20.shift(5)                    # = mean(cl[t-24..t-5]) = mean(cl[-25:-5])
    hv = (vol20 >= VOL_TH).astype(int)
    up = (c > ma20) & (ma20 > ma20_5ago)
    dn = (c < ma20) & (ma20 < ma20_5ago)
    env = np.where(up, "上行", np.where(dn, "下行", "震荡"))
    ok = ma20_5ago.notna() & vol20.notna()
    lab = np.where(env == "上行", np.where(hv == 1, "Recovery", "Strong"),
          np.where(env == "下行", np.where(hv == 1, "Panic", "Weak"),
          np.where(hv == 1, "Weak", "Range")))
    out = pd.Series(np.where(ok, lab, None), index=pd.Series(close).index, dtype=object)
    return out


def from_conn(conn, ts_code="399001.SZ"):
    """从 relay 只读连接取指数日线，返回 (date, label, detail) 或 None。"""
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM index_daily WHERE ts_code=? ORDER BY trade_date",
        conn, params=[ts_code])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    if len(df) < VALID_FROM_MIN_ROWS:
        return None
    d = str(df.iloc[-1]["trade_date"])
    lab, env, hv, detail = ref_label(df["close"].tolist())
    return d, lab, {"env": env, "hv": int(hv), **{k: round(float(v), 5) if k != "close" else float(v)
                                                   for k, v in detail.items()}}
