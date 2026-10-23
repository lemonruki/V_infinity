# -*- coding: utf-8 -*-
"""L2：从 relay daily/daily_basic 重建 A1016 的 7 个输入因子（REVIEW_032 下一阶段第 1 步）。

权威公式：D:\\stockdb\\ops\\gpt286b_runner_p1.py L96-166（逐字，注行号）。数据源按
REVIEW_023 裁定换为 relay（FM vol 单位污染不再进入）：

| 因子 | 公式（runner 行号） | 数据 |
|---|---|---|
| ret63 | cl/cs[-64]−1（L117）——**未复权** close，指数日历槽位 | relay daily.close |
| ret21 | cl/cs[-22]−1（L117） | 同上 |
| rsi14 | 近 14 个差值的上行和/下行和（L136-141，简单 RSI 非 Wilder） | 同上 |
| vol20 | 近 20 指数日 volume 均值（L153，`or 0`） | relay daily.vol(手)×100=股 |
| amount20 | vol20×当日 close（L154，**不是成交额**） | 同上 |
| turn5 | daily_basic.turnover_rate @当日（L106+L155-157，**当日一天非 5 日均**，单位 %） | relay daily_basic |
| a101_6 | −Pearson(近 10 指数日 (open,volume) 非零对, ≥8 对)（L144-148） | relay daily.open/vol |

窗口语义（L103-116）：cs 按指数日期序列（relay index_daily 399001.SZ）取近 261 槽，
缺槽=0；**近 64 槽任一为 0/缺失 → 该股当日整行不产出**（L116）；当日须有 close 且
volume 非零（L111-112）。停牌日不占窗口（槽位为 0 触发整行剔除）。

复权口径（2026-10-05 实测定案，证据 logs/25_rebuild_compare_*.log）：
**FM bars 是拼接序列**——≤20231205 为旧时点前复权（qfq@采集时点：000001 比率 1.01-1.03
漂移、600519 仅 0.96），≥20231206 为不复权（大除权样本 FM/raw≡1.0000）；vol 单位
手/股 切换同日 20231206。故 v2 的 ret/rsi/vol/amount/a101_6 凡窗口跨越该边界即被污染
（实测 DIFF 集中在边界后各自窗口长度内：ret63 63 天带 20231206-20240311、rsi14 15、
ret21 21、vol20 20、a101_6 10，带外逐位一致）。本重建用 relay 未复权价全序列，
窗口语义与 runner 逐字一致——除权日在 ret21/63/rsi14 中表现为真实跳空（runner 原语义）。
"""
import numpy as np
import pandas as pd

FACT7 = ["a101_6", "ret63", "turn5", "vol20", "amount20", "rsi14", "ret21"]


def _to_suffix(bare):
    return (bare + ".SH") if bare.startswith(("60", "68", "90")) else (
        bare + ".BJ" if bare.startswith(("8", "4", "92")) else bare + ".SZ")


def rebuild_a1016_inputs(con, start="20200309", end="20260930", calendar_dates=None):
    """返回长表 DataFrame[date(str), code(bare), a101_6, ret63, turn5, vol20, amount20,
    rsi14, ret21]，仅含 (runner L111-116 语义下) 应产出行的格子。

    calendar_dates：可选日期轴覆写（列表，升序）。默认查 index_daily 399001.SZ；
    传月份分块轴（≥70 槽暖期）时窗口语义不变（全部窗口 ≤64 槽，相对位置一致），
    用于按月建仓（store_v2）而不必全轴驻内存。"""
    # 指数日历（runner L36：index_daily 399001.SZ 全序列）。
    # 注意：日期轴必须从 20191202 全量构建（窗口暖机），输出时再过滤 [start, end]——
    # 先裁轴会丢掉前 64 槽暖期导致首行推迟约 64 个交易日（20200610 bug，已修）。
    if calendar_dates is None:
        dates = [str(r[0]) for r in con.execute(
            "SELECT trade_date FROM index_daily WHERE ts_code='399001.SZ' ORDER BY trade_date")]
    else:
        dates = [str(d) for d in calendar_dates]
        start = max(start, dates[0])                   # 分块轴早于 start 时以轴为准
    di = {d: t for t, d in enumerate(dates)}
    T = len(dates)

    # relay daily 非 BJ（runner 数据链无北交所）；范围放宽到窗口暖期起点前
    warmup_start = dates[max(0, di.get(start, 0) - 64)]
    daily = pd.read_sql_query(
        "SELECT d.ts_code, d.trade_date, d.open, d.close, d.vol FROM daily d WHERE d.ts_code IN (SELECT DISTINCT ts_code FROM daily WHERE ts_code NOT LIKE '%.BJ') AND d.ts_code NOT LIKE '%.BJ' AND d.trade_date>=? AND d.trade_date<=?",
        con, params=[warmup_start, end])
    daily["code"] = daily.ts_code.str[:6]
    for c in ("open", "close", "vol"):
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    codes = sorted(daily.code.unique())
    ci = {c: j for j, c in enumerate(codes)}
    N = len(codes)

    def grid(df, col):
        g = np.full((T, N), np.nan)
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.code.map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)                 # 非日历日/非股票集（如 daily_basic 含北交所）剔除
        g[ii[m].astype(int), jj[m].astype(int)] = df[col].to_numpy()[m]
        return g

    close = grid(daily, "close")
    open_ = grid(daily, "open")
    vol = grid(daily, "vol") * 100.0                    # 手→股（REVIEW_023 统一口径）

    turn = pd.read_sql_query(
        "SELECT ts_code, trade_date, turnover_rate FROM daily_basic WHERE trade_date>=? AND trade_date<=?",
        con, params=[warmup_start, end])
    turn["code"] = turn.ts_code.str[:6]
    turn["turnover_rate"] = pd.to_numeric(turn.turnover_rate, errors="coerce")
    turng = grid(turn, "turnover_rate")

    # ---- 逐字公式（向量化）----
    present = np.isfinite(close) & (close > 0)          # L115-116：cs 槽位非 0
    cl_df = pd.DataFrame(close, index=dates)
    has64 = cl_df.notna().rolling(64, min_periods=64).min().to_numpy() == 1.0
    today_ok = present & np.isfinite(vol) & (vol > 0)   # L111-112：当日 close、volume 均真值
    elig = has64 & today_ok

    ret63 = (close / np.roll(close, 63, axis=0) - 1)     # L117：cl/cs[-64]
    ret21 = (close / np.roll(close, 21, axis=0) - 1)     # cl/cs[-22]
    ret63[:63] = np.nan
    ret21[:21] = np.nan

    # rsi14（L136-141）：14 个差值的上行和/下行和
    dif = cl_df.diff()
    up = dif.clip(lower=0).rolling(14, min_periods=14).sum()
    dn = (-dif.clip(upper=0)).rolling(14, min_periods=14).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi14 = (100 * up / (up + dn)).to_numpy().copy()
    rsi14[(up + dn).to_numpy() == 0] = 50.0

    vol20 = pd.DataFrame(vol, index=dates).rolling(20, min_periods=20).mean().to_numpy()  # L153
    amount20 = vol20 * close                            # L154

    # a101_6（L144-148）：近 10 槽 (open,vol) 双非零对的 Pearson 相关取负，≥8 对
    op = pd.DataFrame(np.where(np.isfinite(open_) & (open_ != 0), open_, np.nan), index=dates)
    vv = pd.DataFrame(np.where(np.isfinite(vol) & (vol != 0), vol, np.nan), index=dates)
    corr = op.rolling(10, min_periods=8).corr(vv).to_numpy()
    a1016 = -corr

    # 输出长表（只取 elig 格子；日期过滤在窗口计算之后，保证暖期完整）
    tt, jj_ = np.nonzero(elig)
    sel = np.array([dates[t] >= start for t in tt], dtype=bool)
    tt, jj_ = tt[sel], jj_[sel]
    out = pd.DataFrame({
        "date": [dates[t] for t in tt],
        "code": [codes[j] for j in jj_],
        "a101_6": a1016[tt, jj_],
        "ret63": ret63[tt, jj_],
        "turn5": turng[tt, jj_],
        "vol20": vol20[tt, jj_],
        "amount20": amount20[tt, jj_],
        "rsi14": rsi14[tt, jj_],
        "ret21": ret21[tt, jj_],
    })
    return out, dates, codes
