# -*- coding: utf-8 -*-
"""C6 组合到持仓的桥接：把模型分数接到 Engine2 的输入格式，按 Engine2 口径回放。

与生产链路（vinf/bt/planfill.py 的 plan）同一口径，但只做研究回放，**不写账本、不改生产代码**：
1. 默认把**全部**分数交给 plan_day，与生产 planfill 完全一致（审查方裁定 D-C6-1）；可选参数 top_n
   （例如 2000，= 生产 plan 记账的 top2k_scores）先逐日截断，默认 None（关闭）；
2. Engine2.plan_day：股票池（主板）、ST、S 前缀、2 元、10 亿等风控过滤，取前 bench_mult×K
   （默认 2K）作为候补名单；
3. Engine2.run：t 日收盘决策、t+1 开盘成交（先卖后买、整手、按日期的印花税/过户费、佣金最低 5 元、
   停牌/一字顺延、退市归零、分红到账），默认 H=30、K=10（与生产 executor 相同）。
回放结果只用于研究对照，不构成任何收益结论。
"""
import numpy as np
import pandas as pd

from vinf.bt.engine2 import Engine2, ExecConfig

PROD_K, PROD_H, PROD_TOP_N = 10, 30, 2000


def top_n_mask(score, n=PROD_TOP_N):
    """逐行只保留分数最高的 n 个（其余置 NaN）；n=None 时原样返回副本。"""
    s = np.array(score, dtype=float, copy=True)
    if n is None:
        return s
    for t in range(s.shape[0]):
        row = s[t]
        ok = np.isfinite(row)
        if ok.sum() > n:
            cut = np.sort(row[ok])[-n]
            drop = ok & (row < cut)
            # 并列在门槛上的按列序保留前若干个，保证恰好 n 个
            tie = np.flatnonzero(ok & (row == cut))
            keep_tie = n - int((ok & (row > cut)).sum())
            row[drop] = np.nan
            row[tie[keep_tie:]] = np.nan
    return s


def scores_to_frame(score, base, n=PROD_TOP_N, score_col="score"):
    """分数网格 → 长表 [date, code, score_col]（每日前 n 名），与因子仓的行格式一致。"""
    s = top_n_mask(score, n)
    tt, jj = np.where(np.isfinite(s))
    return pd.DataFrame({"date": np.asarray(base["dates"])[tt],
                         "code": np.asarray(base["codes"])[jj].astype(str),
                         score_col: s[tt, jj]}).sort_values(["date", score_col],
                                                            ascending=[True, False],
                                                            ignore_index=True)


def plan_from_scores(base, score, t, *, K=PROD_K, pool="main", cfg=None, top_n=None):
    """某个决策日 t 的计划：score[t]（top_n 不为 None 时先截断）→ Engine2.plan_day。
    只读 score[t]（与生产 plan 一致）。
    返回 {decision_date, targets（前 K 个代码）, bench（完整候补名单代码）}。"""
    cfg = cfg or ExecConfig()
    sc = np.full((t + 1, base["N"]), np.nan)
    sc[t] = top_n_mask(np.asarray(score, float)[t:t + 1], top_n)[0]
    idx = Engine2(base, cfg).plan_day(sc, t, K, pool)
    codes = [str(base["codes"][j]) for j in idx]
    return {"decision_date": base["dates"][t], "targets": codes[:K], "bench": codes}


def replay(base, score, *, H=PROD_H, K=PROD_K, pool="main", cfg=None, top_n=None,
           start_offset=0):
    """按 Engine2 口径回放（top_n 默认 None：不截断，与生产一致）。返回 dict：daily_ret、nav、trades（DataFrame）与汇总统计。"""
    cfg = cfg or ExecConfig()
    s = top_n_mask(score, top_n)
    eng = Engine2(base, cfg)
    r, nav, trades = eng.run(s, H, K, pool, start_offset=start_offset)
    tr = pd.DataFrame(trades)
    ok = np.isfinite(nav)
    navv = nav[ok]
    dd = float(np.min(navv / np.maximum.accumulate(navv) - 1)) if len(navv) else np.nan
    n_days = int(ok.sum())
    ann = float((navv[-1] / cfg.capital) ** (243 / max(n_days, 1)) - 1) if len(navv) else np.nan
    return {"daily_ret": r, "nav": nav, "trades": tr,
            "summary": {"final_nav": float(navv[-1]) if len(navv) else np.nan,
                        "ann_return": ann, "max_drawdown": dd,
                        # Engine2 在平仓时记一笔（kind=sell / delist_zero 等，含 buy_t 与 sell_t）
                        "n_trades": int(len(tr)),
                        "trades_by_kind": tr["kind"].value_counts().to_dict() if len(tr) else {},
                        "H": H, "K": K, "top_n": top_n, "pool": pool}}
