# -*- coding: utf-8 -*-
"""合成器的持股层 E35–E37 与仓位层 E38（描述），规格见 docs/ALPHA_CANDIDATES.md（审查方 R-20261018-03 第 9 条）。
每个都带对照组；全部是 W2/W3 上的描述性统计，不登记试验。参数事先写在 docs/COMBINER_CONFIG.json（R-20261018-02）。

做法：E35、E36 每个交易日从排雷后的合成分里选出 10 只，转成一张“选股分”网格，再交给与 EVAL_STANDARD_V2 相同的组合引擎
（PortfolioEngine，默认执行口径与成本，全相位）。E37 用组合引擎自带的换手缓冲区（buffer = N / K）。

- E35 分层复制：剩余股票池按总市值五分位 × 申万一级行业分层，按层内股票数占比分配 10 个名额（最大余数法），每层取合成分
  最高的；对照组 = 同样分层、层内随机选（固定种子，20 次），报告随机组的中位数，超额要高于它。报告跟踪误差、相对股票池超额。
  替补（补充十八）：选中的股票在执行日买不进时，从同一分层里按排名往下找；同层没有可买的股票，该名额空仓（没有递补名单）。
  随机对照组用同样的规则：在同层可买的股票里随机选。
- E36 前 30 再选 10：合成分前 30 名里按顺序贪心选 10 只——与已选股票过去 60 日收益相关 < 0.7、同一申万一级行业不超过 3 只；
  替补（R-20261018-05）：选中的股票在执行日（t+1）买不进（停牌、退市、开盘涨停，口径与 Engine2 相同）时，按排名往下找
  下一只同时满足相关和行业限制的；前 30 名里找不到，该名额空仓（没有递补名单）。对照组 = 前 10 名、前 30 名等权。
- E37 持仓缓冲区（R-20261018-05）：没有持有期上限。每个调仓日（每 H 天）排名仍在前 N 名以内的持仓保留，空出的名额按排名
  从高到低补入未持有的股票（N 按参数规则只在 W2 上定）；对照组 = 不设缓冲区。报告换手、扣费前后的超额。
  Engine2 的候选名单只有前 bench_mult × K 名，保留区要看到前 N 名，所以缓冲区运行时 bench_mult 取 ⌈N / K⌉（至少默认的 2）。
- E38 防御层开关：只做描述——R3 熊市状态（综合状态 risk_off）触发时与不触发时，防御风格组合（市值偏大、低波）与合成
  总策略各自的超额；不改持仓、不定阈值。

申万一级行业（base["sw_l1"]）只有当前截面，不是 PIT（D-C8-5）：用到它的结果都标注“行业 = 当前截面”。
"""
import contextlib
import math
import warnings

import numpy as np

from . import benchmark as B
from . import evaluate as E

SW_NOTE = "行业 = 当前截面（sw_l1 不是 PIT，D-C8-5）"
DAYS = B.DAYS_PER_YEAR


# ---------------- 组合引擎的全相位统计（含换手、跟踪误差、扣费前） ----------------

@contextlib.contextmanager
def no_fees():
    """扣费前：Engine2 的佣金、最低佣金、印花税、过户费、滑点全部记 0（只在这个上下文里，退出时恢复）。"""
    from vinf.bt import engine2 as E2
    saved = (E2.FEE, E2.COMM_MIN, E2.fees_at)
    E2.FEE, E2.COMM_MIN = 0.0, 0.0
    E2.fees_at = lambda d, side: (0.0, 0.0)
    try:
        yield
    finally:
        E2.FEE, E2.COMM_MIN, E2.fees_at = saved


def _run(base, score, H, K, start, s1, buffer=1.0, gross=False):
    from vinf.bt.engine2 import ExecConfig
    from .portfolio_engine import PortfolioConfig, PortfolioEngine
    kw = {"bench_mult": max(ExecConfig().bench_mult, int(math.ceil(buffer)))} if buffer > 1 else {}
    cfg = ExecConfig(slip=0.0, **kw) if gross else ExecConfig(**kw)            # 候选名单要覆盖缓冲区的前 N 名
    pcfg = PortfolioConfig(buffer=float(buffer)) if buffer > 1 else PortfolioConfig()
    with (no_fees() if gross else contextlib.nullcontext()):
        eng = PortfolioEngine(base, cfg, pcfg)
        eng.reset()
        _, nav, trades = eng.run(score, int(H), int(K), "main", start_offset=int(start))
    nav = np.asarray(nav, float)
    r = np.full(len(nav), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[start + 1:s1] = nav[start + 1:s1] / nav[start:s1 - 1] - 1.0
    return r, _turnover(eng, trades, H, K, start, s1)


def _turnover(eng, trades, H, K, s0, s1):
    """换手 = 窗口内买入的只数 ÷（调仓次数 × K）。买入记录取已卖出的成交（buy_t = 决策日）加期末仍持有的仓位。"""
    buys = [tr["buy_t"] for tr in (trades or []) if tr.get("kind") != "buy"] + \
        [p["buy_t"] for p in getattr(eng, "positions", [])]
    n = sum(1 for d in buys if s0 <= d < s1)
    reb = len(range(s0, s1 - 1, int(H)))
    return float(n / (reb * K)) if reb else np.nan


def phase_stats(base, score, H, K, s0, s1, bench, buffer=1.0, gross=False, phases=None):
    """与 eval_v2.phase_excess 相同的全相位口径，另报每个相位的换手和跟踪误差（逐日超额的年化标准差）。
    返回 {"worst","worst_phase","mean","turnover","tracking_error","phases":[...]}。"""
    H = int(H)
    rows = []
    for p in (range(H) if phases is None else phases):
        start = s0 + p
        if start + 2 >= s1:
            continue
        r, to = _run(base, score, H, K, start, s1, buffer=buffer, gross=gross)
        ex = B.excess(r, bench, start, s1)
        d = r[start + 1:s1] - bench[start + 1:s1]
        d = d[np.isfinite(d)]
        rows.append({"phase": p, "ann_excess": ex["ann_excess"], "turnover": to,
                     "tracking_error": float(np.std(d, ddof=1) * math.sqrt(DAYS)) if len(d) > 2 else np.nan})
    fin = [x for x in rows if np.isfinite(x["ann_excess"])]
    if not fin:
        return {"H": H, "K": int(K), "worst": np.nan, "worst_phase": None, "mean": np.nan, "turnover": np.nan,
                "tracking_error": np.nan, "phases": rows}
    w = min(fin, key=lambda x: x["ann_excess"])

    def avg(k):
        v = [x[k] for x in rows if np.isfinite(x[k])]
        return float(np.mean(v)) if v else np.nan
    return {"H": H, "K": int(K), "worst": float(w["ann_excess"]), "worst_phase": w["phase"],
            "mean": float(np.mean([x["ann_excess"] for x in fin])),
            "turnover": avg("turnover"), "tracking_error": avg("tracking_error"),
            "phases": rows}


# ---------------- 选股分网格 ----------------

def pick_grid(score, U, picks, fallback=True):
    """picks：{t: [股票下标, ...]}（选中顺序）。选中的排最前；fallback=True 时其余池内股票按 score 排在后面（只作递补名单），
    False 时其余全是 NaN（买不进的名额空仓）。"""
    T, N = score.shape
    out = np.full((T, N), np.nan)
    with np.errstate(invalid="ignore"):
        rest = np.where(U & np.isfinite(score), score, np.nan)
    lo, hi = np.nanmin(rest) if np.isfinite(rest).any() else 0.0, np.nanmax(rest) if np.isfinite(rest).any() else 1.0
    scale = (hi - lo) or 1.0
    for t, idx in picks.items():
        row = (rest[t] - lo) / scale if fallback else np.full(N, np.nan)   # 0..1
        n = len(idx)
        row[np.asarray(idx, int)] = 2.0 + (n - np.arange(n)) / max(n, 1)   # 选中的：2..3，按选中顺序
        out[t] = row
    return out


def _industry_row(base, t, N, key="sw_l1"):
    ind = base.get(key)
    if ind is None:
        return np.array([None] * N, dtype=object)
    ind = np.asarray(ind, dtype=object)
    return ind[t] if ind.ndim == 2 else ind


def _missing(v):
    return v is None or (isinstance(v, float) and not np.isfinite(v)) or v == -1


# ---------------- E35 分层复制 ----------------

def strata(base, t, avail, mv_buckets=5, industry_key="sw_l1"):
    """avail 的股票（下标数组）按总市值分位（池内，mv_buckets 档）× 申万一级行业分层：{(档, 行业): 下标数组}。
    缺市值的单独一档 −1，缺行业的记 "NA"。"""
    idx = np.asarray(avail, int)
    if not len(idx):
        return {}
    mv = np.asarray(base["total_mv"], float)[t, idx]
    q = np.full(len(idx), -1)
    ok = np.isfinite(mv)
    if ok.any():
        order = np.argsort(np.argsort(mv[ok], kind="stable"), kind="stable")
        q[ok] = np.minimum((order * mv_buckets) // ok.sum(), mv_buckets - 1)
    ind = _industry_row(base, t, base["N"], industry_key)[idx]
    out = {}
    for j, qq, g in zip(idx, q, ind):
        out.setdefault((int(qq), "NA" if _missing(g) else str(g)), []).append(int(j))
    return {k: np.asarray(v, int) for k, v in out.items()}


def allocate(counts, K):
    """最大余数法：counts {层: 股票数} → {层: 名额}，合计 K（总数不足 K 时按总数）。余数相同按层内股票数多的、再按层的排序。"""
    total = sum(counts.values())
    K = min(int(K), total)
    if K <= 0:
        return {k: 0 for k in counts}
    quota = {k: K * c / total for k, c in counts.items()}
    out = {k: int(math.floor(v)) for k, v in quota.items()}
    left = K - sum(out.values())
    keys = sorted(counts, key=lambda k: (-(quota[k] - out[k]), -counts[k], str(k)))
    for k in keys[:left]:
        out[k] += 1
    return out


def e35_picks(base, score, U, s0, s1, K=10, mv_buckets=5, rng=None, industry_key="sw_l1", buyable=None):
    """{t: 选中的下标}。rng 为 None：每层取合成分最高的；给 rng：层内随机（对照组）。分层和名额只用 t 日的分数、市值、行业。
    buyable（T×N，见 buyable_next）给出时，执行日买不进的跳过，由同一分层里排名更低的替补（对照组：在同层可买的里随机）；
    同层可买的不够，该层少选（空仓）。名额按全部池内股票分配，买不进的也算在层内股票数里。"""
    picks = {}
    for t in range(s0, min(s1, base["T"])):
        avail = np.flatnonzero(U[t] & np.isfinite(score[t]))
        st = strata(base, t, avail, mv_buckets, industry_key)
        alloc = allocate({k: len(v) for k, v in st.items()}, K)
        chosen = []
        for k in sorted(st, key=str):
            n = alloc.get(k, 0)
            if not n:
                continue
            members = st[k]
            if buyable is not None:
                members = members[np.asarray(buyable[t], bool)[members]]
                n = min(n, len(members))
                if not n:
                    continue
            if rng is None:
                sel = members[np.argsort(-score[t, members], kind="stable")[:n]]
            else:
                sel = rng.choice(members, size=n, replace=False)
            chosen.extend(int(j) for j in sel)
        chosen.sort(key=lambda j: -score[t, j])
        picks[t] = chosen
    return picks


# ---------------- E36 前 30 再选 10 ----------------

def _ret_window(base, t, js, window):
    c = np.asarray(base["chfq"], float)
    lo = max(0, t - window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return c[lo + 1:t + 1][:, js] / c[lo:t][:, js] - 1.0          # 只用 t 日（含）以前的收盘价


def _corr(a, b, min_obs):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_obs:
        return np.nan
    x, y = a[m], b[m]
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def buyable_next(base, cfg=None):
    """T×N 布尔：t 日决策的股票在 t+1 日（执行日）能不能买进——口径与 Engine2 的买入跳过条件相同：执行日有成交、未退市、
    不是开盘涨停（默认执行口径是一字涨停 one_word_up；ExecConfig.fix_limit_open 时是开盘涨停 limit_up_open）。最后一行全 False。"""
    from vinf.bt.engine2 import ExecConfig
    cfg = cfg or ExecConfig()
    T, N = base["T"], base["N"]
    ok = np.zeros((T, N), bool)
    traded = np.asarray(base["traded"], bool)
    dl = np.asarray(base.get("delist", np.zeros((T, N), bool)), bool)
    lu = np.asarray(base["limit_up_open"] if cfg.fix_limit_open else base["one_word_up"], bool)
    ok[:-1] = traded[1:] & ~dl[1:] & ~lu[1:]
    return ok


def e36_picks(base, score, U, s0, s1, preselect=30, pick=10, max_corr=0.7, corr_window=60, max_per_industry=3,
              min_obs=20, industry_key="sw_l1", buyable=None):
    """{t: 选中的下标}。前 preselect 名里按合成分从高到低贪心：与已选的每一只过去 corr_window 日收益相关 < max_corr
    （共同有效天数不足 min_obs 时相关视为未知、不拦）、同一行业（缺行业不计）已选不到 max_per_industry 只。
    buyable（T×N，见 buyable_next）给出时，执行日买不进的跳过，由排名更低、同时满足限制的股票替补（R-20261018-05）；
    前 preselect 名里找不到就少选（空仓），不放宽约束。前 preselect 名按全部池内股票排名，买不进的也占名次。"""
    picks = {}
    for t in range(s0, min(s1, base["T"])):
        idx = np.flatnonzero(U[t] & np.isfinite(score[t]))
        cand = idx[np.argsort(-score[t, idx], kind="stable")[:preselect]]
        if buyable is not None:
            cand = cand[np.asarray(buyable[t], bool)[cand]]
        if not len(cand):
            picks[t] = []
            continue
        R = _ret_window(base, t, cand, corr_window)
        ind = _industry_row(base, t, base["N"], industry_key)
        chosen, cnt = [], {}
        for a, j in enumerate(cand):
            g = ind[j]
            if not _missing(g) and cnt.get(str(g), 0) >= max_per_industry:
                continue
            if any(np.isfinite(c) and c >= max_corr for c in (_corr(R[:, a], R[:, b], min_obs) for b, _ in chosen)):
                continue
            chosen.append((a, int(j)))
            if not _missing(g):
                cnt[str(g)] = cnt.get(str(g), 0) + 1
            if len(chosen) >= pick:
                break
        picks[t] = [j for _, j in chosen]
    return picks


# ---------------- E38 防御风格（只描述） ----------------

def defense_score(base, U, vol_window=60):
    """防御风格（候选 ③ 的方向：市值偏大、低波）：池内总市值百分位与（−过去 vol_window 日波动率）百分位的平均。"""
    from .combiner import cs_pct
    c = np.asarray(base["chfq"], float)
    T = c.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.vstack([np.full((1, c.shape[1]), np.nan), c[1:] / c[:-1] - 1.0])
    vol = np.full(c.shape, np.nan)
    with warnings.catch_warnings():                       # 整列缺失（停牌、未上市）：结果是 NaN，不是错误
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(vol_window, T):
            w = r[t - vol_window + 1:t + 1]
            n = np.isfinite(w).sum(axis=0)
            sd = np.nanstd(np.where(np.isfinite(w), w, np.nan), axis=0, ddof=1)
            vol[t] = np.where(n >= vol_window // 2, sd, np.nan)
    mv = np.asarray(base["total_mv"], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([cs_pct(mv, U), cs_pct(-vol, U)]), axis=0)


def r3_bear_flag(base, family, thresholds=None):
    """E38 的触发条件（R-20261018-05）：R3 熊市状态 = 综合状态 risk_off（趋势 down 且涨跌家数 weak 或波动率 high）。
    用冻结的 R3 阈值（regime_thresholds.json）；预热期（unknown）记 False。长度 T 的布尔，第 t 行只用 t 日收盘以前的数据。"""
    from . import regime as R3
    lab = R3.regime_labels(base, family=family, thresholds=thresholds)
    return np.asarray(lab["regime"].to_numpy(object) == "risk_off", bool)


def split_by_flag(daily_excess, flag, s0, s1):
    """逐日超额按触发标记（决策日的标记，长度 T 的布尔）分两段：{"on": {...}, "off": {...}}，每段年化均值和天数。"""
    out = {}
    x = np.asarray(daily_excess, float)
    f = np.asarray(flag, bool)
    for name, m in (("on", f), ("off", ~f)):
        sel = np.zeros(len(x), bool)
        sel[s0 + 1:s1] = m[s0:s1 - 1]                       # 第 t 日的收益属于 t−1 日收盘时的状态
        v = x[sel & np.isfinite(x)]
        out[name] = {"days": int(len(v)), "ann_mean_excess": float(np.mean(v) * DAYS) if len(v) else np.nan}
    return out


def daily_excess(base, score, H, K, s0, s1, bench):
    """相位 0 的逐日超额（E38 描述用）。"""
    r, _ = _run(base, score, H, K, s0, s1)
    return r - bench
