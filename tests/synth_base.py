# -*- coding: utf-8 -*-
"""C2 合成 base：键、形状、单位、旗标口径与真实 load_base + augment_base 一致（docs/SCHEMA.md 第三节）。

只用随机数生成，不连任何数据库（红线 2、9）。覆盖真实数据里会出现的情形：
- 停牌：整段无行情（价格、成交额、市值都是 NaN，traded=False）；
- 涨跌停：按前收和板块幅度算涨跌停价（主板 10%、ST 5%、创业板/科创板 20%；
  主板新股首日 +44%/−36%，创业板/科创板新股前 5 日不设涨跌停），收盘与开盘都夹在其中；
  另外植入一字涨停、一字跌停、开盘涨停后打开三类事件；
- ST / *ST：按时间段置位（st=True，st_kind=1 或 2），期间涨跌幅 5%；
- 退市：退市前先 *ST，最后交易日之后无行情，delist 从退市日起置 True（不回填过去），
  dl_map 给出 {代码: 退市日}；另有样本开始前就已退市的股票（整段无行情）；
- 新股：上市日之前无行情；
- S 前缀：未股改主板股票，样本前段 s_prefix=True；
- 除权除息：现金分红与送转，后复权因子随之跳变，dividends 事件表与 augment_base 同构；
- 低价股（<2 元）与小市值股（<10 亿），用来检验股票池过滤。

前 clean_head 只股票（代码排序后的头部，都是主板）不植入任何事件，便于在固定列上做手算断言。

单位（与真实库一致）：raw_open/raw_close 元（未复权）；ohfq/chfq/dn_h 元（后复权 = 原价 × 复权因子）；
amount 元；total_mv 万元；st_kind uint8；board int（0 科创 / 1 创业 / 2 主板）。
"""
import numpy as np
import pandas as pd

# 板块代码段（不含北交所：load_base 会剔除 .BJ）
_PREFIXES = {
    2: ("600", "601", "603", "000", "001", "002"),   # 主板
    1: ("300",),                                     # 创业板
    0: ("688",),                                     # 科创板
}
_BOARD_SHARE = {2: 0.70, 1: 0.15, 0: 0.15}


def board_of(code):
    """与 augment_base 相同的板块口径。"""
    c = str(code)
    return 0 if c.startswith("68") else 1 if c.startswith("30") else 2


def _r2(x):
    """按分取整（交易所价格最小变动 0.01 元）。"""
    return np.round(x, 2)


def _make_codes(N, rng, clean_head):
    """生成 N 个不重复的 6 位代码（升序，与 load_base 一致）。
    头部 clean_head 只固定为 000001… 的主板代码；其他 000 段代码从 000100 起抽，
    所以升序排列后头部一定是这几只。"""
    n_by = {b: int(round(N * s)) for b, s in _BOARD_SHARE.items()}
    n_by[2] = N - n_by[1] - n_by[0]
    if n_by[2] < clean_head or clean_head > 99:
        raise ValueError(f"clean_head={clean_head} 超过主板股票数 {n_by[2]} 或 99")
    codes = {f"000{k + 1:03d}" for k in range(clean_head)}
    for b, n in n_by.items():
        target = len(codes) + n - (clean_head if b == 2 else 0)
        while len(codes) < target:
            p = _PREFIXES[b][rng.integers(len(_PREFIXES[b]))]
            codes.add(p + f"{rng.integers(100 if p == '000' else 0, 1000):03d}")
    return np.array(sorted(codes))


def make_synth_base(T=1100, N=300, seed=7, start="2020-01-02", *,
                    signal=None, beta=0.004, sigma=0.02, clean_head=10,
                    p_ipo=0.08, p_delist=0.04, p_delisted_before=0.01, p_st=0.06,
                    p_s_prefix=0.02, p_susp=0.15, p_lowpx=0.03, p_smallcap=0.05,
                    p_dividend=0.6, n_limit_events=3):
    """返回 (base, truth)。

    signal：(T, N) 数组或 None。给了就让第 t 天的收盘到收盘对数收益含 beta × signal[t-1]
    （信号在 t-1 收盘可观测），用来检验框架能否找回真信号。
    truth：植入事件的明细（up_limit/down_limit 原价网格、各事件的 (j, t) 列表等），只给测试核对用，
    不属于 base。"""
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range(start, periods=T)]
    n_main = N - 2 * int(round(N * _BOARD_SHARE[0]))
    clean_head = max(0, min(clean_head, n_main // 2, 99))   # 小 N 时自动收缩，至少留一半主板植入事件
    codes = _make_codes(N, rng, clean_head)
    board = np.array([board_of(c) for c in codes])
    eligible = np.arange(clean_head, N)            # 可以植入事件的列

    def pick(p, pool=None):
        pool = eligible if pool is None else pool
        k = int(round(p * len(eligible)))
        k = max(1, min(k, len(pool))) if p > 0 and len(pool) else 0
        return set(rng.choice(pool, size=k, replace=False).tolist()) if k else set()

    main_pool = np.array([j for j in eligible if board[j] == 2])
    # ---- 生命周期：新股、退市、样本前已退市 ----
    delisted_before = pick(p_delisted_before)
    left = np.array([j for j in eligible if j not in delisted_before])
    ipo = pick(p_ipo, left)
    left = np.array([j for j in left if j not in ipo])
    delisted = pick(p_delist, left)
    list_t = np.zeros(N, int)                      # 上市日下标（0 = 样本前已上市）
    for j in ipo:
        list_t[j] = int(rng.integers(int(T * 0.1), int(T * 0.8)))
    delist_t = np.full(N, T, int)                  # 退市日下标（T = 样本内未退市）
    for j in delisted:
        delist_t[j] = int(rng.integers(int(T * 0.3), T - 5))
    for j in delisted_before:
        delist_t[j] = 0
    dl_map = {str(c): "" for c in codes}
    for j in delisted:
        dl_map[str(codes[j])] = dates[delist_t[j]]
    for j in delisted_before:
        dl_map[str(codes[j])] = (pd.Timestamp(dates[0]) - pd.Timedelta(days=400)).strftime("%Y%m%d")

    alive = np.zeros((T, N), bool)                 # 上市且未退市（不管停牌）
    for j in range(N):
        alive[list_t[j]:delist_t[j], j] = True

    # ---- ST / *ST（退市股退市前 60 日 *ST）、S 前缀 ----
    st_kind = np.zeros((T, N), np.uint8)
    st_spells = []
    for j in pick(p_st, np.array([j for j in left if j not in delisted])):
        a = int(rng.integers(0, T - 30))
        b = int(min(T, a + rng.integers(30, 250)))
        st_kind[a:b, j] = int(rng.integers(1, 3))
        st_spells.append((j, a, b))
    for j in delisted:
        a = max(list_t[j], delist_t[j] - 60)
        st_kind[a:delist_t[j], j] = 2
        st_spells.append((j, a, delist_t[j]))
    st_kind[~alive] = 0
    st = st_kind > 0
    s_prefix = np.zeros((T, N), bool)
    s_pool = np.array([j for j in main_pool if j not in delisted_before and j not in ipo
                       and not st[:, j].any()])
    s_stocks = pick(p_s_prefix, s_pool)
    for j in s_stocks:
        s_prefix[: int(rng.integers(int(T * 0.1), int(T * 0.5))), j] = True

    # ---- 停牌 ----
    susp = np.zeros((T, N), bool)
    susp_spells = []
    for j in pick(p_susp):
        for _ in range(int(rng.integers(1, 4))):
            a = int(rng.integers(0, T - 2))
            b = int(min(T, a + rng.integers(1, 31)))
            susp[a:b, j] = True
            susp_spells.append((j, a, b))
    trade_day = alive & ~susp

    # ---- 价格水平、股本、除权事件 ----
    low_px = pick(p_lowpx, main_pool)
    small = pick(p_smallcap)
    px0 = np.exp(rng.normal(np.log(15.0), 0.6, N))
    for j in low_px:
        px0[j] = rng.uniform(1.2, 1.9)
    mv0 = np.exp(rng.normal(13.0, 0.8, N))          # 万元（约 4 亿 ~ 几百亿）
    mv0 = np.maximum(mv0, 2e5)
    for j in small:
        mv0[j] = rng.uniform(3e4, 9e4)              # 3 亿 ~ 9 亿
    shares = mv0 / px0                              # 万股
    af = np.exp(rng.uniform(0.0, 1.5, N))           # 初始后复权因子（真实因子通常 ≥ 1）

    div_at = {}                                     # (t, j) -> (cash, bo, co)
    for j in pick(p_dividend):
        for t in range(int(rng.integers(20, 200)), T, 245):   # 大约每年一次
            cash = float(_r2(px0[j] * rng.uniform(0.005, 0.03)))
            bo = float(rng.choice([0.0, 0.0, 0.0, 0.2, 0.3]))
            co = float(rng.choice([0.0, 0.0, 0.0, 0.0, 0.1]))
            div_at[(t, j)] = (cash, bo, co)

    # ---- 涨跌停事件 ----
    ev_pool = [j for j in eligible if j not in delisted_before]
    lim_ev = {}
    for kind in ("one_word_up", "one_word_dn", "open_up_then_fall"):
        for _ in range(n_limit_events * max(1, N // 100)):
            j = int(rng.choice(ev_pool))
            lo = max(1, list_t[j] + 6)
            hi = min(T, delist_t[j])
            if hi - lo < 2:
                continue
            lim_ev[(int(rng.integers(lo, hi)), j)] = kind

    # ---- 逐日生成原价（涨跌停依赖前收，只能按日推进）----
    eps = rng.standard_normal((T, N))
    on = 0.002 * rng.standard_normal((T, N))
    wick = np.abs(0.006 * rng.standard_normal((T, N, 2)))
    shape = (T, N)
    o, h, l, c = (np.full(shape, np.nan) for _ in range(4))
    up, dn = np.full(shape, np.nan), np.full(shape, np.nan)
    amount, total_mv = np.full(shape, np.nan), np.full(shape, np.nan)
    af_g = np.full(shape, np.nan)
    pre = px0.copy()
    dividends = []
    n_traded = np.zeros(N, int)                     # 已上市交易日数（新股首日/前 5 日判定）
    for t in range(T):
        for j in range(N):
            if (t, j) in div_at and alive[t, j]:
                cash, bo, co = div_at[(t, j)]
                if cash < pre[j] * 0.5:
                    new_pre = (pre[j] - cash) / (1.0 + bo + co)
                    af[j] *= pre[j] / new_pre
                    pre[j] = new_pre
                    shares[j] *= 1.0 + bo + co
                    dividends.append((j, t, cash, bo, co))
        af_g[t] = af
        ok = trade_day[t]
        if not ok.any():
            continue
        pct = np.where(board == 2, 0.10, 0.20)
        pct = np.where(st[t], 0.05, pct)
        up_t = _r2(pre * (1 + pct))
        dn_t = _r2(pre * (1 - pct))
        first = n_traded == 0
        up_t = np.where(first & (board == 2), _r2(pre * 1.44), up_t)
        dn_t = np.where(first & (board == 2), _r2(pre * 0.64), dn_t)
        nolim = (n_traded < 5) & (board != 2)
        up_t = np.where(nolim, np.nan, up_t)
        dn_t = np.where(nolim, np.nan, dn_t)
        drift = beta * signal[t - 1] if (signal is not None and t > 0) else 0.0
        r = drift + sigma * eps[t]
        lo_b = np.where(np.isfinite(dn_t), dn_t, 0.01)
        hi_b = np.where(np.isfinite(up_t), up_t, np.inf)
        c_t = np.clip(_r2(pre * np.exp(r)), lo_b, hi_b)
        o_t = np.clip(_r2(pre * np.exp(on[t])), lo_b, hi_b)
        h_t = np.minimum(_r2(np.maximum(o_t, c_t) * (1 + wick[t, :, 0])), hi_b)
        l_t = np.maximum(_r2(np.minimum(o_t, c_t) * (1 - wick[t, :, 1])), lo_b)
        for j in range(N):
            kind = lim_ev.get((t, j))
            if kind is None or not ok[j] or not np.isfinite(up_t[j]):
                continue
            if kind == "one_word_up":
                o_t[j] = h_t[j] = l_t[j] = c_t[j] = up_t[j]
            elif kind == "one_word_dn":
                o_t[j] = h_t[j] = l_t[j] = c_t[j] = dn_t[j]
            else:                                   # 开盘涨停，盘中打开，收盘回落
                o_t[j] = h_t[j] = up_t[j]
                c_t[j] = max(dn_t[j], _r2(pre[j] * 1.02))
                l_t[j] = min(c_t[j], l_t[j])
        sel = ok
        o[t, sel], h[t, sel], l[t, sel], c[t, sel] = o_t[sel], h_t[sel], l_t[sel], c_t[sel]
        up[t, sel], dn[t, sel] = up_t[sel], dn_t[sel]
        vol_amt = np.exp(rng.normal(18.0, 0.5, N))  # 元（约 6500 万）
        flat = (o_t == h_t) & (h_t == l_t)
        amount[t, sel] = np.where(flat, vol_amt * 0.05, vol_amt)[sel]
        total_mv[t, sel] = (c_t * shares)[sel]
        pre = np.where(sel, c_t, pre)
        n_traded += sel.astype(int)

    # ---- 旗标：与 load_base 同一套公式（原价比较）----
    fin = np.isfinite
    limit_up_open = fin(o) & fin(up) & (o >= up)
    one_word_up = limit_up_open & (o == h) & (h == l)
    one_word_dn = fin(o) & fin(h) & fin(l) & fin(dn) & (o == h) & (h == l) & (l == dn)
    close_lu = fin(c) & fin(up) & (c >= up)
    close_ld = fin(c) & fin(dn) & (c <= dn)
    open_le_dn = fin(o) & fin(dn) & (o <= dn)
    traded = fin(o) & fin(c)
    delist = np.zeros(shape, bool)
    for j in delisted:
        delist[delist_t[j]:, j] = True
    for j in delisted_before:
        delist[:, j] = True

    base = dict(
        dates=dates, T=T, N=N, codes=codes,
        ohfq=o * af_g, chfq=c * af_g, dn_h=dn * af_g,
        one_word_up=one_word_up, one_word_dn=one_word_dn,
        close_lu=close_lu, close_ld=close_ld, traded=traded,
        delist=delist, dl_map=dl_map, st=st, s_prefix=s_prefix,
        limit_up_open=limit_up_open, open_le_dn=open_le_dn,
        raw_open=o, raw_close=c, amount=amount, total_mv=total_mv,
        dividends=sorted(dividends, key=lambda x: (x[1], x[0])),
        st_kind=st_kind, board=board)
    truth = dict(
        up_limit=up, down_limit=dn, high=h, low=l, adj_factor=af_g,
        list_t=list_t, delist_t=delist_t, ipo=sorted(ipo), delisted=sorted(delisted),
        delisted_before=sorted(delisted_before), st_spells=st_spells,
        s_prefix_stocks=sorted(s_stocks), susp_spells=susp_spells,
        low_px=sorted(low_px), small_cap=sorted(small),
        limit_events={k: v for k, v in lim_ev.items()}, clean_head=clean_head)
    return base, truth
