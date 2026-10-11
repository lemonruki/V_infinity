# -*- coding: utf-8 -*-
"""Engine2 单元测试（构造数据，无 DB）：手数/日期费率/delist_zero/分红/ST 三档/风控规则。"""
import numpy as np
import pytest

from vinf.bt.engine2 import Engine2, ExecConfig, fees_at, min_lot


def _base(T=60, N=6):
    """构造：6 只股票，codes 决定板块（60/68=科创 200股、30=创业板、其余主板）。"""
    codes = np.array(["600001", "600002", "000003", "300004", "688005", "600006"])
    raw_open = np.full((T, N), 10.0)
    raw_close = np.full((T, N), 10.0)
    for t in range(T):                       # 温和上行
        raw_open[t] *= 1 + 0.001 * t
        raw_close[t] *= 1 + 0.001 * t
    base = dict(
        dates=[f"2024{m:02d}{d:02d}" for m in range(1, 3) for d in range(1, 31)][:T],
        T=T, N=N, codes=codes,
        raw_open=raw_open, raw_close=raw_close,
        amount=np.full((T, N), 1e9), total_mv=np.full((T, N), 5e6),   # 市值 50 亿
        traded=np.ones((T, N), bool), delist=np.zeros((T, N), bool),
        one_word_up=np.zeros((T, N), bool), one_word_dn=np.zeros((T, N), bool),
        st_kind=np.zeros((T, N), np.uint8),
        dividends=[], board=np.array([2, 2, 2, 1, 0, 2]))
    return base


def _score(T=60, N=6):
    sc = np.full((T, N), np.nan)
    sc[:, :3] = np.linspace(2, 1, 3)         # 主板前三名
    sc[:, 3] = 1.5                           # 创业板
    sc[:, 4] = 1.2                           # 科创板
    sc[:, 5] = 0.8
    return sc


def test_fees_at_dates():
    assert fees_at("20220101", "sell") == (0.001, 0.00002)
    assert fees_at("20230901", "sell") == (0.0005, 0.00001)
    assert fees_at("20221201", "sell") == (0.001, 0.00001)
    assert fees_at("20240101", "buy")[0] == 0.0
    assert min_lot(0) == 200 and min_lot(1) == 100 and min_lot(2) == 100


def test_lot_and_star_excluded_main_pool():
    b = _base()
    eng = Engine2(b, ExecConfig(capital=100_000, legacy_t1_filter=True))
    tg = eng.plan_day(_score(), 30, K=3, pool="main")
    assert set(tg) == {0, 1, 2}              # 只主板
    # 10 万 / 3 只 ≈ 3.3 万；价 ~10.3 → 3200 股（整百）
    eng.fill_day(tg, 30)
    assert len(eng.positions) == 3
    for p in eng.positions:
        assert p["shares"] % 100 == 0 and p["shares"] >= 100


def test_risk_rules_mask_low_price_and_mv():
    b = _base()
    b["raw_close"][30, 0] = 1.5              # <2 元 → 风控排除
    b["total_mv"][30, 1] = 50_000            # <10 亿(万) → 风控排除
    eng = Engine2(b, ExecConfig())
    tg = eng.plan_day(_score(), 30, K=3, pool="main")
    assert 0 not in tg and 1 not in tg and 2 in tg


def test_st_tiers():
    b = _base()
    b["st_kind"][30:, 0] = 1                 # ST
    b["st_kind"][30:, 1] = 2                 # *ST
    for policy, expect in (("exclude_all", {2, 5}), ("exclude_star", {0, 2, 5}),
                           ("include_all", {0, 1, 2})):
        eng = Engine2(b, ExecConfig(st_policy=policy, legacy_t1_filter=True))
        tg = eng.plan_day(_score(), 35, K=3, pool="main")
        assert set(tg) == expect, policy


def test_delist_zero_and_dividend():
    b = _base()
    b["dividends"] = [(0, 35, 0.5, 0.0, 0.0)]  # (j, k, cash, bo, co)
    eng = Engine2(b, ExecConfig(capital=100_000))
    tg = eng.plan_day(_score(), 30, K=1, pool="main")
    eng.fill_day(tg, 30)                     # 买入时 st_kind=0（正常）
    b["st_kind"][32:, 0] = 2                 # 买入后变 *ST → 退市时按 0 计价
    sh0 = eng.positions[0]["shares"]
    cash_before = eng.cash
    eng._dividends_at(35)
    assert eng.cash == cash_before + sh0 * 0.5
    b["delist"][40:, 0] = True
    eng._close_delisted(40)
    assert all(p["j"] != 0 for p in eng.positions)
    dz = [t for t in eng.trades if t["kind"] == "delist_zero"]
    assert len(dz) == 1 and dz[0]["ret"] < -0.99
    assert eng.stats["delist_zero"] == 1


def test_delist_ma_uses_last_price():
    """非 ST 退市（合并/私有化）→ 用最后收盘价近似对价，不按 0。"""
    b = _base()
    eng = Engine2(b, ExecConfig(capital=100_000))
    tg = eng.plan_day(_score(), 30, K=2, pool="main")
    eng.fill_day(tg, 30)
    p1 = [p for p in eng.positions if p["j"] == 1][0]
    b["delist"][40:, 1] = True
    eng._close_delisted(40)
    assert all(p["j"] != 1 for p in eng.positions)
    ma = [t for t in eng.trades if t["kind"] == "delist_ma"]
    assert len(ma) == 1 and ma[0]["ret"] > -0.99
    assert eng.stats.get("delist_ma", 0) == 1


def test_run_no_future_booking():
    """决策日当天 NAV 不得包含次日开盘成交（无预记）。"""
    b = _base()
    eng = Engine2(b, ExecConfig(capital=100_000))
    r, nav, trades = eng.run(_score(), H=10, K=2, pool="main", start_offset=30)
    # 首个决策日 30：nav[30] 应仍是全现金（执行在 31）
    assert nav[30] == pytest.approx(100_000)
    assert nav[31] < 100_000 or len(eng.positions) > 0


def test_st_kind_carry_in(tmp_path):
    """携带态回归：*ST 段开始于窗口首日之前 → 窗口起点即 tier=2（2026-10-07 修复）。"""
    import sqlite3
    db = str(tmp_path / "nc.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE namechange(ts_code TEXT, name TEXT, start_date TEXT, "
                "end_date TEXT, ann_date TEXT, change_reason TEXT)")
    con.executemany("INSERT INTO namechange VALUES(?,?,?,?,?,?)", [
        ("600186.SH", "*ST莲花", "20190429", "20200408", None, "*ST"),
        ("600186.SH", "莲花健康", "20200409", "20240314", None, "撤销*ST"),
        ("600732.SH", "ST新梅", "20200501", "20210101", None, "ST"),
    ])
    con.commit()
    from vinf.bt.engine2 import st_kind_grid
    dates = [f"2020{m:02d}{d:02d}" for m in range(1, 13) for d in range(1, 29)][:160]
    g = st_kind_grid(con, dates, ["600186", "600732"], {"600186": 0, "600732": 1})
    con.close()
    assert g[0, 0] == 2                          # 窗口起点即 *ST（携带态）
    assert g[dates.index("20200409"), 0] == 0    # 撤销日恢复
    assert g[0, 1] == 0 and g[dates.index("20200501"), 1] == 1


def test_stock_dividend_10for10_plus_cash():
    """10 送 10 加每 10 股派 1 元：除权后股数翻倍、现金到账；
    账户总值 = 原股数 × (新价格×2 + 1×0.9[税后近似=1元不扣税简化]) ≈ 原值。
    REVIEW_067 三：raw 计价不处理送转 = 凭空亏一半。"""
    b = _base()
    # 构造：股票 3（创业板，K=1 时 top1 买不到 → 用 K=2）
    # 除权日 t=35：10送10（bo=10.0）+ 10派1（cash=0.1/股）
    b["dividends"] = [(0, 35, 0.1, 1.0, 0.0)]  # j=0, k=35, cash=0.1/股, bo=1.0(10送10=每股加1股)
    # 修改价格：t=35 起股价减半（模拟除权）
    for t in range(35, 60):
        b["raw_close"][t, 0] = b["raw_close"][t, 0] / 2
        b["raw_open"][t, 0] = b["raw_open"][t, 0] / 2

    eng = Engine2(b, ExecConfig(capital=100_000, dividends=True))
    tg = eng.plan_day(_score(), 30, K=1, pool="main")
    eng.fill_day(tg, 30)                     # 买股票 0
    p = eng.positions[0]
    sh_before = p["shares"]
    nav_before = eng.nav_at(34)              # 除权前一日 NAV
    cash_before = eng.cash

    eng._dividends_at(35)                    # 除权日：送股+分红

    # 股数翻倍
    assert p["shares"] == sh_before * 2
    # 现金到账（税前简化：sh_before × 0.1）
    assert eng.cash == cash_before + sh_before * 0.1
    # NAV 前后：股价减半 + 股数翻倍 + 现金分红 = 基本持平
    nav_after = eng.nav_at(35)
    # 除权日 close 已经减半，nav_at 用 close 计价
    # nav_after ≈ nav_before + sh_before * 0.1（现金分红）
    # 股数×半价 = 原股数×原价 → 股票市值不变，只多了现金分红
    assert nav_after > nav_before            # 有分红应该是正的
    # 差值 ≈ 现金分红（股价微小波动忽略）
    assert abs(nav_after - nav_before - sh_before * 0.1) < nav_before * 0.01


def test_bench_list_default():
    """REVIEW_073 二：默认候补模式——plan_day 返回 2K 个，t+1 事件不影响。"""
    b = _base()
    sc = np.full((60, 6), np.nan)
    sc[:, 0] = 3.0; sc[:, 1] = 2.0; sc[:, 2] = 1.0; sc[:, 5] = 0.5
    eng = Engine2(b, ExecConfig(capital=100_000))
    # t+1 事件
    b["one_word_up"][31, 0] = True
    b["traded"][31, 1] = False
    targets = eng.plan_day(sc, 30, K=2, pool="main")
    assert len(targets) == 4                       # 2K = 4
    assert 0 in targets and 1 in targets           # t+1 事件不影响 plan


def test_bench_list_fill_replaces():
    """REVIEW_073 二：fill_day 筛选候补——一字涨停跳过，递补买入。"""
    b = _base()
    sc = np.full((60, 6), np.nan)
    sc[:, 0] = 3.0; sc[:, 1] = 2.0; sc[:, 2] = 1.0; sc[:, 5] = 0.5
    eng = Engine2(b, ExecConfig(capital=100_000))
    targets = eng.plan_day(sc, 30, K=2, pool="main")
    b["one_word_up"][31, 0] = True                # t+1 一字涨停
    targets = [j for j in targets if j < b["N"]]  # 安全截断
    eng.fill_day(targets, 30, K=2)
    bought = [p["j"] for p in eng.positions]
    assert 0 not in bought                        # 一字涨停买不进
    assert 1 in bought                            # 次高递补
    assert len(bought) <= 2                       # 最多 K=2 只
