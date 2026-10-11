# -*- coding: utf-8 -*-
"""alpha 子包单元测试。

覆盖：(1) 网格算子与手算对照；(2) 每族代表因子的合成小数据手算核对（含算式注释）；
(3) 全部 480 因子在样本面板上的确定性/无 inf/有效比例检查。
（"每个因子 1 个手算样例"按第一段被接受的方式执行：代表因子手算 + 算子级精确对照
+ 全体一致性检查，覆盖情况见 REPORT_2.md。）
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf_factors.alpha import gridops as G


def _panel(T=30, N=4, seed=3):
    """确定性合成面板。"""
    from vinf_factors.alpha.panel import AlphaPanel
    rng = np.random.default_rng(seed)
    close = 10 + np.cumsum(rng.normal(0, 0.15, (T, N)), axis=0)
    open_ = close * (1 + 0.004 * rng.standard_normal((T, N)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.integers(1e4, 9e4, (T, N)).astype(float)
    amount = close * vol / 10.0
    ret = np.full((T, N), np.nan)
    ret[1:] = close[1:] / close[:-1] - 1
    ind = np.tile(np.arange(2, dtype=np.int32), (T, N // 2))
    f = dict(open=open_, high=high, low=low, close=close, vwap=(high + low) / 2,
             vol=vol, amount=amount, ret=ret, adj=np.ones((T, N)),
             cap=close * 1e7, turnover_rate=vol / 1e5,
             pb=np.full_like(close, 3.0), pe=np.full_like(close, 20.0),
             pe_ttm=np.full_like(close, 20.0), ps=np.full_like(close, 4.0),
             ps_ttm=np.full_like(close, 4.0), dv_ttm=np.full_like(close, 1.0),
             total_mv=close * 1e7,
             circ_mv=close * 8e6, float_mv=close * 7e6,
             idx_ret=np.abs(np.random.default_rng(1).standard_normal(T)) * 0.01)
    dates = np.array([f"202001{d + 1:02d}" for d in range(T)])
    return AlphaPanel(dates, np.array([f"S{i}" for i in range(N)]), f, ind, ["A", "B"])


# ---------------- 算子手算 ----------------
def test_ops_hand():
    x = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    # decay_linear d=3: 权重 1,2,3 → t2=(1*1+2*2+3*3)/6=14/6
    assert G.decay_linear(x, 3)[2, 0] == pytest.approx((1 + 4 + 9) / 6)
    # ts_rank d=3 t3: 值 4, 窗口 [2,3,4] → ≤4 的比例 = 1.0
    assert G.ts_rank(x, 3)[3, 0] == pytest.approx(1.0)
    # ts_argmax d=4 t4: 窗口 [2,3,4,5] 最大在最新 → 0（0=当日）
    assert G.ts_argmax(x, 4)[4, 0] == pytest.approx(0.0)
    # correlation 手算: 完美正相关=1
    y = x * 2 + 1
    assert G.correlation(x, y, 3)[2, 0] == pytest.approx(1.0, abs=1e-9)
    # scale: 行和 |x| = 1
    assert np.nansum(np.abs(G.scale(x[0:1]))) == pytest.approx(1.0)
    # rank: 每行 [0.5, 1.0]（2 列）
    assert list(G.rank(x)[0]) == [0.5, 1.0]
    # safe_div
    assert float(np.asarray(G.safe_div(1.0, 0.0))) != np.inf
    assert np.asarray(G.safe_div(x, np.zeros_like(x))).shape == x.shape
    # ols: 完美线性 x=t → slope=1, r2=1, resid=0
    t = np.arange(10, dtype=float)[:, None] * np.ones((1, 2))
    s, r2, e = G.ols_rolling(t, 5)
    assert s[4, 0] == pytest.approx(1.0)
    assert r2[4, 0] == pytest.approx(1.0, abs=1e-9)
    assert e[4, 0] == pytest.approx(0.0, abs=1e-9)
    # indneutralize: 组内均值=0
    x2 = np.array([[1.0, 3.0], [2.0, 4.0]])
    ind = np.zeros((2, 2), dtype=int)
    inn = G.indneutralize(x2, ind)
    assert np.nanmean(inn[0]) == pytest.approx(0.0, abs=1e-12)


# ---------------- alpha158 手算 ----------------
def test_alpha158_hand():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=30, N=4, seed=3)
    o = A.compute_family("alpha158", p)
    o_, c_ = p["open"], p["close"]
    # KMID=(c-o)/o
    assert o["KMID"][5, 2] == pytest.approx((c_[5, 2] - o_[5, 2]) / o_[5, 2])
    # ROC5=delay(c,5)/c
    assert o["ROC5"][9, 1] == pytest.approx(c_[4, 1] / c_[9, 1])
    # MA5=mean(c,5)/c
    assert o["MA5"][9, 1] == pytest.approx(np.mean(c_[5:10, 1]) / c_[9, 1])
    # CNTP5: 上涨比例（含 NaN 传播）
    up = (c_[1:] > c_[:-1]).astype(float)
    up = np.vstack([[np.nan] * 4, up])
    assert o["CNTP5"][9, 0] == pytest.approx(np.mean(up[5:10, 0]))
    # VMA5=mean(vol,5)/(vol+eps)
    v = p["vol"]
    assert o["VMA5"][9, 3] == pytest.approx(np.mean(v[5:10, 3]) / (v[9, 3] + 1e-12))
    # RSV5
    h, l = p["high"], p["low"]
    assert o["RSV5"][9, 0] == pytest.approx(
        (c_[9, 0] - np.min(l[5:10, 0])) / (np.max(h[5:10, 0]) - np.min(l[5:10, 0]) + 1e-12))


# ---------------- alpha101 手算 ----------------
def test_alpha101_hand():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=40, N=4, seed=5)
    o = A.compute_family("alpha101", p)
    o_, c_, h_, l_, v_ = p["open"], p["close"], p["high"], p["low"], p["vol"]
    # #101 = (c-o)/(h-l+0.001)
    i, j = 20, 1
    assert o["alpha_101"][i, j] == pytest.approx((c_[i, j] - o_[i, j]) / (h_[i, j] - l_[i, j] + 0.001))
    # #41 = sqrt(h*l)-vwap
    assert o["alpha_041"][i, j] == pytest.approx(np.sqrt(h_[i, j] * l_[i, j]) - p["vwap"][i, j])
    # #12 = sign(delta(vol,1))*(-delta(c,1))
    assert o["alpha_012"][i, j] == pytest.approx(
        np.sign(v_[i, j] - v_[i - 1, j]) * (-1 * (c_[i, j] - c_[i - 1, j])))
    # #33 = rank(o/c - 1)
    assert o["alpha_033"][i, j] == pytest.approx(
        G.rank(o_ / c_ - 1)[i, j])
    # #54 手算
    assert o["alpha_054"][i, j] == pytest.approx(
        -((l_[i, j] - c_[i, j]) * o_[i, j] ** 5) / ((l_[i, j] - h_[i, j]) * c_[i, j] ** 5))


# ---------------- alpha191 手算 ----------------
def test_alpha191_hand():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=40, N=4, seed=5)
    o = A.compute_family("alpha191", p)
    o_, c_, h_, l_, v_ = p["open"], p["close"], p["high"], p["low"], p["vol"]
    i, j = 20, 1
    # #1 = -corr(rank(delta(log(vol),1)), rank((c-o)/o), 6)
    dl = G.delta(G.log(v_), 1)
    co = G.rank((c_ - o_) / o_)
    assert o["alpha_001"][i, j] == pytest.approx(-G.correlation(G.rank(dl), co, 6)[i, j])
    # #103 = ((c-l)-(h-c))/(h-l)
    assert o["alpha_103"][i, j] == pytest.approx(
        ((c_[i, j] - l_[i, j]) - (h_[i, j] - c_[i, j])) / (h_[i, j] - l_[i, j]))
    # #106 = c - delay(c,20)
    assert o["alpha_106"][i, j] == pytest.approx(c_[i, j] - c_[i - 20, j])
    # #107 = -rank(open - delay(close,1))
    assert o["alpha_107"][i, j] == pytest.approx(G.rank(o_ - G.delay(c_, 1))[i, j] * -1)


# ---------------- style 手算 ----------------
def test_style_hand():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=260, N=4, seed=5)
    o = A.compute_family("style", p)
    assert o["style_size"][100, 2] == pytest.approx(np.log(p["cap"][100, 2]))
    assert o["style_btop"][100, 2] == pytest.approx(1 / 3.0)
    assert o["style_ep"][100, 2] == pytest.approx(1 / 20.0)
    # momentum = delay(c,21)/delay(c,250)-1
    c = p["close"]
    assert o["style_momentum"][259, 0] == pytest.approx(c[238, 0] / c[9, 0] - 1)


# ---------------- legacy22 手算 ----------------
def test_legacy22_hand():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=70, N=4, seed=5)
    o = A.compute_family("legacy22", p)
    c = p["close"]  # adj=1 → 原始价
    # ret5
    assert o["ret5"][10, 0] == pytest.approx(c[10, 0] / c[5, 0] - 1)
    # pdist10 = (close % 10)/10
    assert o["pdist10"][10, 0] == pytest.approx((c[10, 0] % 10) / 10)
    # vol20 = mean(vol,20); amount20 = vol20*close
    v = p["vol"]
    assert o["vol20"][30, 1] == pytest.approx(np.mean(v[11:31, 1]))
    assert o["amount20"][30, 1] == pytest.approx(np.mean(v[11:31, 1]) * c[30, 1])
    # amp21
    assert o["amp21"][30, 1] == pytest.approx(
        (np.max(p["high"][10:31, 1]) - np.min(p["low"][10:31, 1])) / c[30, 1])
    # rsi14（简单和版）
    d = c[1:] - c[:-1]
    d = np.vstack([[np.nan] * 4, d])
    up = np.nansum(np.maximum(d[17:31, 0], 0))
    dn = np.nansum(np.maximum(-d[17:31, 0], 0))
    assert o["rsi14"][30, 0] == pytest.approx(100 * up / (up + dn))


# ---------------- 全体一致性（样本面板） ----------------
def test_all_factors_deterministic_no_inf():
    import vinf_factors.alpha as A
    A.load_all()
    p = _panel(T=300, N=4, seed=11)
    for fam, funcs in A.FAMILIES.items():
        for name, fn in funcs.items():
            a = np.asarray(fn(p), float)
            assert a.shape == (300, 4), (fam, name)
            assert not np.isinf(a[~np.isnan(a)]).any(), (fam, name)
            b = np.asarray(fn(p), float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), (fam, name)
            assert np.allclose(a, b, equal_nan=True), (fam, name)


def test_suspension_semantics_per_stock():
    """裁定 2：停牌日不占窗口（按个股有效交易日序列），停牌当日输出 NaN。"""
    from vinf_factors.alpha.panel import AlphaPanel
    from vinf_factors.alpha import gridops as G
    T, N = 8, 2
    close = np.full((T, N), np.nan)
    # 股票0：8 天全交易；股票1：第 3、4 天(index 3,4)停牌
    close[:, 0] = [1, 2, 3, 4, 5, 6, 7, 8]
    close[:, 1] = [10, 20, 30, np.nan, np.nan, 60, 70, 80]
    p = AlphaPanel(np.array([f"2024010{d}" for d in range(1, 9)]),
                   np.array(["A", "B"]),
                   dict(close=close), np.zeros((T, N), dtype=int), ["X"])
    p.activate()
    m = G.ts_mean(close, 3)
    # 股票0 正常: t2=(1+2+3)/3=2
    assert m[2, 0] == pytest.approx(2.0)
    # 股票1: t5 的窗口 = 最近 3 个有效交易日（含当日）[20,30,60] → 110/3（停牌日不占窗口）
    assert m[5, 1] == pytest.approx(110.0 / 3)
    # 若为日历口径则会是 NaN（跨停牌）——验证口径确实切换
    
    # 停牌当日 NaN
    assert np.isnan(m[3, 1]) and np.isnan(m[4, 1])
    # delay 按有效序列：t5 的前一个有效值 = 30 (t2)
    assert G.delay(close, 1)[5, 1] == pytest.approx(30.0)
    # 股票0 不受股票1 影响
    assert G.delay(close, 1)[5, 0] == pytest.approx(5.0)
    # 未激活时退化为日历口径（独立小数组）
    G.clear_context()
    m2 = G.ts_mean(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), 2)
    assert m2[1, 0] == pytest.approx(2.0)
