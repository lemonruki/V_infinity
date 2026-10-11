# -*- coding: utf-8 -*-
"""指标手算样例测试。

固定小面板（conftest.panel2，A 段 6 根 / B 段 4 根），期望值为人工逐步算术
（算式写在注释里）；个别长窗口指标通过 cfg 覆盖成小窗口后手算验证同一公式。
未精确复现库口径的指标（emv/mass/asi，见 VALIDATION.md）只做实现稳定性测试。
"""
import numpy as np
import pandas as pd
import pytest
from vinf_factors.ta.ops import BarPanel
from vinf_factors.ta.indicators import compute_factors


@pytest.fixture
def ind(panel2):
    P, F = panel2
    outs = compute_factors(P, F, "bfq", None)
    return P, F, outs


@pytest.fixture
def ind_small(panel2):
    """小窗口 cfg 版本。"""
    P, F = panel2
    cfg = {"cci_n": 5, "psy_n": 3, "vr_n": 3, "brar_n": 3, "cr_n": 3,
           "mtm_n": 2, "roc_n": 2, "wr_n": 3, "wr1_n": 2, "taq_n": 3,
           "ktn_mid_n": 3, "ktn_atr_n": 3}
    outs = compute_factors(P, F, "bfq", cfg)
    return P, F, outs, cfg


def test_ma_columns(ind):
    P, F, o = ind
    # ma_bfq_3 手算见 test_ops.test_ma_hand
    assert o["ma_bfq_5"][4] == pytest.approx((10.2 + 10.5 + 10.6 + 10.4 + 10.8) / 5)
    assert np.isnan(o["ma_bfq_5"][3])


def test_ema_column(ind):
    P, F, o = ind
    # ema_5, α=1/3: y0=10.2, y1=10.3, y2=10.4, y3=10.4, y4=31.6/3, y5=(10.7+2y4)/3
    e = o["ema_bfq_5"]
    assert e[1] == pytest.approx(30.9 / 3)
    assert e[4] == pytest.approx(31.6 / 3)
    assert e[5] == pytest.approx((10.7 + 2 * (31.6 / 3)) / 3)
    # expma_12 与 ema 同公式
    assert np.allclose(o["expma_12_bfq"], P.ema(F["close"], 2.0 / 13.0), atol=1e-12)


def test_boll_identity_and_hand():
    # 手算 3 值样本的总体 std（ddof=0），并核 BOLL 结构 = MA ± 2*std0
    vals = np.array([10.2, 10.5, 10.6])
    mid = vals.mean()                       # 31.3/3
    var = ((vals - mid) ** 2).sum() / 3     # 0.0866667/3
    assert var == pytest.approx(0.0866666666666667 / 3)  # 0.0288889
    c = np.concatenate([vals, np.full(17, 10.5)])
    P = BarPanel(np.array(["F"] * 20))
    outs = compute_factors(P, {"open": c - 0.1, "high": c + 0.2, "low": c - 0.2, "close": c,
                               "vol": np.full(20, 100.), "amount": c * 100.}, "bfq", None)
    m = P.ma(c, 20); sd = P.std(c, 20, ddof=0)
    assert outs["boll_mid_bfq"][19] == pytest.approx(m[19])
    assert outs["boll_upper_bfq"][19] == pytest.approx(m[19] + 2 * sd[19])
    assert outs["boll_lower_bfq"][19] == pytest.approx(m[19] - 2 * sd[19])


def test_macd_identity(ind):
    P, F, o = ind
    assert np.allclose(o["macd_bfq"], 2 * (o["macd_dif_bfq"] - o["macd_dea_bfq"]), equal_nan=True)
    e12 = P.ema(F["close"], 2 / 13)
    e26 = P.ema(F["close"], 2 / 27)
    assert np.allclose(o["macd_dif_bfq"], e12 - e26, atol=1e-12)


def test_bias_hand(ind):
    P, F, o = ind
    # bias1(6): t5 = (c5 - MA6)/MA6*100, MA6=(10.2+10.5+10.6+10.4+10.8+10.7)/6
    ma6 = (10.2 + 10.5 + 10.6 + 10.4 + 10.8 + 10.7) / 6
    assert o["bias1_bfq"][5] == pytest.approx((10.7 - ma6) / ma6 * 100)


def test_wr_hand(ind_small):
    P, F, o, cfg = ind_small
    # wr(3): t2 = (hhv3-c)/(hhv3-llv3)*100 = (10.8-10.6)/(10.8-9.9)*100
    assert o["wr_bfq"][2] == pytest.approx(0.2 / 0.9 * 100)
    # wr1(2): t2 = (10.8-10.6)/(10.8-min(10.0,10.1))*100 = 0.2/0.8*100
    assert o["wr1_bfq"][2] == pytest.approx(0.2 / 0.8 * 100)


def test_atr_hand(ind_small):
    # TR(A)=[0.6,0.6,0.7,0.5,0.6,0.4]; ATR3(t2)=(0.6+0.6+0.7)/3
    # 注意 cfg 未参数化 atr=20 → 用 20 日窗口在 6 根面板上为 NaN，改验公式成分
    P, F, o, cfg = ind_small
    # 用 ops 直接算 ATR(3) 手算
    c = F["close"]; h = F["high"]; l = F["low"]
    c1 = P.ref(c, 1)
    tr = np.maximum(np.maximum(h - l, np.abs(h - c1)), np.abs(l - c1))
    # tr[0] 因 c1 无效而为 NaN（与库口径一致：首日只算 h-l 或视为无效）
    assert np.isnan(tr[0])
    assert tr[1] == pytest.approx(0.6) and tr[2] == pytest.approx(0.7) and tr[5] == pytest.approx(0.4)
    assert P.ma(tr, 3)[3] == pytest.approx((0.6 + 0.7 + 0.5) / 3)


def test_cci_hand():
    # CCI(n=5) 用 12 根的 C 面板手算（典型价 TYP=(H+L+C)/3）
    c = np.array([30.0, 30.5, 31.0, 30.8, 31.2, 31.5, 31.3, 31.0, 30.8, 31.1, 31.4, 31.6])
    h = np.array([30.2, 30.7, 31.2, 31.0, 31.4, 31.7, 31.5, 31.2, 31.0, 31.3, 31.6, 31.8])
    l = np.array([29.8, 30.3, 30.8, 30.6, 31.0, 31.3, 31.1, 30.8, 30.6, 30.9, 31.2, 31.4])
    o_ = np.array([29.9, 30.1, 30.6, 30.9, 31.1, 31.3, 31.4, 31.2, 30.9, 30.7, 31.0, 31.5])
    v = np.array([1000., 1100., 1200., 900., 1300., 1400., 1000., 800., 700., 900., 1000., 1100.])
    P = BarPanel(np.array(["C"] * 12))
    outs = compute_factors(P, {"open": o_, "high": h, "low": l, "close": c,
                               "vol": v, "amount": v * c}, "bfq", {"cci_n": 5})
    # typ=[30.0,30.5,31.0,30.8,31.2,...]; MA5(t4)=153.5/5=30.7; 同窗MAD=(0.7+0.2+0.3+0.1+0.5)/5=0.36
    # cci(t4)=(31.2-30.7)/(0.015*0.36)=0.5/0.0054=92.5926
    assert outs["cci_bfq"][4] == pytest.approx(0.5 / 0.0054, rel=1e-12)


def test_kdj_hand():
    # KDJ(9,3,1)：rsv 首个有效在 t=8
    c = np.array([30.0, 30.5, 31.0, 30.8, 31.2, 31.5, 31.3, 31.0, 30.8, 31.1, 31.4, 31.6])
    h = np.array([30.2, 30.7, 31.2, 31.0, 31.4, 31.7, 31.5, 31.2, 31.0, 31.3, 31.6, 31.8])
    l = np.array([29.8, 30.3, 30.8, 30.6, 31.0, 31.3, 31.1, 30.8, 30.6, 30.9, 31.2, 31.4])
    o_ = c - 0.1
    v = np.full(12, 1000.0)
    P = BarPanel(np.array(["C"] * 12))
    outs = compute_factors(P, {"open": o_, "high": h, "low": l, "close": c,
                               "vol": v, "amount": v * c}, "bfq", None)
    # t8: hhv=31.7, llv=29.8, rsv=(30.8-29.8)/1.9*100=52.631579; k8=d8=rsv
    rsv8 = (30.8 - 29.8) / (31.7 - 29.8) * 100
    assert outs["kdj_k_bfq"][8] == pytest.approx(rsv8)
    assert outs["kdj_d_bfq"][8] == pytest.approx(rsv8)
    # t9: rsv=(31.1-30.3)/(31.7-30.3)*100=57.142857
    rsv9 = (31.1 - 30.3) / (31.7 - 30.3) * 100
    k9 = (rsv9 + 2 * rsv8) / 3
    d9 = (k9 + 2 * rsv8) / 3
    assert outs["kdj_k_bfq"][9] == pytest.approx(k9)
    assert outs["kdj_d_bfq"][9] == pytest.approx(d9)
    assert outs["kdj_bfq"][9] == pytest.approx(3 * k9 - 2 * d9)


def test_rsi_hand():
    c = np.array([30.0, 30.5, 31.0, 30.8, 31.2, 31.5, 31.3, 31.0, 30.8, 31.1, 31.4, 31.6])
    P = BarPanel(np.array(["C"] * 12))
    outs = compute_factors(P, {"open": c - 0.1, "high": c + 0.2, "low": c - 0.2,
                               "close": c, "vol": np.full(12, 1000.),
                               "amount": c * 1000.}, "bfq", None)
    # 手算 RSI6（SMA(·,6,1)，α=1/6，首有效 t=1）：
    # up: .5,.5,0,.4,.3,0 → s=[.5,.5,2.5/6,.4138889,.3949074,.3290895]
    # dn: 0,0,.2,0,0,.2   → d=[0,0,.0333333,.0277778,.0231481,.0526235]
    # rsi(t6)=100*.3290895/(.3290895+.0526235)=86.2138
    assert outs["rsi_bfq_6"][6] == pytest.approx(86.2138, abs=2e-4)


def test_psy_vr_mtm_roc(ind_small):
    P, F, o, cfg = ind_small
    c = F["close"]; v = F["vol"]
    # PSY(3) t3: 涨2跌1 → 66.6667
    assert o["psy_bfq"][3] == pytest.approx(2 / 3 * 100)
    # VR(3) t3: av=200+150=350; dn(含平盘)=300 → 116.6667
    assert o["vr_bfq"][3] == pytest.approx(350 / 300 * 100)
    # MTM(2) t3 = c3-c1 = 10.4-10.5
    assert o["mtm_bfq"][3] == pytest.approx(-0.1)
    # ROC(2) t3 = (10.4-10.5)/10.5*100
    assert o["roc_bfq"][3] == pytest.approx(-0.1 / 10.5 * 100)


def test_obv_hand(ind_small):
    P, F, o, cfg = ind_small
    # 增量 [0,+200,+150,-300,+250,-180]/1e4
    exp = np.array([0, 200, 350, 50, 300, 120]) / 1e4
    assert np.allclose(o["obv_bfq"][:6], exp, atol=1e-12)
    assert o["obv_bfq"][6] == pytest.approx(0.0)  # B 段重新起算


def test_mfi_hand():
    # 15 根面板，h=c+0.2,l=c-0.2 → typ=c 恰好；vol 恒 1000 → mf=1000*c
    c = np.array([10.0, 10.3, 10.6, 10.4, 10.7, 10.5, 10.8, 10.6, 10.9, 10.7, 11.0, 10.8, 11.1, 10.9, 11.2])
    P = BarPanel(np.array(["G"] * 15))
    outs = compute_factors(P, {"open": c - 0.1, "high": c + 0.2, "low": c - 0.2, "close": c,
                               "vol": np.full(15, 1000.), "amount": c * 1000.}, "bfq", None)
    # 手算 t14（窗口 t1..t14，typ_t 与 typ_{t-1} 比较即 ch 符号）：
    # 涨日 c: 10.3,10.6,10.7,10.8,10.9,11.0,11.1,11.2 → Σ=86.6 → pmf=86600
    # 跌日 c: 10.4,10.5,10.6,10.7,10.8,10.9 → Σ=63.9 → nmf=63900
    assert outs["mfi_bfq"][14] == pytest.approx(100 * 86600 / (86600 + 63900), rel=1e-10)


def test_brar_cr_hand(ind_small):
    P, F, o, cfg = ind_small
    # AR(3) t2: Σmax(h-o,0)=0.5+0.4+0.4=1.3; Σmax(o-l,0)=0.1+0.2+0.3=0.6
    assert o["brar_ar_bfq"][2] == pytest.approx(1.3 / 0.6 * 100)
    # CR(3) t3: num=0.4+0.4333333+0.2=1.0333333; den=0.2+0.2666667+0.3=0.7666667
    assert o["cr_bfq"][3] == pytest.approx(1.0333333 / 0.7666667 * 100, rel=1e-6)


def test_taq_ktn_hand(ind_small):
    P, F, o, cfg = ind_small
    assert o["taq_up_bfq"][2] == pytest.approx(10.8)
    assert o["taq_down_bfq"][2] == pytest.approx(9.9)
    assert o["taq_mid_bfq"][2] == pytest.approx((10.8 + 9.9) / 2)
    # KTN: mid=EMA(typ,3) α=0.5: y0=10.2,y1=10.2833333,y2=10.3916667,y3=10.4125
    # ATR3 首个有效 t3 = (0.6+0.7+0.5)/3 = 0.6（tr[0]=NaN）
    assert o["ktn_mid_bfq"][3] == pytest.approx((10.4333333 + 10.3916667) / 2, rel=1e-6)
    assert o["ktn_upper_bfq"][3] == pytest.approx(10.4125 + 2 * 0.6, rel=1e-6)
    assert o["ktn_down_bfq"][3] == pytest.approx(10.4125 - 2 * 0.6, rel=1e-6)


def test_xsii_td12_hand(ind_small):
    P, F, o, cfg = ind_small
    c = F["close"]; h = F["high"]; l = F["low"]
    # 手算 x=(2c+h+l)/4: [10.2,10.4,10.525,10.425,10.7,10.475]; ma5(t4)=52.25/5=10.45
    ma5 = (10.2 + 10.4 + 10.525 + 10.425 + 10.7) / 5
    assert o["xsii_td1_bfq"][4] == pytest.approx(ma5 * 1.02)
    assert o["xsii_td2_bfq"][4] == pytest.approx(ma5 * 0.98)


def test_dmi_hand():
    # DMI(14)：15 根面板，t14 的 14 根窗口为 t1..t14（tr[0]=NaN）
    c = np.array([10.0, 10.3, 10.6, 10.4, 10.7, 10.5, 10.8, 10.6, 10.9, 10.7, 11.0, 10.8, 11.1, 10.9, 11.2])
    h = c + 0.2
    l = c - 0.2
    P = BarPanel(np.array(["E"] * 15))
    outs = compute_factors(P, {"open": c - 0.1, "high": h, "low": l, "close": c,
                               "vol": np.full(15, 1000.), "amount": c * 1000.}, "bfq", None)
    # 手算: ch(t1..t14)=+.3×8, −.2×6; h−l=0.4; |h−c1|=0.5(涨)/0.0; |l−c1|=0.1(涨)/0.4
    # TR(涨)=max(0.4,0.5,0.1)=0.5, TR(跌)=max(0.4,0.0,0.4)=0.4 → ΣTR=8*0.5+6*0.4=6.4
    # Σdmp=8*0.3=2.4; Σdmm=6*0.2=1.2
    assert outs["dmi_pdi_bfq"][14] == pytest.approx(2.4 / 6.4 * 100)
    assert outs["dmi_mdi_bfq"][14] == pytest.approx(1.2 / 6.4 * 100)


def test_unresolved_stable():
    """emv/mass/asi 当前实现（口径未精确复现库值）在固定输入下输出确定且有限。"""
    rng = np.random.default_rng(3)
    n = 60
    c = 30 + np.cumsum(rng.normal(0, 0.3, n))
    P = BarPanel(np.array(["H"] * n))
    outs = compute_factors(P, {"open": c - 0.1, "high": c + 0.25, "low": c - 0.25, "close": c,
                               "vol": 1000 + rng.integers(0, 500, n).astype(float),
                               "amount": c * 1000.}, "bfq", None)
    for col in ("emv_bfq", "maemv_bfq", "mass_bfq", "ma_mass_bfq", "asi_bfq", "asit_bfq"):
        arr = np.asarray(outs[col], float)
        assert np.all(np.isfinite(arr[40:])), col


def test_trix_trma_identity(ind):
    P, F, o = ind
    c = F["close"]
    a = 2.0 / 13.0
    e3 = P.ema(P.ema(P.ema(c, a), a), a)
    trix = (e3 - P.ref(e3, 1)) / P.ref(e3, 1) * 100
    assert np.allclose(o["trix_bfq"], trix, equal_nan=True)
    assert np.allclose(o["trma_bfq"], P.ma(trix, 20), equal_nan=True)


def test_dpo_dfma_psyma_mtmma_maroc_identity(ind):
    P, F, o = ind
    c = F["close"]
    assert np.allclose(o["dpo_bfq"], c - P.ref(P.ma(c, 20), 10), equal_nan=True)
    assert np.allclose(o["dfma_dif_bfq"], P.ma(c, 10) - P.ma(c, 50), equal_nan=True)
    psy = P.count(c > P.ref(c, 1), 12) / 12 * 100
    assert np.allclose(o["psyma_bfq"], P.ma(psy, 6), equal_nan=True)
    mtm = c - P.ref(c, 12)
    assert np.allclose(o["mtmma_bfq"], P.ma(mtm, 6), equal_nan=True)
    roc = (c - P.ref(c, 12)) / P.ref(c, 12) * 100
    assert np.allclose(o["maroc_bfq"], P.ma(roc, 6), equal_nan=True)


def test_basis_construction():
    from vinf_factors import data as D
    long_df = pd.DataFrame({
        "ts_code": ["A", "A", "A"],
        "trade_date": ["20240101", "20240102", "20240103"],
        "open": [10.0, 10.0, 10.0], "high": [11.0, 11.0, 11.0],
        "low": [9.0, 9.0, 9.0], "close": [10.0, 10.0, 10.0],
        "vol": [100.0, 100.0, 100.0], "amount": [1000.0, 1000.0, 1000.0],
        "adj_factor": [1.0, 1.0, 2.0],
    })
    qref = pd.Series([2.0], index=["A"])
    Fh = D.basis_fields(long_df, "hfq", qref)
    assert list(Fh["close"]) == [10.0, 10.0, 20.0]
    Fq = D.basis_fields(long_df, "qfq", qref)
    assert list(Fq["close"]) == [5.0, 5.0, 10.0]
    Fb = D.basis_fields(long_df, "bfq", qref)
    assert list(Fb["close"]) == [10.0, 10.0, 10.0]
