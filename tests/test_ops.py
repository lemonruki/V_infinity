# -*- coding: utf-8 -*-
"""算子精确性测试：与 pandas 参考实现/手算对照。"""
import numpy as np
import pandas as pd
import pytest
from vinf_factors.ta.ops import BarPanel


def test_segments(panel2):
    P, F = panel2
    assert P.n == 10
    assert list(P.seg_starts) == [0, 6]
    assert list(P.seg_len) == [6, 4]
    assert list(P.pos) == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]


def test_ma_hand(panel2):
    # 手算（A 股，MA3）: t2=(10.2+10.5+10.6)/3, t3=(10.5+10.6+10.4)/3, t4=31.8/3, t5=31.9/3
    P, F = panel2
    got = P.ma(F["close"], 3)
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == pytest.approx(31.3 / 3)
    assert got[3] == pytest.approx(31.5 / 3)
    assert got[4] == pytest.approx(31.8 / 3)
    assert got[5] == pytest.approx(31.9 / 3)
    # B 段独立: t(B,2) = (20.2+20.4+20.3)/3
    assert np.isnan(got[6]) and np.isnan(got[7])
    assert got[8] == pytest.approx(60.9 / 3)
    assert got[9] == pytest.approx(61.1 / 3)


def test_ema_hand_and_vs_pandas(panel2):
    P, F = panel2
    got = P.ema(F["close"], 1.0 / 3.0)
    # 手算 A: y0=10.2; y1=(10.5+2*10.2)/3=10.3; y2=(10.6+2*10.3)/3=10.4; y3=10.4; y4=31.6/3; y5=...
    assert got[0] == pytest.approx(10.2)
    assert got[1] == pytest.approx(30.9 / 3)
    assert got[2] == pytest.approx(31.2 / 3)
    assert got[3] == pytest.approx(31.2 / 3)
    assert got[4] == pytest.approx(31.6 / 3)
    assert got[5] == pytest.approx((10.7 + 2 * (31.6 / 3)) / 3)
    # 与 pandas ewm 逐段对照（含 B 段重置）
    for st, ln in zip(P.seg_starts, P.seg_len):
        ref = pd.Series(F["close"][st:st + ln]).ewm(alpha=1 / 3, adjust=False).mean().to_numpy()
        assert np.allclose(got[st:st + ln], ref, atol=1e-12)


def test_ema_long_precision():
    # 长序列下分块实现不损失精度（此前 cumsum 法在此处崩溃的回归测试）
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=5000))
    P = BarPanel(np.array(["X"] * 5000))
    got = P.ema(x, 1.0 / 3.0)
    ref = pd.Series(x).ewm(alpha=1 / 3, adjust=False).mean().to_numpy()
    assert np.allclose(got, ref, rtol=0, atol=1e-10)


def test_sma_nm_hand(panel2):
    # SMA(X,3,1): y=(x+2y')/3，X=A 段 close
    P, F = panel2
    x = F["close"]
    got = P.sma_nm(x, 3, 1)
    y = [x[0]]
    for i in range(1, 6):
        y.append((x[i] + 2 * y[-1]) / 3)
    assert np.allclose(got[:6], y, atol=1e-12)
    assert got[6] == pytest.approx(F["close"][6])  # B 段重置


def test_hhv_llv_ref(panel2):
    P, F = panel2
    hh = P.hhv(F["high"], 2)
    assert hh[1] == pytest.approx(10.6)
    assert hh[2] == pytest.approx(10.8)
    assert hh[7] == pytest.approx(20.6)  # B 段窗口不含 A
    ll = P.llv(F["low"], 3)
    assert ll[2] == pytest.approx(9.9)
    assert ll[8] == pytest.approx(19.8)  # min(l[6..8])=min(19.8,19.9,20.0)
    r = P.ref(F["close"], 1)
    assert np.isnan(r[0]) and r[1] == pytest.approx(10.2)
    assert np.isnan(r[6]) and r[7] == pytest.approx(20.2)


def test_std_ddof(panel2):
    P, F = panel2
    s0 = P.std(F["close"], 3, ddof=0)
    # t2: values 10.2,10.5,10.6 mean=31.3/3; var=0.0866667/3; 手算
    var = ((10.2 - 31.3 / 3) ** 2 + (10.5 - 31.3 / 3) ** 2 + (10.6 - 31.3 / 3) ** 2) / 3
    assert s0[2] == pytest.approx(np.sqrt(var))
    s1 = P.std(F["close"], 3, ddof=1)
    assert s1[2] == pytest.approx(np.sqrt(var * 3 / 2))


def test_mad_same_hand():
    x = np.array([1.0, 2.0, 3.0, 10.0, 5.0])
    P = BarPanel(np.array(["Z"] * 5))
    got = P.mad_same(x, 3)
    # 手算 t2: win=[1,2,3] mean=2, MAD=(1+0+1)/3=2/3
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == pytest.approx(2 / 3)
    # t3: win=[2,3,10] mean=5, MAD=(3+2+5)/3=10/3
    assert got[3] == pytest.approx(10 / 3)
    # t4: win=[3,10,5] mean=6, MAD=(3+4+1)/3=8/3
    assert got[4] == pytest.approx(8 / 3)


def test_cumsum_segments(panel2):
    P, F = panel2
    got = P.cumsum(np.ones(P.n))
    assert list(got) == [1, 2, 3, 4, 5, 6, 1, 2, 3, 4]


def test_dma_hand():
    P = BarPanel(np.array(["D"] * 4))
    x = np.array([10.0, 11.0, 12.0, 9.0])
    a = np.array([0.0, 0.5, 0.25, 0.5])
    got = P.dma(x, a)
    # 手算: y0=10; y1=0.5*11+0.5*10=10.5; y2=0.25*12+0.75*10.5=10.875; y3=0.5*9+0.5*10.875=9.9375
    assert got[0] == pytest.approx(10.0)
    assert got[1] == pytest.approx(10.5)
    assert got[2] == pytest.approx(10.875)
    assert got[3] == pytest.approx(9.9375)
