# -*- coding: utf-8 -*-
"""R1d：E4、E5 只写定义、不登记；E15 暂缓。定义函数在手算的小样本上给出预期值，且只用当天及以前的数据。"""
import numpy as np
import pytest

from vinf.alpha import cards as C
from vinf.alpha import defs_intraday as D
from vinf.alpha import registry as R


def test_status_and_not_registered():
    assert C.check_consistency(R.REGISTRY) == []
    assert C.CARDS["E4"].status == "definition_only" and C.CARDS["E5"].status == "definition_only"
    assert C.CARDS["E15"].status == "deferred" and not C.CARDS["E15"].features and not C.CARDS["E15"].events
    for cid in ("E4", "E5"):
        assert C.CARDS[cid].sign_prior == 0                      # 卡片：E4 没给方向，E5 事先设为 0
        for f in C.CARDS[cid].features:
            assert f not in R.REGISTRY and f not in R.ALLOWED_INPUTS
            assert hasattr(D, f)
    assert set(C.CARDS) == {f"E{k}" for k in range(1, 16)}       # 15 张卡都有登记（含状态）
    md = C.export_markdown()
    assert "definition_only" in md and "deferred" in md and "—（未登记）" in md


def _bars(T=8, N=2, B=D.BARS_PER_DAY):
    o = np.full((T, N, B), 10.0)
    b = {"bar_open": o.copy(), "bar_high": o * 1.01, "bar_low": o * 0.99, "bar_close": o.copy(),
         "bar_vol": np.full((T, N, B), 1000.0), "bar_amount": np.full((T, N, B), 10000.0)}
    return b


def test_e4_definitions_hand_computed():
    b = _bars()
    b["bar_close"][3, 0, -1] = 10.5                              # 最后一根 +5%
    b["bar_open"][3, 0, -D.TAIL_BARS] = 10.0
    assert D.e4_tail_strength(b)[3, 0] == pytest.approx(0.05)
    assert D.e4_close_auction(b)[3, 0] == pytest.approx(0.05)
    assert D.e4_vwap_dev(b)[3, 0] == pytest.approx(10.5 / 10.0 - 1)   # VWAP = 10000/1000 = 10
    assert D.e4_price_impact(b)[0, 0] == 0
    assert D.e4_price_impact(b)[3, 0] == pytest.approx(np.log(1.05) / 10000 * 1e8 / D.BARS_PER_DAY)
    b["bar_amount"][5, 1] = 0
    assert np.isnan(D.e4_price_impact(b)[5, 1])
    with pytest.raises(ValueError):
        D.e4_vwap_dev({"bar_close": np.ones((2, 2)), "bar_amount": np.ones((2, 2)), "bar_vol": np.ones((2, 2))})


def test_e5_probe_flag_and_causality():
    b = _bars(T=10)
    t, j = 7, 1
    b["bar_high"][t, j, 10] = 10.5                                # 日内高点 +5%
    b["bar_close"][t, j, -1] = 10.1                               # 从高点回落 3.8%
    b["bar_vol"][t, j] *= 1.5                                     # 小幅放量
    f = D.e5_probe_flag(b)
    assert f[t, j] == 1 and np.nansum(f) == 1 and np.isnan(f[:5]).all()
    b2 = {k: v.copy() for k, v in b.items()}
    for k in b2:
        b2[k][t + 1:] *= 3.0                                      # 改未来：当天的结果不变
    np.testing.assert_array_equal(D.e5_probe_flag(b2)[: t + 1], f[: t + 1])
    b["bar_vol"][t, j] *= 3                                       # 放量过大（4.5 倍）→ 不算试盘
    assert D.e5_probe_flag(b)[t, j] == 0
