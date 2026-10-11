# -*- coding: utf-8 -*-
"""R030-4 E0058/R3 测试：结构扫描手算、vr/回撤阈值边界、生命周期（回踩/回入）、
R3 代理后 1/3 截面、宽度 REGIME 阈值。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from vinf.strategies.e0058_pool import scan_code, market_regime_breadth, r3_fwd_candidates
from vinf.strategies.builtin import e0058_signal, r3_signal
from vinf.strategies.registry import SignalContext


def _case(vr_scale=0.4, extra=None, sig_close=10.4):
    """74 天 12.0 元/量100 → 第 75 天（信号日）收 sig_close、量 vr_scale×100。
    信号日 vr = mean(量[70..74])/mean(量[65..69]) = vr_scale。
    extra: 追加的后续天数 {c,h,v} 列表（回踩/回入用，量给 200 使其自身不构成结构）。"""
    n0 = 75
    closes = [12.0] * (n0 - 1) + [sig_close]
    highs = [12.0] * (n0 - 1) + [sig_close]
    vols = [100.0] * (n0 - 5) + [100.0 * vr_scale] * 5
    for v in (extra or []):
        closes.append(v["c"]); highs.append(v["h"]); vols.append(v["v"])
    n = len(closes)
    dates = [20260101 + i for i in range(n)]
    return {"code": "T0", "dates": dates, "closes": closes, "highs": highs, "vols": vols}


def test_structure_found_and_values():
    dd = _case(vr_scale=0.4)
    r = scan_code(dd, dd["dates"][-1])
    assert r is not None
    assert r["dd_pct"] == round((10.4 / 12.0 - 1) * 100, 1) == -13.3
    assert r["vr"] == 0.4
    assert r["signal_date"] == dd["dates"][-1]
    assert r["pulled"] is False and r["reclaimed_at"] is None   # C 层


def test_vr_threshold_edge():
    assert scan_code(_case(vr_scale=0.7), _case(vr_scale=0.7)["dates"][-1]) is None     # <0.7 才入
    assert scan_code(_case(vr_scale=0.69), _case(vr_scale=0.69)["dates"][-1]) is not None


def test_dd_threshold_edge():
    dd = _case(sig_close=10.6)                                        # 10.6/12-1 = -11.7% 不入
    assert scan_code(dd, dd["dates"][-1]) is None


def test_lifecycle_pulled_and_reclaimed():
    ref = 10.4
    below = ref * 0.98 - 0.05        # 跌破 98%
    above = ref * 0.98 + 0.05        # 收回 98% 上方
    extra = [{"c": below, "h": below, "v": 200.0}, {"c": above, "h": above, "v": 200.0}]
    dd = _case(vr_scale=0.4, extra=extra)
    r = scan_code(dd, dd["dates"][-1])
    assert r is not None and r["pulled"] is True
    assert r["reclaimed_at"] == dd["dates"][-1]                      # 当日回入 → A/D 层条件
    # 只回踩未回入 → B 层
    dd2 = _case(vr_scale=0.4, extra=[{"c": below, "h": below, "v": 200.0}])
    r2 = scan_code(dd2, dd2["dates"][-1])
    assert r2 is not None and r2["pulled"] is True and r2["reclaimed_at"] is None


def test_builtin_e0058_grid():
    below = 10.4 * 0.98 - 0.05
    above = 10.4 * 0.98 + 0.05
    dd = _case(vr_scale=0.4, extra=[{"c": below, "h": below, "v": 200.0},
                                    {"c": above, "h": above, "v": 200.0}])
    T = len(dd["closes"])
    close = np.full((T, 2), np.nan)
    high = np.full((T, 2), np.nan)
    vol = np.full((T, 2), np.nan)
    close[:, 0] = dd["closes"]; high[:, 0] = dd["highs"]; vol[:, 0] = dd["vols"]
    close[:, 1] = 12.0; high[:, 1] = 12.0; vol[:, 1] = 100.0          # 第二只无结构
    g = {"close": close, "high": high, "vol": vol,
         "dates": [str(d) for d in dd["dates"]]}
    ctx = SignalContext(date=str(dd["dates"][-1]), prices=g, codes=["T0", "T1"])
    res = e0058_signal(ctx)
    assert list(res.candidates.index) == ["T0"]
    assert res.candidates["T0"] == 13.3                                # −dd_pct


def test_r3_proxy_bottom_third():
    pairs = [("600001", 100.0), ("600002", 50.0), ("600003", 200.0),
             ("600004", 80.0), ("600005", 120.0), ("600006", 30.0)]
    # 排序 [30,50,80,100,120,200] cut=vs[2]=80 → ≤80: 600002/600004/600006，按输入序
    assert r3_fwd_candidates(pairs) == ["600002", "600004", "600006"]
    assert r3_fwd_candidates([("600001", 0.0)]) == []


def test_r3_signal_gate():
    ctx = SignalContext(date="20260930",
                        prices={"vol": np.ones((3, 2))}, codes=["600001", "600002"])
    ctx.conn = None                                                  # 无连接 → unknown
    res = r3_signal(ctx)
    assert len(res.candidates) == 0 and res.metadata.get("gate") == "unknown"


def test_breadth_regime_thresholds():
    def gen(ret, ndays=30, nstock=10):
        data = {}
        for k in range(nstock):
            c = [100.0]
            for _ in range(ndays - 1):
                c.append(c[-1] * (1 + ret))
            dates = [20260101 + i for i in range(ndays)]
            data[f"S{k}"] = {"dates": dates, "closes": c, "highs": c, "vols": [1.0] * ndays}
        return data, dates[-1]
    d_up, d0 = gen(0.005)
    assert market_regime_breadth(d_up, d0)[0] == "强势"                # m0≈0.005>0.001
    d_dn, d0 = gen(-0.005)
    assert market_regime_breadth(d_dn, d0)[0] == "恐慌"                # m0<-0.001 且 r5 和 -2.5%<-1.5%
    d_fl, d0 = gen(0.0002)
    assert market_regime_breadth(d_fl, d0)[0] == "震荡"                # |m0|<=0.001
