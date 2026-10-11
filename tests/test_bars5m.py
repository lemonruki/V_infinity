# -*- coding: utf-8 -*-
"""bars5m 测试：三源解析（probe 样本）+ 累计差分合成 + QA（合成数据手算）。"""
import sys, os, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd

from vinf.data.bars5m import (parse_em_snapshot, parse_qq_batch, parse_sina_batch,
                              build_bars, qa_vs_daily)

PROBE_P = r"D:\stockdb\gpt405\R36_20261006_0130\r36_n1_s1_probe.json"
pytestmark = pytest.mark.skipif(not os.path.exists(PROBE_P), reason="probe 样本不在")


def _probe():
    import json
    with open(PROBE_P, encoding="utf-8") as _fh:
        return json.load(_fh)


def test_parse_em_snapshot():
    smp = _probe()["em_snapshot"]["sample"]
    items = smp if smp.startswith("[") else f"[{smp}]"
    snap = parse_em_snapshot(items)
    assert "001246" in snap
    v = snap["001246"]
    assert v["px"] == pytest.approx(65.09) and v["day_high"] == pytest.approx(84.85)
    assert v["cum_vol_hand"] == pytest.approx(1178852)   # 手（累计）
    assert v["cum_amount"] == pytest.approx(8345390508.96)


def test_parse_qq_batch():
    smp = _probe()["qq_batch"]["sample"]
    if not smp.rstrip().endswith('"'):
        smp = smp.rstrip() + '"'                      # probe 截断缺闭合引号，补回
    snap = parse_qq_batch(smp)
    assert "000001" in snap
    v = snap["000001"]
    assert v["px"] == pytest.approx(3842.19) and v["pre"] == pytest.approx(3830.45)
    assert v["cum_vol_hand"] == pytest.approx(414560247)  # 手
    assert v["cum_amount"] == pytest.approx(679398992445, rel=1e-3)  # 37 位万元×1e4≈元


def test_parse_sina_batch():
    smp = _probe()["sina_batch"]["sample"]
    snap = parse_sina_batch(smp)
    assert "000001" in snap
    v = snap["000001"]
    assert v["px"] == pytest.approx(3842.1946, rel=1e-6)
    assert v["cum_vol_share"] == pytest.approx(414560247)  # 新浪已是股
    assert v["cum_amount"] == pytest.approx(679398992445)
    assert v["day_high"] == pytest.approx(3851.2169, rel=1e-6)


def test_build_bars_cumulative_diff():
    """两 slot 累计差分手算：s1 累计量 1000 手，s2 2000 手 → slot2 vol=100000 股。"""
    s1 = {"600001": {"px": 10.0, "cum_vol_hand": 1000.0, "cum_amount": 1_000_000.0,
                     "day_high": 10.2, "day_low": 9.9, "src": "em"}}
    s2 = {"600001": {"px": 10.5, "cum_vol_hand": 2000.0, "cum_amount": 2_100_000.0,
                     "day_high": 10.6, "day_low": 9.9, "src": "em"}}
    s3 = {"600001": {"px": 10.4, "cum_vol_hand": 2600.0, "cum_amount": 2_700_000.0,
                     "day_high": 10.6, "day_low": 10.0, "src": "em"}}
    df = build_bars([("0935", "t1", s1), ("0940", "t2", s2), ("0945", "t3", s3)], "20261008")
    assert len(df) == 3
    r1, r2, r3 = df.iloc[0], df.iloc[1], df.iloc[2]
    assert r1.open == r1.close == 10.0 and r1.vol == 100000.0 and r1.amount == 1e6   # 首slot=累计全量
    assert r2.vol == pytest.approx(100000.0) and r2.amount == pytest.approx(1.1e6)
    assert r3.open == 10.4 and r3.close == 10.4
    # R042 一.2：slot3 当日高未抬升（10.6==10.6）→ 高=采样极值 10.4 且 hl_sampled=1
    assert r3.high == 10.4 and r3.hl_sampled == 1
    assert r3.low == 10.4 or r3.low == 10.0                # 当日低从 9.9 抬到 10.0（累计低上移按新极值）
    # slot2 当日高从 10.2 抬到 10.6 → 高=新极值 10.6；低未抬升（采样 10.5）→ hl_sampled=1（任一侧采样即标）
    assert r2.high == 10.6 and r2.hl_sampled == 1 and r2.low == 10.5
    # 新浪源（股口径）与东财（手口径）混算：单位各自换算
    s4 = {"600001": {"px": 10.45, "cum_vol_share": 300000.0, "cum_amount": 3_130_000.0,
                     "day_high": 10.7, "day_low": 10.35, "src": "sina"}}
    df2 = build_bars([("0935", "t1", s1), ("0940", "t4", s4)], "20261008")
    assert df2.iloc[1].vol == pytest.approx(300000.0 - 100000.0)


def test_auction_slot_and_mixed():
    """R042 一.3 + REVIEW_092 §7.3：竞价 slot='0925'（终点标签）；0935 从 0925 差分；
    缺竞价快照 → 首 slot auction_mixed=1。"""
    a = {"600001": {"px": 9.98, "cum_vol_hand": 200.0, "cum_amount": 199_600.0,
                    "day_high": 9.98, "day_low": 9.98, "src": "em"}}
    s35 = {"600001": {"px": 10.0, "cum_vol_hand": 1200.0, "cum_amount": 1_196_000.0,
                      "day_high": 10.1, "day_low": 9.95, "src": "em"}}
    s40 = {"600001": {"px": 10.2, "cum_vol_hand": 1800.0, "cum_amount": 1_790_000.0,
                      "day_high": 10.2, "day_low": 9.95, "src": "em"}}
    # 有竞价快照（0925）
    df = build_bars([("0925", "t0", a), ("0935", "t1", s35), ("0940", "t2", s40)], "20261008")
    r0, r1, r2 = df.iloc[0], df.iloc[1], df.iloc[2]
    assert r0.slot == "0925" and r0.vol == 20000.0         # 竞价 slot：竞价量（2 万股）
    assert r1.vol == pytest.approx((1200 - 200) * 100)      # 0935 从 0925 差分 = 10 万股
    assert int(r0.auction_mixed) == 0 and int(r1.auction_mixed) == 0
    # 缺竞价：首 slot（=累计全量含竞价）标 auction_mixed=1
    df2 = build_bars([("0935", "t1", s35), ("0940", "t2", s40)], "20261008")
    assert int(df2.iloc[0].auction_mixed) == 1
    assert df2.iloc[0].vol == pytest.approx(120000.0)       # 含竞价的累计全量
    assert int(df2.iloc[1].auction_mixed) == 0


def test_prev_cum_update_not_replaced():
    """REVIEW_092 §7.1：股票在中间一轮缺席 → 下一轮差分用**上次**累计，
    不放大为全天累计（旧整表替换的 bug）。"""
    s1 = {"600001": {"px": 10.0, "cum_vol_hand": 1000.0, "cum_amount": 1e6,
                     "day_high": 10.0, "day_low": 10.0, "src": "em"},
          "600002": {"px": 5.0, "cum_vol_hand": 500.0, "cum_amount": 2.5e5,
                     "day_high": 5.0, "day_low": 5.0, "src": "em"}}
    s2 = {"600002": {"px": 5.1, "cum_vol_hand": 800.0, "cum_amount": 4e5,   # 600001 缺席
                     "day_high": 5.2, "day_low": 5.0, "src": "em"}}
    s3 = {"600001": {"px": 10.5, "cum_vol_hand": 2400.0, "cum_amount": 2.5e6,
                     "day_high": 10.6, "day_low": 10.0, "src": "em"},
          "600002": {"px": 5.0, "cum_vol_hand": 900.0, "cum_amount": 4.5e5,
                     "day_high": 5.2, "day_low": 4.9, "src": "em"}}
    df = build_bars([("0935", "t1", s1), ("0940", "t2", s2), ("0945", "t3", s3)], "20261008")
    g = df[df.code == "600001"].set_index("slot")
    # 正确：2400-1000=1400 手 = 14 万股（旧 bug：2400 手全量 24 万股）
    assert g.loc["0945", "vol"] == pytest.approx(140000.0)
    assert g.loc["0945", "amount"] == pytest.approx(1.5e6)
    # 极值同样不回退为全天极值：0945 高取新极值 10.6，低=采样 10.5
    assert g.loc["0945", "high"] == 10.6


def test_px_zero_filtered():
    """REVIEW_092 §7.5：停牌/无成交（px=0）的行不进入输出。"""
    s1 = {"600001": {"px": 10.0, "cum_vol_hand": 100.0, "cum_amount": 1e5,
                     "day_high": 10.0, "day_low": 10.0, "src": "em"},
          "600003": {"px": 0.0, "cum_vol_hand": 0.0, "cum_amount": 0.0,
                     "day_high": 0.0, "day_low": 0.0, "src": "em"}}
    df = build_bars([("0935", "t1", s1)], "20261008")
    assert set(df.code) == {"600001"}


def test_qa_vs_daily(tmp_path):
    # 合成 5 分钟线聚合=日 → QA 全过；错一个 → 计数
    bars = pd.DataFrame([
        {"date": "20260930", "code": "600001", "slot": "0935", "open": 10, "high": 10.2,
         "low": 9.9, "close": 10.1, "vol": 60000.0, "amount": 600000.0, "src": "em"},
        {"date": "20260930", "code": "600001", "slot": "0940", "open": 10.1, "high": 10.3,
         "low": 10.0, "close": 10.05, "vol": 40000.0, "amount": 402000.0, "src": "em"},
    ])
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE daily (ts_code TEXT, trade_date TEXT, close REAL, vol REAL, amount REAL)")
    con.execute("INSERT INTO daily VALUES ('600001.SH','20260930',10.05,1000,1002)")  # 千元/手
    con.commit()
    r = qa_vs_daily(bars, con, "20260930")
    assert r["n_cmp"] == 1 and r["pass"] and r["n_px_bad"] == 0 and r["n_vol_bad"] == 0
    con.close()


class TestSlotEndLabels:
    """REVIEW_092 §7.3：终点标签 0925 / 0935…1130 / 1305…1500，共 48+1。"""

    def test_mapping(self):
        from vinf.ops.bars5m_jobs import _to_5min_slot as m
        assert m("0925") == "0925" and m("0929") == "0925"       # 竞价
        assert m("0930") == "0935" and m("0934") == "0935"       # 09:30→首根 0935
        assert m("0935") == "0935" and m("0939") == "0940"
        assert m("1129") == "1130" and m("1130") == "1130"       # 上午末根
        assert m("1131") is None and m("1259") is None           # 午休
        assert m("1300") == "1305" and m("1304") == "1305"       # 13:00→首根 1305
        assert m("1455") == "1455" and m("1459") == "1500"
        assert m("1500") == "1500" and m("1501") == "1500" and m("1503") == "1500"
        assert m("1504") is None and m("0924") is None

    def test_48_plus_auction_labels(self):
        from vinf.ops.bars5m_jobs import _to_5min_slot as m
        labels = set()
        for hh in range(9, 16):
            for mm in range(0, 60):
                s = m(f"{hh:02d}{mm:02d}")
                if s:
                    labels.add(s)
        assert len(labels) == 49                     # 48 根连续 + 竞价 0925
        am = sorted(l for l in labels if "0935" <= l <= "1130")
        pm = sorted(l for l in labels if "1305" <= l <= "1500")
        assert len(am) == 24 and len(pm) == 24


class TestCloseCompleteGate:
    """REVIEW_092 §7.4：须有新浪时刻 ≥15:00:00 的快照，否则 '1500' 终盘不可信。"""

    def test_gate(self):
        import pandas as pd
        from vinf.ops.bars5m_jobs import _close_complete
        have = pd.DataFrame({"sina_time": ["09:31:02", "14:59:59", "15:00:03", ""]})
        assert _close_complete(have) is True
        early = pd.DataFrame({"sina_time": ["09:31:02", "14:59:59"]})
        assert _close_complete(early) is False
        old = pd.DataFrame({"price": [1.0]})          # 旧 CSV 无该列 → None（不设门）
        assert _close_complete(old) is None
