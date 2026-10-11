# -*- coding: utf-8 -*-
"""B1 plan/fill 单元测试（离线，不依赖真实因子仓/竞价数据）。"""
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.bt.planfill import _next_trade_date, fill_from_auction, LEDGER_DIR

# C0：本模块写死读 D:/stockdb/tushare_relay.db 的路径一律走合成临时库（tests/fake_relay.py）
pytestmark = pytest.mark.usefixtures("fake_relay")


# ---------- 辅助 ----------

def _make_plan(ledger_dir, account, date, targets, candidates=None, K=10):
    from vinf.bt.frozen import FrozenLedger
    led = FrozenLedger(account, root=ledger_dir,
                       board_permission={"main"})
    led.append_plan(date, [t["code"] for t in targets],
                    metadata={"score_version": "score_v2",
                              "candidates": [c["code"] for c in (candidates or [])],
                              "K": K})
    return led


def _make_auction_csv(path, quotes):
    """quotes = [{code, px, vol, suspended, limit_up}, ...]"""
    import csv
    cols = ["code", "name", "prev_close", "auction_px", "auction_vol", "auction_amt",
            "bid1_px", "bid1_vol", "ask1_px", "ask1_vol",
            "at_limit_up", "at_limit_down", "limit_up", "limit_down",
            "limit_src", "suspended", "is_holding", "ts"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for q in quotes:
            w.writerow({c: q.get(c, "0") for c in cols})


# ---------- 测试 ----------

class TestNextTradeDate:
    def test_friday_to_monday(self):
        assert _next_trade_date("20261009") == "20261012"    # 周五→周一

    def test_midweek(self):
        assert _next_trade_date("20261007") == "20261008"    # 周三→周四

    def test_saturday(self):
        # 输入是周六（非正常决策日，但函数应正确跳到周一）
        assert _next_trade_date("20261010") == "20261012"


class TestFillFromAuction:
    def test_basic_buy(self, tmp_path, monkeypatch):
        """正常买入：10 只全部可交易，全部成交。"""
        d = "20261009"
        from vinf.timeutil import now_cn
        from datetime import datetime
        monkeypatch.setattr("vinf.bt.frozen.now_cn",
                            lambda: datetime(2026, 10, 9, 8, 0, 0,
                                             tzinfo=now_cn().tzinfo))
        targets = [{"code": f"60000{i}", "rank": i + 1} for i in range(10)]
        _make_plan(str(tmp_path), "test_acc", d, targets)
        quotes = [{"code": f"60000{i}", "auction_px": "10.0", "auction_vol": "1000",
                   "at_limit_up": "0", "at_limit_down": "0", "suspended": "0"}
                  for i in range(10)]
        csv_p = str(tmp_path / "auction.csv")
        _make_auction_csv(csv_p, quotes)
        fills, stats = fill_from_auction("test_acc", d, csv_p, root=str(tmp_path))
        assert stats["n_bought"] == 10
        assert stats["n_skipped"] == 0
        assert all(f["action"] == "BUY" for f in fills)

    def test_limit_up_skip_and_substitute(self, tmp_path, monkeypatch):
        """一字涨停跳过 → 候补递补。"""
        d = "20261009"
        from vinf.timeutil import now_cn
        from datetime import datetime
        monkeypatch.setattr("vinf.bt.frozen.now_cn",
                            lambda: datetime(2026, 10, 9, 8, 0, 0,
                                             tzinfo=now_cn().tzinfo))
        targets = [{"code": "600001", "rank": 1}, {"code": "600002", "rank": 2}]
        candidates = [{"code": "600003", "rank": 3}]
        _make_plan(str(tmp_path), "test_acc2", d, targets, candidates, K=2)
        quotes = [
            {"code": "600001", "auction_px": "11.0", "auction_vol": "100",
             "at_limit_up": "1", "suspended": "0"},          # 涨停→跳过
            {"code": "600002", "auction_px": "10.0", "auction_vol": "1000",
             "at_limit_up": "0", "suspended": "0"},
            {"code": "600003", "auction_px": "8.0", "auction_vol": "2000",
             "at_limit_up": "0", "suspended": "0"},           # 候补→递补
        ]
        csv_p = str(tmp_path / "auction.csv")
        _make_auction_csv(csv_p, quotes)
        fills, stats = fill_from_auction("test_acc2", d, csv_p, root=str(tmp_path))
        assert stats["n_bought"] == 2
        assert stats["n_skipped"] == 1
        actions = {f["code"]: f["action"] for f in fills}
        assert actions["600001"] == "SKIP_LIMIT_UP"
        assert actions["600002"] == "BUY"
        assert actions["600003"] == "BUY"                     # 候补递补

    def test_suspended_skip(self, tmp_path, monkeypatch):
        """停牌跳过。"""
        d = "20261009"
        from vinf.timeutil import now_cn
        from datetime import datetime
        monkeypatch.setattr("vinf.bt.frozen.now_cn",
                            lambda: datetime(2026, 10, 9, 8, 0, 0,
                                             tzinfo=now_cn().tzinfo))
        targets = [{"code": "600001"}, {"code": "600002"}]
        _make_plan(str(tmp_path), "test_acc3", d, targets, K=2)
        quotes = [
            {"code": "600001", "auction_px": "0", "auction_vol": "0",
             "at_limit_up": "0", "suspended": "1"},
            {"code": "600002", "auction_px": "10.0", "auction_vol": "100",
             "at_limit_up": "0", "suspended": "0"},
        ]
        csv_p = str(tmp_path / "auction.csv")
        _make_auction_csv(csv_p, quotes)
        fills, stats = fill_from_auction("test_acc3", d, csv_p, root=str(tmp_path))
        assert stats["n_bought"] == 1
        assert stats["n_skipped"] == 1

    def test_substitute_cap_at_K(self, tmp_path, monkeypatch):
        """递补后仍 ≤ K（不超买）。"""
        d = "20261009"
        from vinf.timeutil import now_cn
        from datetime import datetime
        monkeypatch.setattr("vinf.bt.frozen.now_cn",
                            lambda: datetime(2026, 10, 9, 8, 0, 0,
                                             tzinfo=now_cn().tzinfo))
        targets = [{"code": f"60000{i}", "rank": i + 1} for i in range(5)]
        candidates = [{"code": f"6001{i:02d}", "rank": i + 6} for i in range(10)]
        _make_plan(str(tmp_path), "test_acc4", d, targets, candidates, K=5)
        quotes = [
            {"code": f"60000{i}", "auction_px": "11.0", "auction_vol": "100",
             "at_limit_up": "1", "suspended": "0"}            # 全部涨停
            for i in range(5)
        ] + [
            {"code": f"6001{i:02d}", "auction_px": "8.0", "auction_vol": "100",
             "at_limit_up": "0", "suspended": "0"}
            for i in range(10)
        ]
        csv_p = str(tmp_path / "auction.csv")
        _make_auction_csv(csv_p, quotes)
        fills, stats = fill_from_auction("test_acc4", d, csv_p, root=str(tmp_path))
        assert stats["n_bought"] == 5                         # 递补恰好填满 K
        assert stats["n_skipped"] == 5

    def test_no_plan(self, tmp_path, monkeypatch):
        fills, stats = fill_from_auction("nonexistent", "20261009",
                                         str(tmp_path / "x.csv"), root=str(tmp_path))
        assert fills is None and "error" in stats

    def test_no_auction_csv(self, tmp_path, monkeypatch):
        d = "20261009"
        from vinf.timeutil import now_cn
        from datetime import datetime
        monkeypatch.setattr("vinf.bt.frozen.now_cn",
                            lambda: datetime(2026, 10, 9, 8, 0, 0,
                                             tzinfo=now_cn().tzinfo))
        _make_plan(str(tmp_path), "test_acc5", d, [{"code": "600001"}], K=1)
        fills, stats = fill_from_auction("test_acc5", d,
                                         str(tmp_path / "missing.csv"), root=str(tmp_path))
        assert fills is None and stats.get("error") == "no_auction_csv"
