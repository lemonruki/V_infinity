# -*- coding: utf-8 -*-
"""补充七第 3 条（审查方 10-18 15:50）：PIT 读取剔除“公告日早于报告期末”的源数据错误行（计数），以及解禁比例的
单位常数与上限（截断计数、分布记录）。只对今后的研究生效（不进 #27 的冻结检验）。合成数据，不需要本机库。"""
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_tables import write_db  # noqa: E402

from vinf.data import pit_grids as PG  # noqa: E402

FAMILY = "pit_period_filter_test"
DATES = ["20230103", "20230104", "20230428", "20230502", "20230831", "20230901", "20231215", "20231218"]


def _con(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _grids(tmp_path, tables, codes=("000001",), method="top10", **kw):
    p = write_db(tables, str(tmp_path / "t.db"))
    con = _con(p)
    try:
        g = PG.PITGrids(con, DATES, list(codes), family=FAMILY)
        out = getattr(g, method)(**kw)
    finally:
        con.close()
    return g, out


def _t10(rows):
    return pd.DataFrame([(c, a, e, "h", "1", r, "c", "x") for c, a, e, r in rows],
                        columns=["ts_code", "ann_date", "end_date", "holder_name", "hold_amount", "hold_ratio",
                                 "holder_type", "_pub"])


def test_top10_drops_rows_announced_before_their_period(tmp_path):
    rows = [("000001.SZ", "20230427", "20230331", "40"), ("000001.SZ", "20230427", "20230331", "10"),
            ("000001.SZ", "20231214", "20241130", "99")]                     # 报告期 20241130 却在 2023-12 公告：错误行
    g, out = _grids(tmp_path, {"top10_holders": _t10(rows)})
    assert g.period_drops["top10_holders"] == 1
    r = out["top10_ratio"][:, 0]
    assert np.isnan(r[:2]).all() and (r[2:] == 50).all()                   # 错误行不生效（否则 12-15 起变成 99）


def test_holder_number_drops_rows_announced_before_their_period(tmp_path):
    hn = pd.DataFrame([("000001.SZ", "20230427", "20230331", "1000", "x"),
                       ("000001.SZ", "20230830", "20230630", "1100", "x"),
                       ("000001.SZ", "20231214", "20240104", "5000", "x")],   # 报告期 20240104：错误行
                      columns=["ts_code", "ann_date", "end_date", "holder_num", "_pub"])
    g, out = _grids(tmp_path, {"stk_holdernumber": hn}, method="holder_number")
    assert g.period_drops["stk_holdernumber"] == 1
    c = out["holder_num_chg"][:, 0]
    assert abs(c[-1] - 0.1) < 1e-12                                          # 12-15 以后仍是 1100/1000 − 1


def test_financial_statements_use_actual_announcement(tmp_path):
    inc = pd.DataFrame([("000001.SZ", "20230428", "20230428", "20230331", "1", "5", "9", "x"),
                        ("000001.SZ", "20230830", "20230201", "20230630", "1", "7", "9", "x")],   # f_ann_date 早于报告期末
                       columns=["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p",
                                "revenue", "_pub"])
    g, ev = _grids(tmp_path, {"income": inc}, method="fin_events", table="income", fields=("n_income_attr_p",))
    assert g.period_drops["income"] == 1 and list(ev["end_date"]) == ["20230331"]


def test_forecast_is_not_filtered(tmp_path):
    """业绩预告可以早于报告期末公告：不在 PERIOD_TABLES 里，不剔除。"""
    assert "forecast" not in PG.PERIOD_TABLES
    fc = pd.DataFrame([("000001.SZ", "20231020", "20231231", "预增", "10", "30", "x")],
                      columns=["ts_code", "ann_date", "end_date", "type", "p_change_min", "p_change_max", "_pub"])
    g, ev = _grids(tmp_path, {"forecast": fc}, method="forecast_events")
    assert len(ev) == 1 and "forecast" not in g.period_drops


def test_clean_data_unchanged(tmp_path):
    rows = [("000001.SZ", "20230427", "20230331", "40"), ("000001.SZ", "20230830", "20230630", "45")]
    g, out = _grids(tmp_path, {"top10_holders": _t10(rows)})
    assert g.period_drops == {"top10_holders": 0}
    assert out["top10_ratio"][-1, 0] == 45 and out["top10_ratio_chg"][-1, 0] == 5


# ---------------- 解禁比例：单位常数与上限 ----------------

def _unlock_tables(float_share, rows=None):
    """float_share：股（补充二十一）。rows 给出时是多行 (float_share, holder_name, share_type)。"""
    db = pd.DataFrame([("000001.SZ", d, "1000", "x") for d in DATES], columns=["ts_code", "trade_date", "float_share", "_pub"])
    rows = rows or [(float_share, "holderA", "首发原股东限售股份")]
    sf = pd.DataFrame([("000001.SZ", "20231214", "20231220", str(fs), h, st, "x") for fs, h, st in rows],
                      columns=["ts_code", "ann_date", "float_date", "float_share", "holder_name", "share_type", "_pub"])
    return {"daily_basic": db, "share_float": sf}


def test_unlock_ratio_normal_and_stats(tmp_path):
    g, out = _grids(tmp_path, _unlock_tables(500_000), method="unlock_ahead")   # 50 万股（500000 股）/ 1000 万股 = 5%
    r = out["unlock_ahead_ratio"][:, 0]
    assert r[-1] == pytest.approx(5.0) and r[0] == 0
    s = g.unlock_stats
    assert s["rows"] == 1 and s["median"] == pytest.approx(5.0) and s["cells_capped"] == 0 and s["cap"] == PG.UNLOCK_RATIO_CAP
    assert s["rows_before_dedup"] == 1 and s["rows_after_dedup"] == 1 and s["dedup_dropped"] == 0


def test_unlock_ratio_capped_and_counted(tmp_path):
    g, out = _grids(tmp_path, _unlock_tables(236_000_000_000), method="unlock_ahead")   # 2.36e7 万股 / 1000 万股 = 2.36e6 %
    r = out["unlock_ahead_ratio"][:, 0]
    assert r.max() == PG.UNLOCK_RATIO_CAP and g.unlock_stats["cells_capped"] > 0
    assert g.unlock_stats["max"] == pytest.approx(2.36e6) and g.unlock_stats["rows_over_100"] == 1


def test_unlock_unit_constant(tmp_path):
    """补充二十一（Zcode 10-19 本机诊断：implied ÷ float_ratio 中位数 9905）：share_float.float_share 是“股”，
    FLOAT_SHARE_TO_WAN = 1e-4；23,600,000 股 / 1000 万股 = 236%（不被截断）。"""
    assert PG.FLOAT_SHARE_TO_WAN == 1e-4
    g, out = _grids(tmp_path, _unlock_tables(23_600_000), method="unlock_ahead")
    assert out["unlock_ahead_ratio"][-1, 0] == pytest.approx(236.0) and g.unlock_stats["cells_capped"] == 0


def test_unlock_dedup_exact_six_columns(tmp_path):
    """补充二十一：ts_code、ann_date、float_date、float_share、holder_name、share_type 完全相同的行只保留一条；
    有任何一列不同（持有人、股份类型、股数）的行都保留。去重前后的行数记在 unlock_stats。"""
    rows = [(500_000, "holderA", "首发原股东限售股份"),
            (500_000, "holderA", "首发原股东限售股份"),          # 完全相同 → 去掉
            (500_000, "holderA", "首发原股东限售股份"),          # 完全相同 → 去掉
            (500_000, "holderB", "首发原股东限售股份"),          # 持有人不同 → 保留
            (500_000, "holderA", "定增限售股份"),                # 股份类型不同 → 保留
            (300_000, "holderA", "首发原股东限售股份")]          # 股数不同 → 保留
    g, out = _grids(tmp_path, _unlock_tables(None, rows), method="unlock_ahead")
    s = g.unlock_stats
    assert s["rows_before_dedup"] == 6 and s["rows_after_dedup"] == 4 and s["dedup_dropped"] == 2
    assert s["dedup_key"] == list(PG.FLOAT_DEDUP_KEY) and len(PG.FLOAT_DEDUP_KEY) == 6
    assert out["unlock_ahead_ratio"][-1, 0] == pytest.approx(5 + 5 + 5 + 3)          # 4 行：5% + 5% + 5% + 3%
    sub = tmp_path / "nodup"
    sub.mkdir()
    g2, out2 = _grids(sub, _unlock_tables(None, rows[:1] + rows[3:]), method="unlock_ahead")
    assert out2["unlock_ahead_ratio"][-1, 0] == pytest.approx(out["unlock_ahead_ratio"][-1, 0])   # 与手工去重后一致


def test_unlock_refuses_without_dedup_columns(tmp_path):
    """本机表或快照里没有 holder_name / share_type：没法按裁定去重 → 报错（不静默按 4 列去重）。"""
    t = _unlock_tables(500_000)
    t["share_float"] = t["share_float"].drop(columns=["holder_name", "share_type"])
    with pytest.raises(KeyError, match="holder_name"):
        _grids(tmp_path, t, method="unlock_ahead")


def test_unlock_diag_detects_share_units(tmp_path, monkeypatch):
    """诊断脚本：单位常数正确（1e-4，补充二十一）时 implied ÷ 表内 float_ratio 的中位数 ≈ 1；常数退回旧的 1.0 时 ≈ 1e4
    （本机 10-19 诊断看到的就是这个，用来确认单位）。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import diag_unlock_ratio as D
    db = pd.DataFrame([(c, d, "1000", "5000", "x") for c in ("000001.SZ", "000002.SZ") for d in DATES],
                      columns=["ts_code", "trade_date", "float_share", "total_share", "_pub"])
    # 解禁 50 万股 = 500000 股；占总股本 50/5000 = 1%
    sf = pd.DataFrame([("000001.SZ", "20231214", "20231220", "500000", "1.0", "h1", "t", "x"),
                       ("000002.SZ", "20230830", "20230905", "500000", "1.0", "h1", "t", "x"),
                       ("000002.SZ", "20230830", "20230905", "500000", "1.0", "h1", "t", "x"),      # 完全重复 → 去掉
                       ("000002.SZ", "20230830", "20230905", "500000", "1.0", "h2", "t", "x")],     # 持有人不同 → 保留
                      columns=["ts_code", "ann_date", "float_date", "float_share", "float_ratio", "holder_name",
                               "share_type", "_pub"])
    p = write_db({"daily_basic": db, "share_float": sf}, str(tmp_path / "u.db"))
    con = _con(p)
    try:
        rep = D.main(["--family", FAMILY, "--out", str(tmp_path / "u.md")], con=con, dates=DATES,
                     codes=["000001", "000002"])
    finally:
        con.close()
    assert rep["unit_check"]["median_implied_over_table"] == pytest.approx(1.0)                  # 单位一致
    assert rep["dedup"]["rows_before_dedup"] == 4 and rep["dedup"]["rows_after_dedup"] == 3      # 补充二十一
    assert rep["duplicate_rows"] == 1 and rep["stats"]["rows_over_cap"] == 0                     # 单位改成 1e-4：5%，不再超上限
    assert "去重前 4 行" in (tmp_path / "u.md").read_text(encoding="utf-8")
    monkeypatch.setattr(PG, "FLOAT_SHARE_TO_WAN", 1.0)                                           # 旧常数：诊断能看出差 1e4 倍
    con = _con(p)
    try:
        old = D.main(["--family", FAMILY, "--out", str(tmp_path / "u_old.md")], con=con, dates=DATES,
                     codes=["000001", "000002"])
    finally:
        con.close()
    assert old["unit_check"]["median_implied_over_table"] == pytest.approx(1e4) and old["stats"]["rows_over_cap"] == 3
    md = (tmp_path / "u_old.md").read_text(encoding="utf-8")
    assert "1e+04" in md or "10000" in md
    with pytest.raises(PermissionError):
        D.diagnose(None, ["20231229", "20240102"], ["000001"], FAMILY)
    with pytest.raises(ValueError, match="family"):
        D.diagnose(None, DATES, ["000001"], "")
