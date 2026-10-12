# -*- coding: utf-8 -*-
"""D1a 设计期快照导出（合成数据）：
正常导出的清单、sha256、日期上限、股票范围；混进晚于 20231229 的行、2024 年才公告的财报、
未来静态字段（delist_date、当前名称、is_new 等），导出整体失败且不留半成品；分片与试点模式；S10 守卫。"""
import hashlib
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

from vinf.data import snapshot_export as X  # noqa: E402


CLEAN = ("0" * 40, False)


@pytest.fixture(scope="module", autouse=True)
def clean_tree():
    """D-D1-6：导出要求工作区干净。测试在开发中的工作区里也要能跑，这里把 git 状态固定成“干净”；
    拒绝导出的行为在 test_dirty_or_unknown_tree_refuses_export 里单独测。"""
    mp = pytest.MonkeyPatch()
    mp.setattr(X, "git_commit", lambda: CLEAN)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def world():
    base, truth = make_synth_base(T=300, N=60, seed=2)            # 20200102..20210224
    tables = make_synth_tables(base, seed=2, truth=truth)
    return base, tables


def _con(tables, extra=None):
    con = load_into(sqlite3.connect(":memory:"), tables)
    for sql, params in (extra or []):
        con.execute(sql, params)
    con.commit()
    return con


def _export(world, out, *, base=None, extra=None, **kw):
    b, tables = world
    con = _con(tables, extra)
    try:
        return X.export(con, str(out), loader=lambda c, f: base or b, **kw)
    finally:
        con.close()


@pytest.fixture(scope="module")
def snap(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("snap") / "s1"
    extra = [("INSERT INTO index_member_all (l1_code, ts_code, in_date, out_date, is_new) VALUES (?,?,?,?,?)",
              ("801010.SI", "000001.SZ", "20190104", "20240301", "N"))]   # 窗口之后才退出
    b = world[0]
    j0 = int(np.flatnonzero((b["board"] == 2) & b["traded"].any(axis=0))[0])
    code = str(b["codes"][j0]) + ".SZ"
    extra[0] = (extra[0][0], ("801010.SI", code, "20190104", "20240301", "N"))
    m = _export(world, out, extra=extra)
    return out, m, code


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_manifest_and_files(snap, world):
    out, m, _ = snap
    with open(out / "MANIFEST.json", encoding="utf-8") as fh:
        assert json.load(fh) == m
    assert m["end"] == X.END and m["family"] == X.FAMILY and not m["pilot"]
    assert X.manifest_date_max(m) <= X.END
    tables = {f["table"] for f in m["files"]}
    assert {"base_grids", "dividends", "codes", "trade_cal", "raw/daily", "raw/income",
            "raw/top10_holders", "raw/index_member_all", "raw/share_float"} <= tables
    for f in m["files"]:
        p = out / f["path"]
        assert _sha(p) == f["sha256"] and len(pd.read_parquet(p)) == f["rows"]
        assert f["bytes"] <= X.MAX_FILE_BYTES
        assert all(hi <= X.END for _, hi in f["date_ranges"].values())
    assert not os.path.exists(str(out) + ".partial")


def test_universe_main_board_traded_including_delisted(snap, world):
    out, m, _ = snap
    b = world[0]
    exp = sorted(str(c) for c, ok in zip(b["codes"], X.universe_mask(b)) if ok)
    assert m["universe"] == exp
    assert all(b["board"][list(b["codes"]).index(c)] == 2 for c in exp)
    delisted = [str(b["codes"][j]) for j in range(b["N"]) if b["delist"][:, j].any() and b["board"][j] == 2]
    assert set(delisted) & set(exp)                                 # 已退市的主板股票也在
    g = pd.read_parquet(out / "base_grids.parquet")
    assert set(g["ts_code"].str[:6]) <= set(exp)
    assert "dl_map" not in g.columns and not (set(g.columns) & X.FORBIDDEN_COLUMNS)


def test_static_future_fields_are_cut(snap):
    out, m, code = snap
    sw = pd.read_parquet(out / "raw" / "index_member_all.parquet")
    assert "is_new" not in sw.columns and "name" not in sw.columns and "l1_name" not in sw.columns
    row = sw[(sw["ts_code"] == code) & (sw["in_date"] == "20190104")]
    assert len(row) == 1 and pd.isna(row["out_date"].iloc[0])        # 窗口之后才退出 → 截至 END 仍在册
    for f in m["files"]:
        assert f["table"].split("/")[-1] not in X.FORBIDDEN_TABLES


def test_pre_window_rows_only_where_ruled(snap):
    out, _, _ = snap
    t10 = pd.read_parquet(out / "raw" / "top10_holders.parquet")
    pre = t10[t10["ann_date"] < X.START]
    assert len(pre) and pre["hold_ratio"].isna().all() and (pre["ann_date"] >= X.PRE_KEYS_FROM).all()
    inc = pd.read_parquet(out / "raw" / "income.parquet")
    a = inc["f_ann_date"].where(inc["f_ann_date"].notna() & (inc["f_ann_date"] != ""), inc["ann_date"])
    assert (a >= X.FIN_FLOOR).all() and (inc["ann_date"] <= X.END).all()
    for name in ("daily", "forecast", "moneyflow"):
        df = pd.read_parquet(out / "raw" / f"{name}.parquet")
        col = "trade_date" if "trade_date" in df.columns else "ann_date"
        assert (df[col] >= X.START).all()


def test_late_row_in_base_fails_and_leaves_nothing(world, tmp_path):
    b = dict(world[0])
    b["dates"] = list(b["dates"][:-1]) + ["20240102"]               # 混进一个封存段的交易日
    out = tmp_path / "bad"
    with pytest.raises(X.SnapshotError, match="封存线"):
        _export(world, out, base=b)
    assert not out.exists() and not os.path.exists(str(out) + ".partial")


def test_late_date_column_in_raw_table_fails(world, tmp_path):
    b = world[0]
    code = str(b["codes"][int(np.flatnonzero((b["board"] == 2) & b["traded"].any(axis=0))[0])]) + ".SZ"
    extra = [("INSERT INTO forecast (ts_code, ann_date, end_date, type, p_change_min, p_change_max) "
              "VALUES (?,?,?,?,?,?)", (code, "20201230", "20240331", "预增", 10, 20))]   # 报告期晚于封存线
    out = tmp_path / "bad2"
    with pytest.raises(X.SnapshotError, match="forecast.end_date"):
        _export(world, out, extra=extra)
    assert not out.exists() and not os.path.exists(str(out) + ".partial")


def test_annual_report_announced_in_2024_is_excluded(world, tmp_path):
    b = world[0]
    code = str(b["codes"][int(np.flatnonzero((b["board"] == 2) & b["traded"].any(axis=0))[0])]) + ".SZ"
    extra = [("INSERT INTO income (ts_code, ann_date, f_ann_date, end_date, report_type, n_income_attr_p, revenue)"
              " VALUES (?,?,?,?,?,?,?)", (code, "20210101", "20240420", "20231231", "1", 1.0, 2.0))]
    m = _export(world, tmp_path / "s2", extra=extra)
    inc = pd.read_parquet(tmp_path / "s2" / "raw" / "income.parquet")
    assert not ((inc["end_date"] == "20231231") & (inc["ts_code"] == code)).any()
    assert X.manifest_date_max(m) <= X.END


@pytest.mark.parametrize("key", ["delist_date", "list_date", "names"])
def test_unregistered_or_future_static_base_key_fails(world, tmp_path, key):
    b = dict(world[0])
    b[key] = np.array(["20250101"] * b["N"])                       # 未来静态字段混进 base
    out = tmp_path / f"bad_{key}"
    with pytest.raises(X.SnapshotError):
        _export(world, out, base=b)
    assert not out.exists() and not os.path.exists(str(out) + ".partial")


@pytest.mark.parametrize("col", sorted(X.FORBIDDEN_COLUMNS))
def test_forbidden_columns_rejected(col):
    df = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20200102"], col: ["x"]})
    with pytest.raises(X.SnapshotError, match="未来静态字段"):
        X.validate_frame("raw/daily", df)
    with pytest.raises(X.SnapshotError, match="禁止导出表"):
        X.validate_frame("raw/namechange", df.drop(columns=[col]))


def test_validate_frame_rules():
    ok = pd.DataFrame({"ts_code": ["000001.SZ"], "ann_date": ["20231229"], "end_date": ["20230930"]})
    assert X.validate_frame("raw/forecast", ok)["ann_date"] == ["20231229", "20231229"]
    for df, msg in ((ok.assign(ann_date="20240102"), "封存线"),
                    (ok.assign(ann_date="2023-12-29"), "YYYYMMDD"),
                    (ok.assign(ann_date="20191231"), "早于窗口")):
        with pytest.raises(X.SnapshotError, match=msg):
            X.validate_frame("raw/forecast", df)
    fin = pd.DataFrame({"ts_code": ["000001.SZ"], "ann_date": ["20161231"], "f_ann_date": ["20161231"],
                        "end_date": ["20160930"]})
    with pytest.raises(X.SnapshotError, match=X.FIN_FLOOR):
        X.validate_frame("raw/income", fin)
    t10 = pd.DataFrame({"ts_code": ["000001.SZ"], "ann_date": ["20180301"], "end_date": ["20171231"],
                        "hold_ratio": [12.0]})                        # 窗口前带数值 → 拒绝
    with pytest.raises(X.SnapshotError, match="top10_holders"):
        X.validate_frame("raw/top10_holders", t10)
    X.validate_frame("raw/top10_holders", t10.assign(hold_ratio=None))
    with pytest.raises(X.SnapshotError, match="股票范围"):
        X.validate_frame("raw/forecast", ok, universe=["600000"])


def test_sharding_and_pilot(world, tmp_path):
    m = _export(world, tmp_path / "shard", max_bytes=150_000)
    parts = [f for f in m["files"] if f["table"] == "base_grids"]
    assert len(parts) > 1 and all(f["bytes"] <= 150_000 for f in parts)
    assert sum(f["rows"] for f in parts) == len(pd.concat(pd.read_parquet(tmp_path / "shard" / f["path"])
                                                          for f in parts))
    p = _export(world, tmp_path / "pilot", pilot=True, pilot_bytes=100_000)
    assert p["pilot"] and [f["table"] for f in p["files"]] == ["base_grids"]
    assert 30_000 < p["files"][0]["bytes"] <= 200_000


def test_guard_and_no_overwrite(world, tmp_path):
    with pytest.raises(ValueError, match="family"):
        _export(world, tmp_path / "x", family="")
    _export(world, tmp_path / "once", pilot=True, pilot_bytes=50_000)
    with pytest.raises(FileExistsError):
        _export(world, tmp_path / "once", pilot=True, pilot_bytes=50_000)


@pytest.mark.parametrize("state", [("abc", True), (None, None), ("abc", None)])
def test_dirty_or_unknown_tree_refuses_export(world, tmp_path, monkeypatch, state):
    """D-D1-6：工作区有未提交改动、或取不到 commit / 状态 → 拒绝导出，不留任何目录。"""
    monkeypatch.setattr(X, "git_commit", lambda: state)
    out = tmp_path / "d"
    with pytest.raises(X.SnapshotError, match="未提交"):
        _export(world, out, pilot=True, pilot_bytes=50_000)
    assert not out.exists() and not (tmp_path / "d.partial").exists()


def test_manifest_records_clean_commit(snap):
    _, m, _ = snap
    assert m["commit"] == CLEAN[0] and m["dirty"] is False


def test_pre_window_float_share_rows(world, tmp_path):
    """D-R1b-8：窗口前公告、解禁日在窗口内的解禁，只导出公告日之前最近一个交易日的 daily_basic.float_share
    （最早 20170101，其他数值列为空）；PITGrids 在快照上算出的解禁比例与原库完全一致。"""
    from vinf.data import pit_grids as PG
    b, tables = world
    sf = tables["share_float"]
    pre = sf[sf["ann_date"] < X.START].iloc[0]
    code, ann = pre["ts_code"], pre["ann_date"]
    extra = [("INSERT INTO daily_basic (ts_code, trade_date, float_share, turnover_rate, pe_ttm) VALUES (?,?,?,?,?)",
              (code, d, v, 1.5, 20.0)) for d, v in (("20161230", 1.0), ("20170103", 2.0),
                                                     ("20180102", 3.0), (ann, 9.0))]   # 公告当天那行不能要
    extra.append(("INSERT INTO daily_basic (ts_code, trade_date, float_share) VALUES (?,?,?)",
                  (code, "20170105", None)))
    out = tmp_path / "f"
    m = _export(world, out, extra=extra)
    db = pd.read_parquet(out / "raw" / "daily_basic.parquet")
    p = db[db["trade_date"] < X.START]
    assert len(p) >= 1 and (p["trade_date"] >= X.FIN_FLOOR).all()
    assert p.drop(columns=["ts_code", "trade_date", "float_share"]).isna().all().all()
    mine = p[p["ts_code"] == code]
    assert mine["trade_date"].tolist() == ["20180102"] and float(mine["float_share"].iloc[0]) == 3.0
    raw = {f["table"].split("/", 1)[1]: pd.read_parquet(out / f["path"]) for f in m["files"]
           if f["table"].startswith("raw/")}
    with pytest.raises(X.SnapshotError, match="daily_basic"):
        X.validate_frame("raw/daily_basic", p.assign(turnover_rate=1.0))
    with pytest.raises(X.SnapshotError, match="daily_basic"):
        X.validate_frame("raw/daily_basic", p.assign(trade_date="20161230"))
    orig = _con(tables, extra)
    snapc = load_into(sqlite3.connect(":memory:"), raw)
    keep = np.flatnonzero(X.universe_mask(b))
    try:
        res = [PG.PITGrids(c, b["dates"], np.asarray(b["codes"])[keep], family="synthetic_test",
                           fin_history_start="20170102").float_events() for c in (orig, snapc)]
    finally:
        orig.close()
        snapc.close()
    a, s2 = (r.sort_values(["ts_code", "ann_date", "float_date"]).reset_index(drop=True) for r in res)
    np.testing.assert_array_equal(a["float_ratio"].to_numpy(float), s2["float_ratio"].to_numpy(float))
    assert (a["base_src"] == "pre_window").any()


def test_cli_pilot(world, tmp_path, capsys):
    import export_research_snapshot as E
    b, tables = world
    con = _con(tables)
    try:
        assert E.main(["--out", str(tmp_path / "cli"), "--pilot"], con=con, loader=lambda c, f: b) == 0
    finally:
        con.close()
    assert "pilot" in capsys.readouterr().out and (tmp_path / "cli" / "MANIFEST.json").exists()
