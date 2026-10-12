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


WARMUP_ENTRY = {"study": X.FAMILY, "purpose": X.WARMUP_PURPOSE, "range": [X.WARMUP_START, "20191231"],
                "status": "open", "max_uses": -1}


def _registry(root, entries):
    """临时的 unseal_registry（本机由 Zcode 按用户授权登记；测试不碰真实登记表）。"""
    import vinf.research.protocol as P
    mp = pytest.MonkeyPatch()
    os.makedirs(root, exist_ok=True)
    reg = os.path.join(root, "unseal_registry.json")
    with open(reg, "w", encoding="utf-8") as fh:
        json.dump({"entries": entries}, fh)
    mp.setattr(P, "RESEARCH_DIR", root)
    mp.setattr(P, "UNSEAL_REGISTRY", reg)
    mp.setattr(P, "UNSEAL_LOG_P", os.path.join(root, "unseal_log.jsonl"))
    return mp


@pytest.fixture(scope="module", autouse=True)
def warmup_registry(tmp_path_factory):
    """v2 预热段（20190102..20191231）落在 2016–2019 封存段里：登记 study=research_snapshot、
    purpose=pit_history 的条目后才能读（没有登记时导出失败，见 test_warmup_read_needs_registry_entry）。"""
    mp = _registry(str(tmp_path_factory.mktemp("research")), [dict(WARMUP_ENTRY)])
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
    extra = [("INSERT INTO express (ts_code, ann_date, end_date, yoy_net_profit) "
              "VALUES (?,?,?,?)", (code, "20201230", "20240331", 5.0))]   # 期间标签在 2024 年，且 express 没有登记剔除规则
    out = tmp_path / "bad2"
    with pytest.raises(X.SnapshotError, match="express.end_date"):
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


# ---------- 按表登记的剔除规则（top10_holders 报告期越线）与分批导出 ----------

def _in_code(b, k=0):
    j = int(np.flatnonzero((b["board"] == 2) & b["traded"].any(axis=0))[k])
    c = str(b["codes"][j])
    return c + (".SH" if c.startswith(("6", "9")) else ".SZ")


def _table(out, m, name):
    parts = [pd.read_parquet(out / f["path"]) for f in m["files"] if f["table"] == name]
    return pd.concat(parts, ignore_index=True)


def test_drop_rules_are_explicit_and_documented():
    assert set(X.DROP_RULES) == {"top10_holders", "forecast", "stk_holdernumber", "pledge_stat"}   # 只有登记过的表
    for t, r in X.DROP_RULES.items():
        assert t in X.TABLE_SPECS and r["column"] in X.TABLE_SPECS[t][0]
        assert r["rule"] and r["condition"] and len(r["reason"]) > 20
        assert r["above"] == X.date_limit(t, r["column"])            # 剔除线就是这一列的封存上限
    assert X.date_kind("pledge_stat", "end_date") == X.OBS and X.DROP_RULES["pledge_stat"]["above"] == X.END
    assert X.DROP_RULES["forecast"]["above"] == X.PERIOD_END == "20231231"


def test_top10_rows_with_end_date_after_seal_are_dropped_and_counted(world, tmp_path):
    """本机实测：002439.SZ 于 20231228 公告、end_date=20240104。这种行在查询阶段按登记的规则剔除，行数记进清单；
    validate_frame 本身不放宽（越线的行直接交给它仍然报错）。"""
    b = world[0]
    code = _in_code(b)
    late = [("INSERT INTO top10_holders (ts_code, ann_date, end_date, holder_name, hold_amount, hold_ratio) "
             "VALUES (?,?,?,?,?,?)", (code, "20201228", "20240104", f"H{i}", 1.0, 0.5)) for i in range(3)]
    late.append(("INSERT INTO top10_holders (ts_code, ann_date, end_date, holder_name, hold_amount, hold_ratio) "
                 "VALUES (?,?,?,?,?,?)", ("999999.SZ", "20201228", "20240104", "X", 1.0, 0.5)))   # 股票范围外
    out = tmp_path / "t10"
    m = _export(world, out, extra=late)
    t10 = _table(out, m, "raw/top10_holders")
    assert not (t10["end_date"] > X.END).any() and len(t10)
    d = m["dropped_rows"]
    assert d["top10_holders"] == {"rule": "period_after_2023", "condition": f"end_date > {X.PERIOD_END}",
                                  "reason": X.DROP_RULES["top10_holders"]["reason"], "rows": 3, "kept": len(t10)}
    assert X.manifest_date_max(m) <= X.END
    with pytest.raises(X.SnapshotError, match="top10_holders.end_date"):
        X.validate_frame("raw/top10_holders", pd.DataFrame({"ts_code": [code], "ann_date": ["20231228"],
                                                            "end_date": ["20240104"], "hold_ratio": [1.0]}))
    m0 = _export(world, tmp_path / "t10_clean")
    assert m0["dropped_rows"]["top10_holders"]["rows"] == 0                # 规则照样登记进清单，没有剔除就是 0


@pytest.mark.parametrize("table,sql,params", [
    ("express", "INSERT INTO express (ts_code, ann_date, end_date, yoy_net_profit) VALUES (?,?,?,?)",
     ("{c}", "20231228", "20240331", 5.0)),
    ("income", "INSERT INTO income (ts_code, ann_date, f_ann_date, end_date, report_type, n_income_attr_p, revenue)"
               " VALUES (?,?,?,?,?,?,?)", ("{c}", "20231228", "20231228", "20240331", "1", 1.0, 2.0)),
])
def test_unregistered_table_with_late_date_still_fails_whole_export(world, tmp_path, table, sql, params):
    """没有登记剔除规则的表出现越线日期：整体失败，不留任何目录（与 top10 的同一种越线行对照）。"""
    code = _in_code(world[0])
    out = tmp_path / f"bad_{table}"
    with pytest.raises(X.SnapshotError, match=f"{table}.end_date"):
        _export(world, out, extra=[(sql, tuple(code if p == "{c}" else p for p in params))])
    assert not out.exists() and not os.path.exists(str(out) + ".partial")


def test_chunked_export_equals_whole_table_export(world, tmp_path):
    """分批读取、分片写出（小批量）与整批的结果逐表相同；大表确实分了片，每片不超过批量。"""
    big = _export(world, tmp_path / "big", chunk_rows=10 ** 9, block_days=10 ** 6)
    small = _export(world, tmp_path / "small", chunk_rows=700, block_days=7)
    names = sorted({f["table"] for f in big["files"]})
    assert names == sorted({f["table"] for f in small["files"]})
    for n in names:
        a = _table(tmp_path / "big", big, n)
        c = _table(tmp_path / "small", small, n)
        key = list(a.columns)
        a = a.astype(str).sort_values(key).reset_index(drop=True)
        c = c.astype(str).sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, c, check_dtype=False, obj=n)
    for n in ("base_grids", "raw/daily", "raw/moneyflow"):
        parts = [f for f in small["files"] if f["table"] == n]
        assert len(parts) > 1 and all(f["rows"] <= 700 for f in parts), n
    assert big["dropped_rows"] == small["dropped_rows"]


class _CurSpy:
    def __init__(self, cur, log):
        self.cur, self.log = cur, log

    def fetchmany(self, n):
        self.log.append(("fetchmany", n))
        return self.cur.fetchmany(n)

    def fetchall(self):
        self.log.append(("fetchall", None))
        return self.cur.fetchall()

    def __getattr__(self, k):
        return getattr(self.cur, k)

    def __iter__(self):
        return iter(self.cur)


class _ConSpy:
    def __init__(self, con, log):
        self.con, self.log = con, log

    def execute(self, sql, params=()):
        self.log.append(("sql", sql))
        return _CurSpy(self.con.execute(sql, params), self.log)

    def __getattr__(self, k):
        return getattr(self.con, k)


def test_raw_tables_are_never_read_whole(world, tmp_path, monkeypatch):
    """内存：原始表只用游标 fetchmany 按批读取（每批 ≤ chunk_rows），不调用 fetchall，也不用 pd.read_sql_query 整表读。"""
    b, tables = world
    con = _con(tables)
    log = []

    def boom(*a, **k):
        raise AssertionError("不应整表读取（pd.read_sql_query）")
    monkeypatch.setattr(pd, "read_sql_query", boom)
    try:
        X.export(_ConSpy(con, log), str(tmp_path / "spy"), loader=lambda c, f: b, chunk_rows=500)
    finally:
        con.close()
    sizes = [n for k, n in log if k == "fetchmany"]
    assert sizes and max(sizes) <= 500
    assert not [k for k, _ in log if k == "fetchall"]


# ---------- 两类日期列：观测日期 ≤ 20231229，期间标签 ≤ 20231231（用户 2026-10-12 裁定） ----------

def test_every_date_column_is_classified_explicitly():
    """导出的每张表、每个日期列都在 DATE_KINDS 里显式登记；没登记的日期列按观测日期处理（从严）。"""
    for t, (cols, _) in X.TABLE_SPECS.items():
        for c in cols:
            if X.is_date_col(c):
                assert c in X.DATE_KINDS.get(t, {}), (t, c)
    assert X.date_kind("raw/forecast", "some_new_date") == X.OBS
    periods = {(t, c) for t, d in X.DATE_KINDS.items() for c, k in d.items() if k == X.PERIOD}
    assert periods == {("top10_holders", "end_date"), ("forecast", "end_date"), ("express", "end_date"),
                       ("stk_holdernumber", "end_date"), ("income", "end_date")}


def test_validate_frame_two_limits():
    ok = pd.DataFrame({"ts_code": ["000001.SZ"], "ann_date": ["20231228"], "end_date": ["20231231"]})
    assert X.validate_frame("raw/forecast", ok)["end_date"] == ["20231231", "20231231"]   # 年报期可以
    for df, msg in ((ok.assign(end_date="20240331"), "期间标签上限 20231231"),           # 2024 年的期间拒绝
                    (ok.assign(ann_date="20231231"), "观测日期上限 20231229"),           # 观测日期仍到 1229
                    (ok.assign(new_date="20231231"), "观测日期上限 20231229")):          # 没登记的列从严
        with pytest.raises(X.SnapshotError, match=msg):
            X.validate_frame("raw/forecast", df)
    with pytest.raises(X.SnapshotError, match="观测日期上限"):
        X.validate_frame("raw/pledge_stat", pd.DataFrame({"ts_code": ["000001.SZ"], "end_date": ["20231231"]}))


def test_annual_forecast_kept_2024_periods_dropped_and_counted(world, tmp_path):
    """2023 年年报期（20231231）的预告保留；2024 年期间标签的预告、户数、十大股东行按登记规则剔除并计入清单；
    pledge_stat 以 end_date 为观测日期，晚于 20231229 的剔除，保留行数写进清单。"""
    b = world[0]
    code = _in_code(b)
    extra = [
        ("INSERT INTO forecast (ts_code, ann_date, end_date, type, p_change_min, p_change_max) VALUES (?,?,?,?,?,?)",
         (code, "20231228", "20231231", "预增", 10, 20)),
        ("INSERT INTO forecast (ts_code, ann_date, end_date, type, p_change_min, p_change_max) VALUES (?,?,?,?,?,?)",
         (code, "20231228", "20240331", "预增", 10, 20)),
        ("INSERT INTO forecast (ts_code, ann_date, end_date, type, p_change_min, p_change_max) VALUES (?,?,?,?,?,?)",
         (code, "20231225", "20240630", "预减", -20, -10)),
        ("INSERT INTO stk_holdernumber (ts_code, ann_date, end_date, holder_num) VALUES (?,?,?,?)",
         (code, "20231228", "20240104", 1000)),
        ("INSERT INTO pledge_stat (ts_code, end_date, pledge_ratio) VALUES (?,?,?)", (code, "20231229", 1.0)),
        ("INSERT INTO pledge_stat (ts_code, end_date, pledge_ratio) VALUES (?,?,?)", (code, "20240105", 1.0)),
        ("INSERT INTO pledge_stat (ts_code, end_date, pledge_ratio) VALUES (?,?,?)", (code, "20240112", 1.0)),
    ]
    out = tmp_path / "periods"
    m = _export(world, out, extra=extra)
    fc = _table(out, m, "raw/forecast")
    assert ((fc["ts_code"] == code) & (fc["end_date"] == "20231231")).any()
    assert not (fc["end_date"] > X.PERIOD_END).any()
    d = m["dropped_rows"]
    assert d["forecast"]["rows"] == 2 and d["stk_holdernumber"]["rows"] == 1 and d["pledge_stat"]["rows"] == 2
    pl = _table(out, m, "raw/pledge_stat")
    assert d["pledge_stat"]["kept"] == len(pl) and (pl["end_date"] <= X.END).all()
    assert ((pl["ts_code"] == code) & (pl["end_date"] == "20231229")).any()
    assert X.manifest_date_max(m) <= X.END and X.manifest_period_max(m) == X.PERIOD_END


# ---------- --check-only：只扫描，不写文件 ----------

def _snapshot_dir_state(root):
    return sorted(str(p) for p in root.rglob("*"))


def test_check_only_reports_without_writing(world, tmp_path, monkeypatch):
    b, tables = world
    code = _in_code(b)
    extra = [("INSERT INTO forecast (ts_code, ann_date, end_date, type, p_change_min, p_change_max) "
              "VALUES (?,?,?,?,?,?)", (code, "20231228", "20240331", "预增", 10, 20)),
             ("INSERT INTO pledge_stat (ts_code, end_date, pledge_ratio) VALUES (?,?,?)", (code, "20240105", 1.0))]
    monkeypatch.chdir(tmp_path)
    before = _snapshot_dir_state(tmp_path)
    con = _con(tables, extra)
    con2 = _con(tables, extra + [("INSERT INTO express (ts_code, ann_date, end_date, yoy_net_profit) "
                                  "VALUES (?,?,?,?)", (code, "20231228", "20240331", 5.0))])
    try:
        rep = X.check_only(con, loader=lambda c, f: b)
        bad = X.check_only(con2, loader=lambda c, f: b)
    finally:
        con.close()
        con2.close()
    assert _snapshot_dir_state(tmp_path) == before                         # 一个文件都没写
    assert rep["ok"] and not bad["ok"]
    fc = rep["tables"]["forecast"]
    assert fc["dropped"] == 1 and fc["dates_before_drop"]["end_date"]["over"] == 1
    assert fc["dates_after_drop"]["end_date"]["over"] == 0 and fc["dates_before_drop"]["end_date"]["max"] == "20240331"
    assert rep["tables"]["pledge_stat"]["dropped"] == 1
    ex = bad["tables"]["express"]
    assert ex["dates_after_drop"]["end_date"]["over"] == 1 and any("express.end_date" in e for e in ex["errors"])
    m = _export(world, tmp_path / "cmp", extra=extra)                     # 扫描的剔除数与真正导出一致
    for t, x in m["dropped_rows"].items():
        assert rep["tables"][t]["dropped"] == x["rows"] and rep["tables"][t]["kept"] == x["kept"], t
    txt = X.format_check(bad)
    assert "express" in txt and "不能导出" in txt and "不写任何文件" in txt


def test_cli_check_only(world, tmp_path, capsys, monkeypatch):
    import export_research_snapshot as E
    b, tables = world
    monkeypatch.chdir(tmp_path)
    before = _snapshot_dir_state(tmp_path)          # conftest 的 autouse 夹具会先建 ops/status，不算本命令写的
    con = _con(tables)
    try:
        assert E.main(["--check-only"], con=con, loader=lambda c, f: b) == 0
    finally:
        con.close()
    out = capsys.readouterr().out
    assert "可以导出" in out and "| forecast | end_date | period | 20231231 |" in out
    assert _snapshot_dir_state(tmp_path) == before


# ---------- 财报下限按实际公告日（D-D1-10） ----------

def _inc(ann, f_ann, end="20161231"):
    return pd.DataFrame({"ts_code": ["000001.SZ"], "ann_date": [ann], "f_ann_date": [f_ann], "end_date": [end],
                         "report_type": ["1"], "n_income_attr_p": [1.0], "revenue": [2.0]})


def test_fin_floor_uses_actual_announcement_date():
    """ann_date 早于 20170101 但实际公告日 f_ann_date 在 2017 年以后：放行；f_ann_date 为空或也早于 20170101：拦。"""
    assert X.validate_frame("raw/income", _inc("20150129", "20170420"))["ann_date"] == ["20150129", "20150129"]
    with pytest.raises(X.SnapshotError, match="实际公告日"):
        X.validate_frame("raw/income", _inc("20150129", None))
    with pytest.raises(X.SnapshotError, match="实际公告日"):
        X.validate_frame("raw/income", _inc("20150129", ""))
    with pytest.raises(X.SnapshotError, match="实际公告日"):
        X.validate_frame("raw/income", _inc("20161230", "20161230"))
    with pytest.raises(X.SnapshotError, match="实际公告日"):
        X.validate_frame("raw/income", _inc("20170105", "20161230"))
    with pytest.raises(X.SnapshotError, match="观测日期上限"):                  # 上限不变：两列都 ≤ 20231229
        X.validate_frame("raw/income", _inc("20240105", "20231228", "20230930"))


def _fin_extra(code):
    q = ("INSERT INTO income (ts_code, ann_date, f_ann_date, end_date, report_type, n_income_attr_p, revenue) "
         "VALUES (?,?,?,?,?,?,?)")
    return [(q, (code, a, f, e, "1", v, v * 2)) for a, f, e, v in (
        ("20150129", "20170420", "20161231", 1.0),     # ann_date 早于 2017，实际公告日 2017-04-20：首次公告
        ("20170825", "20170825", "20161231", 1.1),     # 同一报告期的更正
        ("20161028", "20161028", "20160930", 2.0),     # 实际公告日早于 2017：本机不读、快照不导出
        ("20170301", "20170301", "20160930", 2.1),     # 它的更正：本机与快照都当首次公告
        ("20170815", "20170815", "20170630", 3.0),     # 2017 年的首次公告（窗口从 2021 起时落在“窗口前”）
        ("20180301", "20180301", "20170630", 3.1),
        ("20150130", None, "20151231", 4.0),          # 实际公告日早于 2017：两边都不读
    )]


def test_fin_early_ann_stats_in_manifest_and_check_only(world, tmp_path):
    b, tables = world
    code = _in_code(b)
    extra = _fin_extra(code)
    out = tmp_path / "fin"
    m = _export(world, out, extra=extra)
    inc = _table(out, m, "raw/income")
    row = inc[(inc["ts_code"] == code) & (inc["ann_date"] == "20150129")]
    assert len(row) == 1 and row["f_ann_date"].iloc[0] == "20170420"
    assert not ((inc["ts_code"] == code) & (inc["ann_date"].isin(["20161028", "20150130"]))).any()
    st = m["fin_early_ann"]["income"]
    assert st["rows_ann_before_floor"] >= 1 and st["f_ann_date_min"] <= "20170420" <= st["f_ann_date_max"]
    assert st["end_date_min"] <= "20161231" <= st["end_date_max"]
    assert m["fin_early_ann"]["balancesheet"] is None and m["fin_early_ann"]["cashflow"] is None   # 合成库没有
    con = _con(tables, extra)
    try:
        rep = X.check_only(con, loader=lambda c, f: b)
    finally:
        con.close()
    assert rep["fin_early_ann"] == m["fin_early_ann"]
    assert "D-D1-10" in X.format_check(rep)


@pytest.mark.parametrize("win_from,fin_start", [("20200102", "20170102"), ("20210104", "20180104")])
def test_is_first_on_snapshot_matches_local_db(world, tmp_path, win_from, fin_start):
    """fin_events 的 is_first（是否首次公告）要查窗口前的同期公告键（_prior_keys）。快照上算出的结果与本机库完全一致：
    快照导出了实际公告日 ≥ 20170101 的全部财报行，而本机 _prior_keys 的下界也不早于 20170101。"""
    from vinf.data import pit_grids as PG
    b, tables = world
    code = _in_code(b)
    extra = _fin_extra(code)
    out = tmp_path / f"isfirst_{win_from}"
    m = _export(world, out, extra=extra)
    raw = {f["table"].split("/", 1)[1]: pd.read_parquet(out / f["path"]) for f in m["files"]
           if f["table"].startswith("raw/")}
    raw = {k: pd.concat([v for kk, v in raw.items() if kk == k], ignore_index=True) for k in raw}
    dates = [d for d in b["dates"] if d >= win_from]
    keep = np.flatnonzero(X.universe_mask(b))
    codes = np.asarray(b["codes"])[keep]
    res = []
    for con in (_con(tables, extra), load_into(sqlite3.connect(":memory:"), raw)):
        try:
            g = PG.PITGrids(con, dates, codes, family="synthetic_test", fin_history_start=fin_start)
            ev = g.fin_events("income", ("n_income_attr_p",))
        finally:
            con.close()
        res.append(ev[["j", "end_date", "ann", "is_first", "n_income_attr_p"]].astype(str)
                   .sort_values(["j", "end_date", "ann", "n_income_attr_p"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(res[0], res[1])
    mine = res[0][res[0]["j"] == str(int(np.flatnonzero(codes == code[:6])[0]))]
    got = {(e, a): f for e, a, f in zip(mine["end_date"], mine["ann"], mine["is_first"])}
    if win_from == "20200102":                     # fin_start 20170102：2017 年的公告都在读取范围内
        assert got[("20161231", "20170420")] == "True" and got[("20161231", "20170825")] == "False"
        assert got[("20160930", "20170301")] == "True" and got[("20170630", "20170815")] == "True"
    else:                                          # fin_start 20180104：20170815 只作为窗口前的同期公告键
        assert ("20170630", "20170815") not in got and got[("20170630", "20180301")] == "False"
