# -*- coding: utf-8 -*-
"""D1b 快照加载器（合成数据）：导出 → 加载，base 网格按位还原，PITGrids 在快照库上算出的网格与原库完全一致；
sha256 不符、文件缺失、日期越过封存线（无论清单是否同步改过）、试点快照，都拒绝加载；
research_run.py --data snapshot:<路径> 不改研究代码就能跑。"""
import json
import os
import shutil
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

from vinf.data import pit_grids as PG  # noqa: E402
from vinf.data import snapshot as S  # noqa: E402
from vinf.data import snapshot_export as X  # noqa: E402

FAMILY = "synthetic_test"


@pytest.fixture(scope="module", autouse=True)
def clean_tree():
    """导出要求工作区干净（D-D1-6）；这里把 git 状态固定成干净，拒绝导出的行为在 test_snapshot_export 里测。"""
    mp = pytest.MonkeyPatch()
    mp.setattr(X, "git_commit", lambda: ("0" * 40, False))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base, truth = make_synth_base(T=320, N=70, seed=5)
    tables = make_synth_tables(base, seed=5, truth=truth)
    out = tmp_path_factory.mktemp("snap") / "s"
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        X.export(con, str(out), loader=lambda c, f: base)
    finally:
        con.close()
    return base, tables, out


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_base_roundtrip_is_exact(world):
    base, _, out = world
    b = S.load_base(str(out), FAMILY)
    keep = np.flatnonzero(X.universe_mask(base))
    assert b["dates"] == list(base["dates"]) and list(b["codes"]) == [str(c) for c in base["codes"][keep]]
    for k in (*X.GRID_FLOAT, *X.GRID_BOOL, *X.GRID_UINT8):
        np.testing.assert_array_equal(b[k], np.asarray(base[k])[:, keep], err_msg=k)
        assert b[k].dtype == np.asarray(base[k]).dtype or k in X.GRID_FLOAT
    np.testing.assert_array_equal(b["board"], np.asarray(base["board"])[keep])
    kpos = {int(j): n for n, j in enumerate(keep)}
    exp = sorted(((kpos[j], t, c, bo, co) for j, t, c, bo, co in base["dividends"] if j in kpos),
                 key=lambda x: (x[1], x[0]))
    assert b["dividends"] == exp
    assert "dl_map" not in b and b["T"] == base["T"] and b["N"] == len(keep)


def test_pit_grids_on_snapshot_match_original_db(world):
    """PITGrids 在快照库上和在原库上（同一股票范围）算出的网格完全一致。"""
    base, tables, out = world
    b = S.load_base(str(out), FAMILY)
    orig = load_into(sqlite3.connect(":memory:"), tables)
    snap = S.connect(str(out))
    try:
        res = {}
        for name, con in (("orig", orig), ("snap", snap)):
            g = PG.PITGrids(con, b["dates"], b["codes"], family=FAMILY, fin_history_start="20170102")
            r = {}
            for part in (g.daily_basic(), g.moneyflow(), g.margin(("rzye", "rzmre")), g.top10(), g.fin_metrics(),
                         g.limit_touch(), g.limit_list(), g.industry(), g.info_event_grids(), g.unlock_ahead(),
                         g.daily_hl(), g.holder_number(), g.lhb(), g.survey(), g.repurchase(), g.block_trade(),
                         g.cyq(), g.pledge()):
                r.update(part)
            res[name] = r
    finally:
        orig.close()
        snap.close()
    assert len(res["orig"]) >= 30
    for k, v in res["orig"].items():
        np.testing.assert_array_equal(res["snap"][k], v, err_msg=k)


def test_tampered_file_is_rejected(world, tmp_path):
    _, _, out = world
    d = _copy(out, tmp_path / "t1")
    p = d / "raw" / "daily.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "close"] = "999.0"
    df.to_parquet(p, compression="zstd", index=False)
    with pytest.raises(S.SnapshotRejected, match="sha256"):
        S.verify(str(d))
    with pytest.raises(S.SnapshotRejected):
        S.load_base(str(d), FAMILY)


def test_late_date_rejected_even_if_manifest_is_rewritten(world, tmp_path):
    """混进晚于 20231229 的行并把清单的 sha256 也改成一致：重读复核仍然拒绝。"""
    _, _, out = world
    d = _copy(out, tmp_path / "t2")
    p = d / "raw" / "forecast.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "ann_date"] = "20240105"
    df.to_parquet(p, compression="zstd", index=False)
    m = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    for f in m["files"]:
        if f["path"] == "raw/forecast.parquet":
            f["sha256"] = S._sha256(str(p))
    (d / "MANIFEST.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(S.SnapshotRejected, match="封存线"):
        S.verify(str(d))
    m["files"][0]["date_ranges"] = {"trade_date": ["20200102", "20240102"]}     # 清单自己写着越线
    (d / "MANIFEST.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(S.SnapshotRejected, match="日期上限"):
        S.verify(str(d))


def test_missing_file_end_and_pilot_rejected(world, tmp_path):
    _, _, out = world
    d = _copy(out, tmp_path / "t3")
    os.remove(d / "raw" / "income.parquet")
    with pytest.raises(S.SnapshotRejected, match="缺少文件"):
        S.verify(str(d))
    d2 = _copy(out, tmp_path / "t4")
    m = json.loads((d2 / "MANIFEST.json").read_text(encoding="utf-8"))
    m["end"] = "20241231"
    (d2 / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(S.SnapshotRejected, match="终点"):
        S.verify(str(d2))
    m["end"], m["pilot"] = X.END, True
    (d2 / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(S.SnapshotRejected, match="试点"):
        S.verify(str(d2))
    assert S.verify(str(d2), allow_pilot=True)["pilot"]
    with pytest.raises(S.SnapshotRejected, match="MANIFEST"):
        S.verify(str(tmp_path))
    with pytest.raises(ValueError, match="family"):
        S.load_base(str(out), "")


def test_parse_source():
    assert S.parse_source("local") is None and S.parse_source(None) is None
    assert S.parse_source("snapshot:/x/y") == "/x/y"
    for bad in ("snapshot:", "s3://x", "/x/y"):
        with pytest.raises(ValueError):
            S.parse_source(bad)


def test_research_run_with_snapshot_source(tmp_path):
    """research_run.py --data snapshot:<路径>：研究代码不改，数据从快照来。"""
    import research_run as RR
    base, truth = make_synth_base(T=980, N=60, seed=6)                       # 20200102..20231004
    tables = make_synth_tables(base, seed=6, truth=truth)
    snap = tmp_path / "snap"
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        X.export(con, str(snap), loader=lambda c, f: base)
    finally:
        con.close()
    out = tmp_path / "run"
    rc = RR.main(["--family", FAMILY, "--start-order", "REVIEW_999", "--features", "rev_1,vol_20",
                  "--data", f"snapshot:{snap}", "--out", str(out)], trials_path=str(tmp_path / "t.jsonl"))
    assert rc in (0, 1) and (out / "REPORT.md").exists()
    rep = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert rep["window"][1] <= X.END and rep["family"] == FAMILY
    with pytest.raises(SystemExit, match="snapshot"):
        RR.main(["--family", FAMILY, "--start-order", "REVIEW_999", "--data", "s3://x"])


def test_period_labels_up_to_20231231_load_and_2024_rejected(world, tmp_path):
    """D-D1-9：期间标签（报告期）到 20231231 的快照可以加载；清单里期间标签写着 2024 年就拒绝。"""
    _, _, out = world
    m = S.verify(str(out))
    assert X.manifest_period_max(m) <= X.PERIOD_END and X.manifest_date_max(m) <= X.END
    d = _copy(out, tmp_path / "p1")
    mm = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    f = next(x for x in mm["files"] if x["table"] == "raw/forecast")
    f["date_ranges"]["end_date"] = ["20200331", "20240331"]
    (d / "MANIFEST.json").write_text(json.dumps(mm, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(S.SnapshotRejected, match="期间标签上限"):
        S.verify(str(d))
