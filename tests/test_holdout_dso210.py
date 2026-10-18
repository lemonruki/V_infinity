# -*- coding: utf-8 -*-
"""D-SO2-10：一致性核对没通过时的诊断脚本（差异明细）、影响评估脚本（2022–23 年持仓重合度与年化差）、
封存段检验在核对没通过时的放行条件（合成数据；不读任何本机数据）。"""
import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import holdout as HO  # noqa: E402
from vinf.alpha import holdout_data as HD  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="module")
def base():
    """按快照规则过滤后的合成数据，截到 20231229（两边“相同”的起点）。"""
    b, _ = make_base(T=1060, N=200, seed=73, ext=False)
    d = b["dates"]
    k = sum(1 for x in d if x <= "20231229")
    b = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v)
         for key, v in b.items()}
    b["dates"], b["T"] = list(d[:k]), k
    b["board"] = np.full(b["N"], 2)
    out, _ = HD.restrict_universe(b)
    return out


@pytest.fixture(scope="module")
def spec(base):
    import test_holdout_data as THD
    HO.load_all()
    return THD._features(HO.load_spec(), base, n_lib=3)


def _write_spec(tmp_path, sp):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(sp, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(p), HO.file_sha256(str(p))


FP = {t: {"rows": 10, "max_rowid": 10, "max_ann_date": "20261009"} for t in HO.FINGERPRINT_TABLES}


def _fp():
    return copy.deepcopy(FP)


# ---------------- (b) 差异明细 ----------------

def test_diff_detail_counts_months_and_top(base):
    import holdout_diff_detail as D
    a = base["chfq"]
    b = a.copy()
    T = base["T"]
    pts = [(T - 5, 3, 0.5), (T - 40, 7, 2.0), (100, 3, 0.01)]
    for t, j, dv in pts:
        b[t, j] += dv
    b[50, 9] = np.nan if np.isfinite(a[50, 9]) else 1.0                      # 一个缺失位置不同
    r = D.diff_detail(a, b, base["dates"], base["codes"])
    assert r["n_value_diff"] == 3 and r["n_nan_mismatch"] == 1 and r["n_diff"] == 4
    assert abs(r["share"] - 4 / a.size) < 1e-15 and r["n_codes"] == 3
    assert [(x["date"], x["code"]) for x in r["top"]] == [(str(base["dates"][t]), str(base["codes"][j]))
                                                         for t, j, _ in sorted(pts, key=lambda p: -p[2])]
    assert abs(r["top"][0]["abs_diff"] - 2.0) < 1e-9 and r["top"][0]["local"] == float(a[T - 40, 7])
    assert r["max_abs_diff"] == r["top"][0]["abs_diff"]
    assert sum(r["by_month"].values()) == 4 and r["by_month"][str(base["dates"][T - 5])[:6]] >= 1
    assert r["top_codes"][0] == {"code": str(base["codes"][3]), "n_diff": 2}
    assert len(r["nan_examples"]) == 1
    assert D.diff_detail(a, a.copy(), base["dates"], base["codes"]) is None
    assert D.diff_detail(a, a + 1e-12, base["dates"], base["codes"]) is None          # 容差以内


def test_diff_detail_script(tmp_path, base, spec):
    import holdout_diff_detail as D
    sp, sha = _write_spec(tmp_path, spec)
    snap = dict(base)
    snap["chfq"] = base["chfq"].copy()
    snap["chfq"][-30:, 5] *= 1.01
    fams = []

    def ld(x):
        def f(family):
            fams.append(family)
            return copy.deepcopy(x)
        return f
    out = tmp_path / "d.md"
    rc = D.main(["--snapshot", "/x", "--out", str(out)], local_loader=ld(base), snap_loader=ld(snap), spec_path=sp,
                spec_sha=sha)
    rep = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    md = out.read_text(encoding="utf-8")
    assert rc == 0 and fams == [D.FAMILY, D.FAMILY] and rep["spec_sha256"] == sha and rep["end"] == "20231229"
    assert set(rep["grids"]) == {"chfq"} and rep["grids"]["chfq"]["n_value_diff"] == 30
    assert "mom_20" in rep["features"] and rep["features"]["mom_20"]["n_diff"] > 0
    assert len(rep["features"]) + len(rep["features_same"]) == len(spec["features"])
    assert "chfq" in md and "mom_20" in md and "由审查方裁定" in md and "显著" not in md
    rc = D.main(["--snapshot", "/x", "--out", str(tmp_path / "e.md"), "--features", "mom_20"],
                local_loader=ld(base), snap_loader=ld(snap), spec_path=sp, spec_sha=sha)
    rep = json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))
    assert rc == 0 and list(rep["features"]) == ["mom_20"] and rep["features_same"] == []
    with pytest.raises(ValueError, match="没有这些特征"):
        D.main(["--snapshot", "/x", "--out", str(tmp_path / "f.md"), "--features", "nope"],
               local_loader=ld(base), snap_loader=ld(snap), spec_path=sp, spec_sha=sha)


def test_diff_detail_refuses_late_dates_and_other_codes(base, spec):
    import holdout_diff_detail as D
    late = dict(base)
    late["dates"] = list(base["dates"][:-1]) + ["20240102"]
    with pytest.raises(PermissionError):
        D.detail(late, base, spec)
    other = dict(base)
    other["codes"] = list(base["codes"][::-1])
    with pytest.raises(RuntimeError, match="股票列表"):
        D.detail(other, base, spec)


# ---------------- (c) 影响评估 ----------------

def test_holdings_from_trades():
    import holdout_impact_2223 as I
    trades = [{"code": "A", "buy_t": 2, "sell_t": 5, "kind": "sell"},             # 第 5 天开盘卖出：收盘不再持有
              {"code": "A", "buy_t": 2, "sell_t": -1, "kind": "buy"}]             # 买入记录不重复计
    h = I.holdings(trades, [("B", 2), ("C", 4)], 8)                          # 期末还没卖的持仓
    assert h[2] == set() and h[3] == {"A", "B"} and h[4] == {"A", "B"} and h[5] == {"B", "C"} and h[7] == {"B", "C"}


def test_portfolio_mirror_equals_benchmark(base):
    """影响评估用的组合与封存段检验的 benchmark.portfolio_daily 逐日收益完全相同；持仓与成交记录一致（调仓日继续持有的
    旧持仓会和新买的 K 只同时在手，所以个别日子会多于 K 只）。"""
    import holdout_impact_2223 as I
    from vinf.alpha import benchmark as B
    rng = np.random.default_rng(3)
    score = rng.normal(size=(base["T"], base["N"]))
    s0, s1 = B.window_idx(base["dates"], "20220104", "20231229")
    ref, _, ref_trades = B.portfolio_daily(base, score, 10, 5, s0, s1)
    got, trades, open_pos = I.portfolio(base, score, 10, 5, s0, s1)
    np.testing.assert_array_equal(got, ref)
    assert len(trades) == len(ref_trades) and open_pos
    h = I.holdings(trades, open_pos, base["T"])
    assert max(len(x) for x in h) <= 10 and sum(1 for x in h[s0 + 1:s1] if x) > 0.9 * (s1 - s0 - 1)
    assert h[-1] == {c for c, _ in open_pos}


def _side(held, ann, s0=0, s1=6, K=2):
    return {"s0": s0, "s1": s1, "dates": [str(i) for i in range(s1)],
            "candidates": {"c": {"K": K, "H": 2, "ann_return": ann, "held": held, "topk": {t: held[t] for t in range(s0, s1)}}}}


def test_overlap_and_criteria():
    import holdout_impact_2223 as I
    a = [set(), {"x", "y"}, {"x", "y"}, set(), {"x"}, {"x", "y"}]
    b = [set(), {"x", "y"}, {"x", "z"}, set(), {"x", "w"}, {"x", "y"}]
    r = I.compare(_side(a, 0.10), _side(b, 0.095))["c"]
    assert r["days"] == 4                                                   # t = 1..5，两边都空仓的第 3 天不计入
    assert abs(r["overlap_mean"] - (1 + 0.5 + 0.5 + 1) / 4) < 1e-12 and r["overlap_min"] == 0.5
    assert r["days_below_95"] == 2 and not r["ok_overlap"] and r["ok_ann_diff"]
    same = I.compare(_side(a, 0.10), _side(a, 0.0901))["c"]                  # 差 0.99 个百分点：满足
    assert same["overlap_mean"] == 1.0 and same["ok_overlap"] and same["ok_ann_diff"]
    far = I.compare(_side(a, 0.10), _side(a, 0.0889))["c"]
    assert not far["ok_ann_diff"]
    with pytest.raises(RuntimeError, match="交易日"):
        I.compare(_side(a, 0.1), _side(a, 0.1, s1=5))


def test_impact_script_identical_and_perturbed(tmp_path, base, spec):
    pytest.importorskip("lightgbm", reason="LightGBM 没装：lgbm 候选会直接报错（不降级），这里跳过")
    import holdout_impact_2223 as I
    from vinf.alpha import combo as C
    sp, sha = _write_spec(tmp_path, spec)
    out = tmp_path / "i.md"
    rc = I.main(["--snapshot", "/x", "--out", str(out)], local_loader=lambda f: copy.deepcopy(base),
                snap_loader=lambda f: copy.deepcopy(base), spec_path=sp, spec_sha=sha, fingerprint=_fp)
    rep = json.loads((tmp_path / "i.json").read_text(encoding="utf-8"))
    assert rc == 0 and rep["ok"] is True and set(rep["candidates"]) == set(HO.CANDIDATES)
    for x in rep["candidates"].values():
        assert x["overlap_mean"] == 1.0 and x["ann_diff"] == 0.0 and x["days"] > 300 and x["topk_overlap_mean"] == 1.0
    assert rep["window"] == ["20220104", "20231229"] and rep["spec_sha256"] == sha and rep["fingerprint"] == FP
    assert (C.FIRST_TEST, C.LAST_TEST) == ("20220104", "20231229")
    md = out.read_text(encoding="utf-8")
    assert "三个候选都满足" in md and "由审查方" in md and "显著" not in md and "数据指纹" in md
    # 快照的价格被打乱 → 持仓大不相同 → 不满足，退出码 1
    snap = dict(base)
    rng = np.random.default_rng(0)
    perm = rng.permutation(base["N"])
    for k in ("chfq", "ohfq", "amount", "total_mv"):
        snap[k] = base[k][:, perm].copy()
    enet = [HO.CANDIDATES[0]]
    rc2 = I.main(["--snapshot", "/x", "--out", str(tmp_path / "j.md")], local_loader=lambda f: copy.deepcopy(base),
                 snap_loader=lambda f: copy.deepcopy(snap), spec_path=sp, spec_sha=sha, candidates=enet,
                 fingerprint=_fp)
    rep2 = json.loads((tmp_path / "j.json").read_text(encoding="utf-8"))
    assert rc2 == 1 and rep2["ok"] is False and list(rep2["candidates"]) == enet
    assert rep2["candidates"][enet[0]]["overlap_mean"] < 0.95


def test_impact_refuses_late_dates(base, spec):
    import holdout_impact_2223 as I
    late = dict(base)
    late["dates"] = list(base["dates"][:-1]) + ["20240102"]
    with pytest.raises(PermissionError):
        I.side(late, spec, [HO.CANDIDATES[0]])


# ---------------- 封存段检验的放行条件 ----------------

def _check_rep(tmp_path, sha, checks=None, name="check.json"):
    p = tmp_path / name
    c = {"dates_equal": True, "codes_equal": True, "universe_equal": True, "features_equal": False}
    c.update(checks or {})
    p.write_text(json.dumps({"ok": False, "spec_sha256": sha, "checks": c,
                             "features": {"e2_holder_drop": {"ok": False}, "mom_20": {"ok": True}}}), encoding="utf-8")
    return str(p)


def _impact(tmp_path, sha, overlap=0.97, diff=-0.004, ok=True, cands=HO.CANDIDATES, fp=FP):
    p = tmp_path / "impact.json"
    p.write_text(json.dumps({"ok": ok, "spec_sha256": sha, "time": "t", "fingerprint": fp,
                             "candidates": {c: {"overlap_mean": overlap, "overlap_min": 0.9, "ann_diff": diff}
                                            for c in cands}}), encoding="utf-8")
    return str(p)


class _Loaded(Exception):
    pass


def _loaded(family):
    raise _Loaded(family)


def test_holdout_run_dso210_gate(tmp_path):
    import holdout_run
    import test_holdout as TH
    _, sp, sha = TH._spec(tmp_path)
    args = ["--data", "local", "--trials", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "o.md")]
    kw = dict(registry=TH._registry(), spec_path=sp, spec_sha=sha, check_path=_check_rep(tmp_path, sha), fingerprint=_fp)
    with pytest.raises(RuntimeError, match="没有通过"):                                   # 没有裁定编号：照旧停下
        holdout_run.main(args, loader=TH._no_load, impact_path=_impact(tmp_path, sha), **kw)
    a2 = args + ["--dso210-ruling", "D-SO2-10-R1"]
    with pytest.raises(RuntimeError, match="影响评估报告"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=str(tmp_path / "none.json"), **kw)
    with pytest.raises(RuntimeError, match="重新评估"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, "0" * 64), **kw)
    for bad in (dict(overlap=0.949), dict(diff=0.0101), dict(diff=float("nan")), dict(ok=False)):
        with pytest.raises(RuntimeError, match="不满足"):
            holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha, **bad), **kw)
    with pytest.raises(RuntimeError, match="不是冻结的三个"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha, cands=HO.CANDIDATES[:2]), **kw)
    kw2 = dict(kw, check_path=_check_rep(tmp_path, sha, {"codes_equal": False}, name="check_codes.json"))
    with pytest.raises(RuntimeError, match="不适用"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha), **kw2)
    with pytest.raises(RuntimeError, match="重新核对"):                                   # 核对报告对不上 SPEC：裁定也不放行
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha),
                         **dict(kw, check_path=_check_rep(tmp_path, "0" * 64, name="check_sha.json")))
    moved = copy.deepcopy(FP)
    moved["share_float"]["max_rowid"] = 11                                       # 评估之后本机表又被回补
    with pytest.raises(RuntimeError, match="指纹不一致"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha), **dict(kw, fingerprint=lambda: moved))
    with pytest.raises(RuntimeError, match="没有完整的数据指纹"):
        holdout_run.main(a2, loader=TH._no_load, impact_path=_impact(tmp_path, sha, fp=None), **kw)
    pytest.importorskip("lightgbm")
    with pytest.raises(_Loaded):                                                         # 全部满足：才读数据
        holdout_run.main(a2, loader=_loaded, impact_path=_impact(tmp_path, sha), **kw)
    assert not (tmp_path / "t.jsonl").exists()


def test_dso210_summary_and_report_line(tmp_path):
    sha = HO.SPEC_SHA256
    with open(_check_rep(tmp_path, sha), encoding="utf-8") as fh:
        rep = json.load(fh)
    s = HO.check_dso210(rep, " R1 ", _impact(tmp_path, sha), sha, fingerprint=_fp)
    assert s["fingerprint"] == FP and s["ruling"] == "R1" and s["features_differ"] == ["e2_holder_drop"] and set(s["candidates"]) == set(HO.CANDIDATES)
    line = HO._check_line({"dso210": s})
    assert "D-SO2-10" in line and "R1" in line and "e2_holder_drop" in line and "97.0%" in line
    assert "已通过" in HO._check_line({})
    with pytest.raises(RuntimeError, match="裁定编号"):
        HO.check_dso210(rep, "  ", _impact(tmp_path, sha), sha, fingerprint=_fp)


def test_prereg_dso210_section():
    with open(os.path.join(ROOT, "docs", "HOLDOUT_PREREG.md"), encoding="utf-8") as fh:
        pre = fh.read()
    sec = pre.split("## D-SO2-10", 1)[1]
    assert "差异归因于导出后的数据更新；三个候选在 2022–23 年每日 Top-K 持仓平均重合度 ≥ 95%；Top-K 扣费年化差 ≤ 1 个百分点。" in sec
    assert "不改冻结 SPEC 的特征定义和模型" in sec and HO.SPEC_SHA256 in sec
    assert HO.DSO210_MIN_OVERLAP == 0.95 and HO.DSO210_MAX_ANN_DIFF == 0.01
    fp = sec.split("数据指纹")[1]
    assert all(t in fp for t in HO.FINGERPRINT_TABLES) and "max(rowid)" in fp and "不一致" in fp


# ---------------- 补充四：导出端截断排查、股东行数对照、数据指纹 ----------------

def test_export_keeps_every_row_beyond_chunk_size(tmp_path):
    """快照导出按 CHUNK_ROWS（50 万）分批读、分片写：首片正好 CHUNK_ROWS 行是设计如此；所有分片都写出，
    读取端（snapshot._table / connect）把所有分片拼起来——没有 LIMIT、没有行数上限，不丢行。这里用 chunk_rows = 500 验证。"""
    import sqlite3
    import pandas as pd
    from vinf.data import snapshot as S
    from vinf.data import snapshot_export as X
    codes = [f"60{i:04d}" for i in range(30)]
    rng = np.random.default_rng(5)
    rows = []
    for c in codes:
        for end, ann in (("20201231", "20210428"), ("20210630", "20210827"), ("20220331", "20220429")):
            for h in range(int(rng.integers(5, 40))):                      # 每个（股票，报告期）股东行数不同
                rows.append((c + ".SH", ann, end, f"{rng.uniform(0.1, 9):.4f}", f"holder{h}"))
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE top10_holders (ts_code TEXT, ann_date TEXT, end_date TEXT, hold_ratio TEXT, holder_name TEXT)")
    con.executemany("INSERT INTO top10_holders VALUES (?,?,?,?,?)", rows)
    cols, rule = X.TABLE_SPECS["top10_holders"]
    use, it = X.iter_select(con, "top10_holders", cols, rule, "dso210_export_test", chunk_rows=500)
    w = X.PartWriter(str(tmp_path), "raw/top10_holders", codes, columns=use, chunk_rows=500)
    for df in it:
        w.add(df)
    files = w.close()
    assert len(rows) > 2 * 500 and len(files) == -(-len(rows) // 500)
    assert sum(f["rows"] for f in files) == len(rows) and all(f["rows"] == 500 for f in files[:-1])
    got = S._table(str(tmp_path), {"files": files}, "raw/top10_holders")
    assert len(got) == len(rows)
    want = pd.DataFrame(rows, columns=["ts_code", "ann_date", "end_date", "hold_ratio", "holder_name"])
    a = want.groupby(["ts_code", "end_date"]).size()
    b = got.groupby(["ts_code", "end_date"]).size()
    assert a.equals(b)                                                          # 每个（股票，报告期）的股东行数都对得上
    con.close()


def _raw(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["ts_code", "ann_date", "end_date"])


def test_holder_counts_and_periods_in_effect():
    import holdout_diff_detail as D
    loc = _raw([("600001.SH", "20210428", "20201231")] * 10 + [("600001.SH", "20210827", "20210630")] * 10
               + [("600001.SH", "20210901", "20210630")] * 2                       # 同一报告期的更正公告
               + [("600002.SH", "20210428", "20201231")] * 10 + [("600003.SH", "20191030", "20190930")] * 10)
    snp = _raw([("600001.SH", "20210428", "20201231")] * 10 + [("600001.SH", "20210827", "20210630")] * 6
               + [("600002.SH", "20210428", "20201231")] * 10)
    lc, sc = D.holder_counts(loc), D.holder_counts(snp)
    r = lc.set_index(["code", "end_date"]).loc[("600001", "20210630")]
    assert r["rows"] == 12 and r["rows_first"] == 10 and r["n_ann"] == 2 and r["first_ann"] == "20210827"
    assert ("600003", "20190930") not in set(zip(lc["code"], lc["end_date"]))   # 窗口外的公告不算
    dates = ["20210428", "20210429", "20210830", "20211230"]
    codes = ["600001", "600002"]
    pairs = D.periods_in_effect(lc, dates, codes, [(1, 0), (2, 0), (3, 0), (0, 0), (3, 1)])
    assert pairs == {("600001", "20201231"): 1, ("600001", "20210630"): 2, ("600002", "20201231"): 1}
    c = D.compare_counts(lc, sc, pairs)
    assert c["pairs"] == 3 and c["equal"] == 2 and c["local_more"] == 1 and c["first_batch_differs"] == 1
    assert c["top"][0]["code"] == "600001" and c["top"][0]["end_date"] == "20210630"
    assert c["top"][0]["rows_local"] == 12 and c["top"][0]["rows_snapshot"] == 6 and c["top"][0]["cells"] == 2
    allc = D.compare_counts(lc, sc)
    assert allc["pairs"] == 3 and allc["rows_local"] == 32 and allc["rows_snapshot"] == 26


def test_diff_script_reports_holder_counts(tmp_path, base, spec):
    import holdout_diff_detail as D
    sp, sha = _write_spec(tmp_path, spec)
    loc, snp = dict(base), dict(base)
    g = np.full((base["T"], base["N"]), np.nan)
    g[200:, 3] = 1.0
    loc["top10_ratio"], snp["top10_ratio"] = g, g.copy()
    snp["top10_ratio"][200:, 3] = 0.6                                         # 快照少了几行股东 → 合计比例变小
    c3 = str(base["codes"][3])
    d200 = str(base["dates"][199])
    raws = {"local": _raw([(c3 + ".SH", d200, "20201231")] * 10), "snapshot": _raw([(c3 + ".SH", d200, "20201231")] * 6)}
    seen = []

    def raw_loader(side, table):
        seen.append((side, table))
        return raws[side]
    rc = D.main(["--snapshot", "/x", "--out", str(tmp_path / "h.md"), "--features", "mom_20"],
                local_loader=lambda f: copy.deepcopy(loc), snap_loader=lambda f: copy.deepcopy(snp),
                spec_path=sp, spec_sha=sha, raw_loader=raw_loader)
    rep = json.loads((tmp_path / "h.json").read_text(encoding="utf-8"))
    assert rc == 0 and set(seen) == {("local", "top10_holders"), ("snapshot", "top10_holders")}
    h = rep["holder_counts"]["top10_holders"]
    assert h["from"] == ["top10_ratio"] and h["top10_ratio"]["cells"] == base["T"] - 200
    assert h["top10_ratio"]["cells_matched"] == base["T"] - 200 and h["top10_ratio"]["local_more"] == 1
    assert h["top10_ratio"]["top"][0]["rows_local"] == 10 and h["top10_ratio"]["top"][0]["rows_snapshot"] == 6
    md = (tmp_path / "h.md").read_text(encoding="utf-8")
    assert "股东类表" in md and "生效报告期" in md


def test_local_raw_requires_family():
    import holdout_diff_detail as D
    with pytest.raises(ValueError, match="family"):
        D.local_raw("top10_holders", "")


def test_table_fingerprint_and_check():
    import sqlite3
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE top10_holders (ts_code TEXT, ann_date TEXT)")
    con.executemany("INSERT INTO top10_holders VALUES (?,?)", [("a", "20230101"), ("b", "20261009")])
    con.execute("CREATE TABLE share_float (ts_code TEXT, ann_date TEXT, float_date TEXT)")
    con.execute("INSERT INTO share_float VALUES ('a', '20230101', '20230301')")
    fp = HO.table_fingerprint(con)
    assert fp["top10_holders"] == {"rows": 2, "max_rowid": 2, "max_ann_date": "20261009"}
    assert fp["share_float"] == {"rows": 1, "max_rowid": 1, "max_ann_date": "20230101", "max_float_date": "20230301"}
    assert fp["stk_holdernumber"] is None and fp["repurchase"] is None and set(fp) == set(HO.FINGERPRINT_TABLES)
    assert HO.check_fingerprint(fp, copy.deepcopy(fp))
    con.execute("INSERT INTO top10_holders VALUES ('c', '20230102')")              # 回补了一行
    with pytest.raises(RuntimeError, match="指纹不一致"):
        HO.check_fingerprint(fp, HO.table_fingerprint(con))
    with pytest.raises(RuntimeError, match="没有完整的数据指纹"):
        HO.check_fingerprint(None, fp)
    with pytest.raises(RuntimeError, match="没有完整的数据指纹"):
        HO.check_fingerprint({"top10_holders": fp["top10_holders"]}, fp)
    con.close()


def test_dso210_disclosure_section(tmp_path):
    """补充七第 2 条 / 补充八第 1 条：结果模板里的“D-SO2-10 披露”小节（只在走 D-SO2-10 放行路径时出现）。"""
    x = {"ruling": "DSO210-R1-20261018", "features_differ": ["e2_holder_drop", "top10_conc_chg"], "fingerprint": FP,
         "candidates": {c: {"overlap_mean": v, "ann_diff": d} for c, v, d in
                        zip(HO.CANDIDATES, (1.0, 0.962, 1.0), (0.0, 0.0018, 0.0))}}
    import holdout_render as R
    sec = "\n".join(R.dso210_disclosure(x))
    for s in ("DSO210-R1-20261018", "AUTH:DSO210-PROCEED", "第 1 条", "按原文不成立", "由用户裁定继续", "差异来源已查明",
              "不是代码不一致", "量级可以忽略", "导出规则过滤", "源数据日期错误", "导出后的更新", "20241130", "20241208",
              "20240104", "446", "公告日早于报告期", "轻微前视", "96.2%", "0.18 个百分点", "e2_holder_drop"):
        assert s in sec, s
    assert "显著" not in sec and "有效" not in sec


def test_render_from_json_keeps_original(tmp_path):
    import holdout_render as R
    p = tmp_path / "COMBO_HOLDOUT_RESULTS.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="不覆盖"):
        R.main(["--json", str(p), "--out", str(tmp_path / "COMBO_HOLDOUT_RESULTS.md")])


def test_render_fixes_peak_placeholder_and_appends_disclosure(monkeypatch):
    """补充九第 1 条 b：冻结模板里“峰值内存”一处漏了 f 前缀，原样输出占位符；render 换成实际数值，冻结文件不动。"""
    import holdout_render as R
    with open(os.path.join(ROOT, "vinf", "alpha", "holdout.py"), encoding="utf-8") as fh:
        assert R.PEAK_PLACEHOLDER in fh.read()                                # 冻结文件里确实是这串字面量
    monkeypatch.setattr(HO, "to_markdown", lambda out: "x " + R.PEAK_PLACEHOLDER + "（特征全部转成排名后 1.00 GB）\n")
    md = R.render({"peak_gb": 3.456})
    assert "峰值内存 3.46 GB" in md and "{_f(" not in md and "D-SO2-10 披露" not in md
    x = {"ruling": "DSO210-R1-20261018", "features_differ": [], "fingerprint": FP,
         "candidates": {c: {"overlap_mean": 1.0, "ann_diff": 0.0} for c in HO.CANDIDATES}}
    md2 = R.render({"peak_gb": None, "dso210": x})
    assert "峰值内存 — GB" in md2 and md2.rstrip().endswith("。") and "## D-SO2-10 披露" in md2
