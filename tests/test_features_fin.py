# -*- coding: utf-8 -*-
"""C3c 十大股东与财报特征：fin_metrics 手算口径（同比、单季、SUE、更正）、按时点重放、
故意提前的变体必须被抓到、特征登记信息与截断一致性。"""
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402
from synth_tables import make_synth_tables, load_into  # noqa: E402

from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import features_fin  # noqa: E402,F401
from vinf.alpha.truncation import check_feature, truncate_base  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FIN = {"top10_conc": ("flow_chips", 0), "top10_conc_chg": ("flow_chips", 0),
       "ni_yoy": ("fundamental", 1), "rev_yoy": ("fundamental", 1),
       "sue_ni": ("fundamental", 1), "sue_rev": ("fundamental", 1)}
METRIC_KEYS = ("fin_ni_yoy", "fin_ni_sue", "fin_rev_yoy", "fin_rev_sue")
CUTOFF = PG.DECISION_CUTOFF_HHMM
FAMILY = "c3c_test"


@pytest.fixture(scope="module")
def world():
    base, _ = make_base(T=700, N=25, seed=21, ext=False)
    tables = make_synth_tables(base, seed=21)
    return base, tables


def _mem(tables):
    return load_into(sqlite3.connect(":memory:"), tables)


def _metrics(tables, dates, codes, **kw):
    con = _mem(tables)
    try:
        return PG.PITGrids(con, dates, codes, family=FAMILY).fin_metrics(**kw)
    finally:
        con.close()


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(
        np.nan_to_num(a), np.nan_to_num(b), rtol=1e-12, atol=0)


def _replay(world, points, build=_metrics):
    base, tables = world
    dates, codes = base["dates"], base["codes"]
    G = build(tables, dates, codes)
    bad = []
    for t in points:
        cut = f"{dates[t]} {CUTOFF}"
        g = build({k: v[v["_pub"] <= cut] for k, v in tables.items()}, dates[: t + 1], codes)
        bad += [(t, k) for k in G if not _same(G[k][t], g[k][t])]
    return bad


def _sue_points(world, k=10):
    """有 SUE 值的那些日子（窗口后段），外加盘后/深夜公告日，用来重放。"""
    base, tables = world
    G = _metrics(tables, base["dates"], base["codes"])
    rows = np.flatnonzero(np.isfinite(G["fin_ni_sue"]).any(axis=1))
    assert len(rows), "合成数据里应当有 SUE 值"
    pub = tables["income"]["_pub"]
    late = sorted({base["dates"].index(d) for d, hm in (x.split() for x in pub)
                   if hm > CUTOFF and d in base["dates"] and base["dates"].index(d) >= rows[0]})
    pts = list(rows[:: max(1, len(rows) // k)][:k]) + late[:: max(1, len(late) // k)][:k]
    return sorted(set(int(p) for p in pts))


# ---------- 手算口径 ----------

def _inc(rows):
    return pd.DataFrame(rows, columns=["ts_code", "ann_date", "f_ann_date", "end_date",
                                       "report_type", "n_income_attr_p", "revenue", "_pub"])


def _quarters(start_year, n, ytd_fn, ann_lag_days=30):
    """生成 n 个季度的首次公告行：ytd_fn(年内季度序号 1..4, 年份) → YTD。"""
    rows = []
    for i in range(n):
        y, qi = start_year + i // 4, i % 4 + 1
        end = f"{y}{['0331', '0630', '0930', '1231'][qi - 1]}"
        ann = (pd.Timestamp(end) + pd.Timedelta(days=ann_lag_days)).strftime("%Y%m%d")
        v = ytd_fn(qi, y)
        rows.append(("000001.SZ", ann, ann, end, "1", str(v), str(v * 10), "x"))
    return rows


def test_yoy_single_quarter_and_sue_hand_computed():
    # 单季净利润：基数 100，每年增长 10；第 i 个季度另加 e_i（已知序列），YTD 为单季累加
    e = [0, 3, -2, 5, 1, -4, 2, 0, -1, 3, 6, -3, 2]                # 13 个季度
    sq = lambda i: 100 + 10 * (i // 4) + e[i]                       # noqa: E731
    ytd = {}
    for i in range(13):
        ytd[i] = (ytd[i - 1] if i % 4 else 0) + sq(i)
    rows = _quarters(2020, 13, lambda qi, y: ytd[(y - 2020) * 4 + qi - 1])
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", "2023-06-30")]
    g = _metrics({"income": _inc(rows)}, dates, ["000001"])
    # 最后一个季度（i=12，2023Q1）：公告日 20230430（周日）→ 下一个交易日 20230501 起生效
    ann = rows[12][1]
    assert ann == "20230430"
    t = int(PG.next_trade_idx(dates, ann))
    assert dates[t] == "20230501"
    assert g["fin_ni_sue"][t - 1, 0] != g["fin_ni_sue"][t, 0]       # 前一天还是上一季度的值
    yoy = (ytd[12] - ytd[8]) / abs(ytd[8])
    assert g["fin_ni_yoy"][t, 0] == pytest.approx(yoy)
    d = lambda i: sq(i) - sq(i - 4)                                 # noqa: E731
    hist = np.array([d(12 - k) for k in range(1, 9)], float)        # d(11)..d(4)，全部已知
    assert g["fin_ni_sue"][t, 0] == pytest.approx(d(12) / hist.std(ddof=1))
    # 营收是净利润的 10 倍 → 同比相同、SUE 相同（尺度无关）
    assert g["fin_rev_yoy"][t, 0] == pytest.approx(yoy)
    assert g["fin_rev_sue"][t, 0] == pytest.approx(g["fin_ni_sue"][t, 0])


def test_sue_needs_four_prior_quarters():
    rows = _quarters(2020, 7, lambda qi, y: 100.0 * qi + (y - 2020) * 40 * qi)
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", "2022-03-31")]
    g = _metrics({"income": _inc(rows)}, dates, ["000001"])
    # 7 个季度：最晚的季度 L=6 只有 d(5)、d(4) 两个历史同比差 → SUE 不算
    assert np.isnan(g["fin_ni_sue"]).all()
    assert np.isfinite(g["fin_ni_yoy"]).any()


def test_correction_of_base_period_changes_yoy_only_from_its_date():
    """去年同期（L−4）在 L 公告之后被更正：同比从更正公告的下一个交易日起才变化。"""
    rows = _quarters(2020, 5, lambda qi, y: 100.0 * qi if y == 2020 else 120.0 * qi)
    rows.append(("000001.SZ", "20210601", "20210601", "20200331", "1", "50", "500", "x"))
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", "2021-07-30")]
    g = _metrics({"income": _inc(rows)}, dates, ["000001"])["fin_ni_yoy"][:, 0]
    a, c = dates.index("20210503"), dates.index("20210602")     # 2021Q1 公告后 / 更正后
    assert g[a] == pytest.approx((120 - 100) / 100)
    assert g[c - 1] == pytest.approx((120 - 100) / 100)          # 更正之前保留原值，不回填
    assert g[c] == pytest.approx((120 - 50) / 50)                 # 更正从下一交易日起生效


# ---------- 按时点重放（数据层） ----------

def test_fin_metrics_asof_replay_consistent(world):
    assert _replay(world, _sue_points(world)) == []


def test_fin_metrics_info_dates_obey_rule(world):
    base, tables = world
    g = _metrics(tables, base["dates"], base["codes"], return_info=True)
    assert PG.audit_info_dates(g["fin_metrics__info"], base["dates"], strict=True) == 0


def test_lookahead_state_caught(world, monkeypatch):
    """用窗口内最终状态（含之后才公告、之后才更正的数值）计算 → 重放对不上。"""
    monkeypatch.setattr(PG, "_state_for_metrics", lambda state, final: final)
    assert _replay(world, _sue_points(world))


def test_same_day_use_caught(world, monkeypatch):
    """公告当天就用（不等下一个交易日）→ 盘后/深夜公告日重放对不上。"""
    monkeypatch.setattr(PG, "next_trade_idx",
                        lambda dates, day: np.searchsorted(np.asarray(dates),
                                                           np.asarray(day, dtype=object),
                                                           side="left"))
    assert _replay(world, _sue_points(world))


def test_correction_backfill_caught(world, monkeypatch):
    """更正值回填到首次公告 → 重放对不上。"""
    real = PG.PITGrids.fin_events

    def backfill(self, table, fields, **kw):
        ev = real(self, table, fields, **kw)
        last = ev.sort_values("ann").groupby(["j", "end_date"])[list(fields)].transform("last")
        ev[list(fields)] = last.to_numpy()
        return ev
    monkeypatch.setattr(PG.PITGrids, "fin_events", backfill)
    assert _replay(world, _sue_points(world))


# ---------- 特征 ----------

def test_registered_with_prior_and_rationale():
    for n, (cat, sign) in FIN.items():
        f = R.get(n)
        assert f.category == cat and f.sign_prior == sign, n
        assert len(f.rationale) >= 10 and set(f.sources) <= R.ALLOWED_INPUTS


@pytest.fixture(scope="module")
def ext_base(world):
    base, tables = world
    b = dict(base)
    con = _mem(tables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        b.update(g.top10())
        b.update(g.fin_metrics())
    finally:
        con.close()
    return b


@pytest.mark.parametrize("name", list(FIN))
def test_truncation(ext_base, name):
    ok, det = check_feature(R.get(name), ext_base, n_points=6)
    assert ok, det["failures"]
    assert np.isfinite(R.get(name).compute(ext_base)).any()


def test_features_end_to_end_asof_replay(world, ext_base):
    """原始表快照 → PITGrids → 特征：第 t 行与全量计算一致。"""
    base, tables = world
    F = {n: R.get(n).compute(ext_base) for n in FIN}
    bad = []
    for t in _sue_points(world, k=6):
        cut = f"{base['dates'][t]} {CUTOFF}"
        part = truncate_base(dict(base), t)
        con = _mem({k: v[v["_pub"] <= cut] for k, v in tables.items()})
        try:
            g = PG.PITGrids(con, part["dates"], part["codes"], family=FAMILY)
            part.update(g.top10())
            part.update(g.fin_metrics())
        finally:
            con.close()
        bad += [(t, n) for n in FIN if not _same(F[n][t], R.get(n).compute(part)[t])]
    assert bad == []


# ---------- 裁定 1：财报历史回看（SUE 预热） ----------

@pytest.fixture(scope="module")
def world_hist():
    """财报从窗口前 3 年开始有公告；另放一张含 2018 年行的价格表，用来证明它不会被读。"""
    base, _ = make_base(T=300, N=20, seed=33, ext=False)
    tables = make_synth_tables(base, seed=33, fin_years_before=3)
    tables["daily"] = pd.DataFrame({"ts_code": ["000001.SZ"] * 2, "trade_date": ["20180105", "20200103"],
                                    "close": ["10", "11"], "_pub": ["20180105 1700", "20200103 1700"]})
    return base, tables


FIN_START = "20170102"            # 窗口起点 20200102 前 3 年（也不早于 20170101）


def test_fin_history_reads_only_fin_tables_and_not_before_2017(world_hist):
    """预热读取只涉及财报表，起点不早于 20170101；价格、成交等表一律不读窗口前。"""
    import re
    base, tables = world_hist
    con = _mem(tables)
    log = []
    try:
        con.set_trace_callback(log.append)
        G = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY,
                        fin_history_start=FIN_START)
        G.daily_basic(), G.moneyflow(), G.margin(("rzye", "rzmre")), G.top10()
        G.fin("income", ("n_income_attr_p",)), G.fin_metrics()
        con.set_trace_callback(None)
    finally:
        con.close()
    start = base["dates"][0]
    stmts = [s for s in log if s.lstrip().upper().startswith("SELECT")]
    assert stmts
    all_dates = [d for s in stmts for d in re.findall(r"'((?:19|20)\d{6})'", s)]
    assert min(all_dates) >= PG.FIN_HISTORY_FLOOR                    # 任何语句都不早于 20170101
    pre = [s for s in stmts if any(d < start for d in re.findall(r"'((?:19|20)\d{6})'", s))]
    assert pre                                                       # 确实读了窗口前
    for s in pre:
        tabs = set(re.findall(r"FROM \[(\w+)\]", s))
        if tabs <= set(PG.FIN_TABLES):
            continue                                                 # 财报回看（本裁定）
        # 其余只能是 C3a 裁定 3 的“窗口前是否已公告”键查询：只选键列、不读数值
        sel = re.match(r"\s*SELECT\s+DISTINCT\s+(.+?)\s+FROM", s, re.S)
        assert sel and tabs == {"top10_holders"}, (tabs, s[:120])
        assert {c.strip() for c in sel.group(1).split(",")} <= {"ts_code", "end_date"}, s[:120]
    assert not any("[daily]" in s for s in stmts)                    # 价格表根本没被读
    assert G.pre_window_reads and all(t in PG.FIN_TABLES and d >= PG.FIN_HISTORY_FLOOR
                                      for t, d in G.pre_window_reads)


@pytest.mark.parametrize("bad", ["20161231", "20170101"])
def test_fin_history_start_bounds(world_hist, bad):
    """早于 20170101，或早于窗口起点前 3 年（窗口从 20200102 起，最早 20170102）→ 拒绝。"""
    base, tables = world_hist
    con = _mem(tables)
    try:
        with pytest.raises(ValueError, match="fin_history_start"):
            PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY, fin_history_start=bad)
    finally:
        con.close()


def test_fin_history_shortens_sue_warmup(world_hist):
    base, tables = world_hist
    con = _mem(tables)
    try:
        a = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).fin_metrics()
        b = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY,
                        fin_history_start=FIN_START).fin_metrics()
    finally:
        con.close()
    first = lambda g: int(np.argmax(np.isfinite(g).any(axis=1))) if np.isfinite(g).any() else None  # noqa: E731
    assert first(a["fin_ni_sue"]) is None                            # 只读窗口内：300 天里还没有 SUE
    assert first(b["fin_ni_sue"]) is not None and first(b["fin_ni_sue"]) < 80


def test_fin_history_asof_replay_consistent(world_hist):
    base, tables = world_hist

    def build(tabs, dates, codes):
        con = _mem(tabs)
        try:
            return PG.PITGrids(con, dates, codes, family=FAMILY,
                               fin_history_start=FIN_START).fin_metrics()
        finally:
            con.close()
    pts = list(range(5, base["T"], 37))
    assert _replay((base, tables), pts, build=build) == []
