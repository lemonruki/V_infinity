# -*- coding: utf-8 -*-
"""C3d daily_basic 类与涨停生态类特征：登记信息、手算口径、截断一致性；
limit_touch / limit_list 的按时点重放与信息日期审计；端到端（原始表快照 → 网格 → 特征）重放。"""
import os
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base, make_signal  # noqa: E402
from synth_base import make_synth_base  # noqa: E402
from synth_tables import make_synth_tables, load_into  # noqa: E402

from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha import features_daily  # noqa: E402,F401
from vinf.alpha.truncation import check_feature, truncate_base  # noqa: E402
from vinf.data import pit_grids as PG  # noqa: E402

FEATS = {"turnover_rate_20": ("price_volume", -1), "volume_ratio_5": ("price_volume", -1),
         "pe_pctl_250": ("fundamental", -1), "pb_pctl_250": ("fundamental", -1),
         "lu_streak": ("event", -1), "lu_count_20": ("event", -1),
         "lu_break_20": ("event", -1), "lu_seal_5": ("event", 1)}
FAMILY = "c3d_test"
CUTOFF = PG.DECISION_CUTOFF_HHMM


def test_registered_with_prior_and_rationale():
    for n, (cat, sign) in FEATS.items():
        f = R.get(n)
        assert f.category == cat and f.sign_prior == sign, n
        assert len(f.rationale) >= 10 and set(f.sources) <= R.ALLOWED_INPUTS


# ---------- 手算 ----------

def _tiny():
    T = 8
    lu = np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)[:, None]
    tr = np.array([1, 1, 1, 1, 1, 0, 1, 1], bool)[:, None]     # 第 5 行停牌
    lu = lu & tr
    touch = np.array([0, 1, 1, 1, 1, np.nan, 1, 1], float)[:, None]
    fd = np.where(lu, 1e7, np.nan)                              # 每个涨停日封单 1000 万元
    return {"T": T, "N": 1, "close_lu": lu, "traded": tr, "touch_lu": touch,
            "ll_fd_amount": fd, "circ_mv": np.full((T, 1), 1e5)}  # 流通市值 10 亿元


def test_lu_streak_counts_and_skips_suspension():
    v = R.get("lu_streak").compute(_tiny())[:, 0]
    # 行：0 不涨停、1/2 连板、3 断、4 涨停、5 停牌（保持计数、输出 NaN）、6 接着连板、7 断
    np.testing.assert_array_equal(v, [0, 1, 2, 0, 1, np.nan, 2, 0])


def test_break_count_and_seal_ratio():
    b = _tiny()
    brk_days = (np.nan_to_num(b["touch_lu"][:, 0]) == 1) & ~b["close_lu"][:, 0]
    assert list(np.flatnonzero(brk_days)) == [3, 7]             # 触及涨停但收盘没封住
    from vinf.alpha.features_daily import _rsum_events
    np.testing.assert_array_equal(_rsum_events(brk_days[:, None], b["traded"], 3)[:, 0],
                                  [np.nan, np.nan, 0, 1, 1, np.nan, 0, 1])
    s = R.get("lu_seal_5").compute(b)[:, 0]
    # 第 4 行：窗口 0..4 里涨停日 1、2、4 → 3000 万元 / 10 亿元
    assert s[4] == pytest.approx(3e7 / 1e9)
    assert np.isnan(s[5])                                       # 停牌日无值


def test_valuation_percentile():
    T = 260
    pe = np.linspace(10, 30, T)[:, None]                        # 一路上涨 → 分位 1
    pe_loss = pe.copy()
    pe_loss[-1] = -5.0                                          # 亏损（负 PE）→ NaN
    v = R.get("pe_pctl_250").compute({"T": T, "N": 1, "pe_ttm": pe})[:, 0]
    assert np.isnan(v[198]) and v[199] == pytest.approx(1.0) and v[-1] == pytest.approx(1.0)
    v2 = R.get("pe_pctl_250").compute({"T": T, "N": 1, "pe_ttm": pe_loss})[:, 0]
    assert np.isnan(v2[-1])


def test_turnover_and_volume_ratio_means():
    T = 30
    b = {"T": T, "N": 1, "turnover_rate": np.arange(T, dtype=float)[:, None],
         "volume_ratio": np.full((T, 1), 1.5)}
    assert R.get("turnover_rate_20").compute(b)[25, 0] == pytest.approx(np.arange(6, 26).mean())
    assert R.get("volume_ratio_5").compute(b)[10, 0] == pytest.approx(1.5)


# ---------- 截断一致性 ----------

@pytest.fixture(scope="module")
def synth():
    base, _ = make_base(T=420, N=60, seed=4)
    return base


@pytest.mark.parametrize("name", list(FEATS))
def test_truncation(synth, name):
    ok, det = check_feature(R.get(name), synth, n_points=6)
    assert ok, det["failures"]
    assert np.isfinite(R.get(name).compute(synth)).any()


# ---------- 数据层与端到端按时点重放 ----------

@pytest.fixture(scope="module")
def world():
    T, N, seed = 300, 60, 8
    base, truth = make_synth_base(T=T, N=N, seed=seed, signal=make_signal(T, N, seed=seed))
    tables = make_synth_tables(base, seed=seed, truth=truth)
    return base, tables


def _grids(tables, dates, codes):
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        g = PG.PITGrids(con, dates, codes, family=FAMILY)
        out = {}
        out.update(g.daily_basic())
        out.update(g.limit_touch())
        out.update(g.limit_list())
        return out
    finally:
        con.close()


def _points(base, k=8):
    """有涨停/触板事件的日子（附近），外加均匀取点。"""
    ev = np.flatnonzero(base["close_lu"].any(axis=1))
    pts = set(range(30, base["T"], 41)) | set(int(t) for t in ev[:: max(1, len(ev) // k)][:k])
    return sorted(pts)


def test_limit_grids_asof_replay_and_info(world):
    base, tables = world
    dates, codes = base["dates"], base["codes"]
    G = _grids(tables, dates, codes)
    assert np.nansum(G["touch_lu"]) > 0 and np.isfinite(G["ll_fd_amount"]).any()
    for t in _points(base):
        cut = f"{dates[t]} {CUTOFF}"
        g = _grids({k: v[v["_pub"] <= cut] for k, v in tables.items()}, dates[: t + 1], codes)
        for k in ("touch_lu", "ll_fd_amount"):
            a, p = G[k][t], g[k][t]
            assert np.array_equal(np.isnan(a), np.isnan(p)) and np.allclose(
                np.nan_to_num(a), np.nan_to_num(p)), (t, k)
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        g = PG.PITGrids(con, dates, codes, family=FAMILY)
        assert PG.audit_info_dates(g.limit_touch(return_info=True)["limit_touch__info"],
                                   dates, strict=False) == 0
        assert PG.audit_info_dates(g.limit_list(return_info=True)["limit_list__info"],
                                   dates, strict=False) == 0
    finally:
        con.close()


def test_touch_consistent_with_close_lu(world):
    """收盘涨停的日子一定触及过涨停（数据口径自洽）。"""
    base, tables = world
    G = _grids(tables, base["dates"], base["codes"])
    assert (G["touch_lu"][base["close_lu"]] == 1).all()


def test_limit_list_missing_column_raises(world):
    base, tables = world
    con = load_into(sqlite3.connect(":memory:"),
                    {"limit_list_d": tables["limit_list_d"].drop(columns=["fd_amount"])})
    try:
        with pytest.raises(KeyError, match="不猜列名"):
            PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY).limit_list()
    finally:
        con.close()


def test_limit_list_kinds_not_mixed(world):
    """limit_list_d 按 limit 字段分开读：涨停（U）网格只来自 U 行，炸板（Z）、跌停（D）各自一张网格，互不混入；
    把 Z / D 行整个删掉，涨停网格和涨停生态特征都不变。"""
    base, tables = world
    ll = tables["limit_list_d"]
    assert set(ll["limit"]) == {"U", "Z", "D"}
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        g = PG.PITGrids(con, base["dates"], base["codes"], family=FAMILY)
        u, z, d = g.limit_list()["ll_fd_amount"], g.limit_list(kind="Z")["ll_z_fd_amount"], \
            g.limit_list(kind="D")["ll_d_fd_amount"]
        with pytest.raises(ValueError, match="kind"):
            g.limit_list(kind="X")
    finally:
        con.close()
    for grid, kind in ((u, "U"), (z, "Z"), (d, "D")):
        assert int(np.isfinite(grid).sum()) == int((ll["limit"] == kind).sum()) > 0, kind
    assert not (np.isfinite(u) & (np.isfinite(z) | np.isfinite(d))).any()
    assert (base["close_lu"][np.isfinite(u)]).all() and not base["close_lu"][np.isfinite(z)].any()
    only_u = dict(tables, limit_list_d=ll[ll["limit"] == "U"])
    G, G_u = _grids(tables, base["dates"], base["codes"]), _grids(only_u, base["dates"], base["codes"])
    np.testing.assert_array_equal(G["ll_fd_amount"], G_u["ll_fd_amount"])
    for n in ("lu_seal_5", "lu_break_20", "lu_streak", "lu_count_20"):
        np.testing.assert_array_equal(R.get(n).compute(dict(base, **G)), R.get(n).compute(dict(base, **G_u)))


def test_limit_list_mixing_kinds_is_caught(world, monkeypatch):
    """反例：读 limit_list_d 时不按 limit 字段过滤（把炸板、跌停的封单也算进来）→ lu_seal_5 变了。"""
    base, tables = world
    G = _grids(tables, base["dates"], base["codes"])
    real_read = PG.PITGrids._read

    def no_filter(self, table, cols, where, params, **kw):
        if table == "limit_list_d":
            where, params = "trade_date>=? AND trade_date<=?", params[:2]
        return real_read(self, table, cols, where, params, **kw)
    monkeypatch.setattr(PG.PITGrids, "_read", no_filter)
    G_mix = _grids(tables, base["dates"], base["codes"])
    a, b = R.get("lu_seal_5").compute(dict(base, **G)), R.get("lu_seal_5").compute(dict(base, **G_mix))
    assert not np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1))


def test_features_end_to_end_asof_replay(world):
    base, tables = world
    full = dict(base, **_grids(tables, base["dates"], base["codes"]))
    F = {n: R.get(n).compute(full) for n in FEATS}
    bad = []
    for t in _points(base, k=6):
        cut = f"{base['dates'][t]} {CUTOFF}"
        part = truncate_base(dict(base), t)
        part.update(_grids({k: v[v["_pub"] <= cut] for k, v in tables.items()},
                           part["dates"], part["codes"]))
        for n in FEATS:
            a, p = F[n][t], R.get(n).compute(part)[t]
            if not (np.array_equal(np.isnan(a), np.isnan(p))
                    and np.allclose(np.nan_to_num(a), np.nan_to_num(p), rtol=1e-12, atol=0)):
                bad.append((t, n))
    assert bad == []


def test_seal_one_day_early_caught(world, monkeypatch):
    """封单数据如果在 limit_list 发布之前就用（这里模拟成“前一天就拿到当天的封单”）→ 重放对不上。"""
    base, tables = world
    real = PG.PITGrids.limit_list

    def early(self, *a, **kw):
        g = real(self, *a, **kw)
        g["ll_fd_amount"] = np.vstack([g["ll_fd_amount"][1:],
                                       np.full((1, self.N), np.nan)])      # 第 t 行放 t+1 的封单
        return g
    monkeypatch.setattr(PG.PITGrids, "limit_list", early)
    full = dict(base, **_grids(tables, base["dates"], base["codes"]))
    F = R.get("lu_seal_5").compute(full)
    ev = [int(t) - 1 for t in np.flatnonzero(base["close_lu"].any(axis=1)) if t >= 30][:6]
    bad = 0
    for t in ev:
        cut = f"{base['dates'][t]} {CUTOFF}"
        part = truncate_base(dict(base), t)
        part.update(_grids({k: v[v["_pub"] <= cut] for k, v in tables.items()},
                           part["dates"], part["codes"]))
        a, p = F[t], R.get("lu_seal_5").compute(part)[t]
        bad += int(not (np.array_equal(np.isnan(a), np.isnan(p))
                        and np.allclose(np.nan_to_num(a), np.nan_to_num(p))))
    assert ev and bad > 0
