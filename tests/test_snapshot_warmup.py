# -*- coding: utf-8 -*-
"""D1a v2（SO-20261012-02 第一阶段）：价格类数据的预热段机制（只作特征输入）。

D-SO2-1 裁定 2019 年不解封：默认 WARMUP_START = START（没有预热段，test_default_has_no_warmup）。机制与守卫保留、
以后可能用到——下面的测试把 WARMUP_START 临时设为 20190102，检验机制本身（autouse 夹具 warmup_2019）。

- 导出：base_grids、trade_cal、dividends、raw/daily、raw/adj_factor 从 WARMUP_START 起；daily 带 pre_close、vol、amount；
  其他原始表照旧只从 20200102 起；股票范围仍按决策窗口内有过成交判定；清单记 warmup_start / decision_start；
- 预热段落在 2016–2019 封存段：没有 unseal_registry 条目时导出失败（守卫不改）；
- 统计守卫（evaluate.DECISION_FLOOR，与 FIN_HISTORY_FLOOR 同样写死）：预热段的决策日不进股票池、标签为 NaN，
  IC 等统计只用决策日 ≥ 20200102；预热段的价格照样喂给特征（250 日回看的特征在 2020 年初就有值）。"""
import json
import os
import sqlite3
import sys
import types

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_base import make_synth_base  # noqa: E402
from synth_tables import load_into, make_synth_tables  # noqa: E402

from vinf.alpha import evaluate as E  # noqa: E402
from vinf.data import snapshot_export as X  # noqa: E402
from vinf.research.protocol import ResearchSealedError  # noqa: E402

CLEAN = ("0" * 40, False)
W2019 = "20190102"
ENTRY = {"study": X.FAMILY, "purpose": X.WARMUP_PURPOSE, "range": [W2019, "20191231"],
         "status": "open", "max_uses": -1}


def _registry(monkeypatch, root, entries):
    import vinf.research.protocol as P
    os.makedirs(root, exist_ok=True)
    reg = os.path.join(root, "unseal_registry.json")
    with open(reg, "w", encoding="utf-8") as fh:
        json.dump({"entries": entries}, fh)
    monkeypatch.setattr(P, "RESEARCH_DIR", root)
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", reg)
    monkeypatch.setattr(P, "UNSEAL_LOG_P", os.path.join(root, "unseal_log.jsonl"))
    return reg


@pytest.fixture(autouse=True)
def warmup_2019(request, monkeypatch):
    """机制测试：预热段起点临时设为 20190102（默认没有预热段，D-SO2-1）。"""
    if request.node.name != "test_default_has_no_warmup_and_rejects_2019_rows":
        monkeypatch.setattr(X, "WARMUP_START", W2019)


def test_default_has_no_warmup_and_rejects_2019_rows(monkeypatch):
    """D-SO2-1：默认不设预热段——WARMUP_START = START；2019 年的价格行、2019 年开始的 base 一律拒绝；
    读取不经过封存段（s10_guard 不带 history_start），导出 2020 年起的 base 不需要任何 unseal 登记。"""
    assert X.WARMUP_START == X.START == X.DECISION_START == "20200102"
    d = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20190603"], "open": [1.0], "close": [1.1],
                      "pre_close": [1.0], "vol": [10.0], "amount": [1.0]})
    for table, df in (("raw/daily", d), ("raw/adj_factor", d[["ts_code", "trade_date"]].assign(adj_factor=1.2)),
                      ("base_grids", d[["ts_code", "trade_date"]].assign(ohfq=1.0)),
                      ("trade_cal", pd.DataFrame({"cal_date": ["20191231"]}))):
        with pytest.raises(X.SnapshotError):
            X.validate_frame(table, df)
    X.validate_frame("raw/daily", d.assign(trade_date="20200102"))
    base, _ = make_synth_base(T=60, N=60, seed=2, start="2019-12-02")
    with pytest.raises(X.SnapshotError, match="预热段起点"):
        X.base_meta(base)
    seen = []
    import vinf.data.pit_grids as PG
    monkeypatch.setattr(PG, "s10_guard", lambda fam, s, e, history_start=None: seen.append(history_start))
    X._guard(X.FAMILY, warmup=True)
    assert seen == [X.START]                          # history_start = START：不读窗口前（s10_guard 只在更早时才查封存段）
    con = _tiny_con()
    try:
        q = X._queries(con, "daily", X.TABLE_SPECS["daily"][0], "trade_warmup")[1]
    finally:
        con.close()
    assert q[0][1] == (X.START, X.END)


def _tiny_con():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE daily (ts_code, trade_date, open, high, low, close, pre_close, vol, amount)")
    return con


@pytest.fixture(scope="module")
def wworld():
    base, truth = make_synth_base(T=420, N=60, seed=3, start="2019-01-02")     # 20190102..20200807
    tables = make_synth_tables(base, seed=3, truth=truth)
    return base, tables


def _export(wworld, out, monkeypatch, entries=(ENTRY,), base=None):
    monkeypatch.setattr(X, "git_commit", lambda: CLEAN)
    _registry(monkeypatch, str(out) + "_research", [dict(e) for e in entries])
    b, tables = wworld
    con = load_into(sqlite3.connect(":memory:"), tables)
    try:
        return X.export(con, str(out), loader=lambda c, f: base or b)
    finally:
        con.close()


def _read(out, m, table):
    return pd.concat([pd.read_parquet(os.path.join(out, f["path"])) for f in m["files"] if f["table"] == table],
                     ignore_index=True)


def test_warmup_export(wworld, tmp_path, monkeypatch):
    out = str(tmp_path / "v2")
    m = _export(wworld, out, monkeypatch)
    b = wworld[0]
    assert m["format"] == 2 and m["warmup_start"] == "20190102" and m["decision_start"] == X.START == "20200102"
    assert m["start"] == X.START and X.manifest_date_max(m) <= X.END
    g = _read(out, m, "base_grids")
    assert g["trade_date"].min() == "20190102" and (g["trade_date"] < X.START).sum() > 0
    assert _read(out, m, "trade_cal")["cal_date"].min() == "20190102"
    daily, adj = _read(out, m, "raw/daily"), _read(out, m, "raw/adj_factor")
    for df in (daily, adj):
        assert df["trade_date"].min() == "20190102" and df["trade_date"].max() <= X.END
    assert {"pre_close", "vol", "amount"} <= set(daily.columns)
    pre = daily[daily["trade_date"] < X.START]
    assert len(pre) and pre[["open", "close", "pre_close", "vol", "amount"]].notna().any().all()
    # adj_factor = 后复权收盘 / 原价收盘（合成表的定义），与 base 网格一致
    di, ci = {d: t for t, d in enumerate(b["dates"])}, {c: j for j, c in enumerate(b["codes"])}
    r = adj.iloc[len(adj) // 3]
    t, j = di[r["trade_date"]], ci[r["ts_code"][:6]]
    assert float(r["adj_factor"]) == pytest.approx(b["chfq"][t, j] / b["raw_close"][t, j])
    # 其他原始表照旧只从决策窗口起（预热段只给价格类数据）
    for name in ("moneyflow", "daily_basic", "stk_limit", "limit_list_d"):
        df = _read(out, m, f"raw/{name}")
        num = [c for c in df.columns if c not in X.KEY_COLS and c != "float_share"]
        assert not df.loc[df["trade_date"] < X.START, num].notna().any().any(), name
    # 股票范围仍按决策窗口内有过成交判定（预热段的成交不算）
    t0 = int(np.searchsorted(np.asarray(b["dates"], dtype=object), X.START))
    exp = sorted(str(c) for j, c in enumerate(b["codes"]) if b["board"][j] == 2 and b["traded"][t0:, j].any())
    assert m["universe"] == exp


def test_universe_ignores_warmup_only_stocks(wworld):
    b = dict(wworld[0])
    t0 = int(np.searchsorted(np.asarray(b["dates"], dtype=object), X.START))
    j = int(np.flatnonzero((b["board"] == 2) & b["traded"][:t0].any(axis=0))[0])
    tr = b["traded"].copy()
    tr[t0:, j] = False                                     # 2019 年退市：只在预热段有成交
    b["traded"] = tr
    assert X.universe_mask(wworld[0])[j] and not X.universe_mask(b)[j]


def test_warmup_read_needs_registry_entry(wworld, tmp_path, monkeypatch):
    out = tmp_path / "noreg"
    with pytest.raises(ResearchSealedError, match="2019"):
        _export(wworld, str(out), monkeypatch, entries=())
    assert not out.exists() and not os.path.exists(str(out) + ".partial")
    wrong = dict(ENTRY, purpose="sealed_1619_backtest")       # purpose 不对也不行
    with pytest.raises(ResearchSealedError):
        _export(wworld, str(tmp_path / "wrong"), monkeypatch, entries=(wrong,))
    closed = dict(ENTRY, status="closed")
    with pytest.raises(ResearchSealedError):
        _export(wworld, str(tmp_path / "closed"), monkeypatch, entries=(closed,))


def test_default_loader_reads_warmup_through_seal_guard(monkeypatch):
    seen = {}
    fake = types.ModuleType("research_engine")
    fake.load_base = lambda con, **kw: seen.update(kw) or {"ok": 1}
    monkeypatch.setitem(sys.modules, "research_engine", fake)
    import vinf.bt.engine2 as E2
    monkeypatch.setattr(E2, "augment_base", lambda base, con: base)
    assert X.default_loader(None, X.FAMILY) == {"ok": 1}
    assert seen == {"start": "20190102", "end": X.END, "family": X.FAMILY,
                    "seal_study": X.FAMILY, "seal_purpose": X.WARMUP_PURPOSE}


def test_validate_frame_warmup_rules():
    d = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20190603"], "open": [1.0], "close": [1.1],
                      "pre_close": [1.0], "vol": [10.0], "amount": [1.0]})
    X.validate_frame("raw/daily", d)                                         # 预热段的价格：放行
    X.validate_frame("raw/adj_factor", d[["ts_code", "trade_date"]].assign(adj_factor=1.2))
    X.validate_frame("base_grids", d[["ts_code", "trade_date"]].assign(ohfq=1.0))
    for table, df in (("raw/daily", d.assign(trade_date="20181228")),
                      ("raw/adj_factor", d[["ts_code", "trade_date"]].assign(trade_date="20181228")),
                      ("base_grids", d[["ts_code", "trade_date"]].assign(trade_date="20181228")),
                      ("trade_cal", pd.DataFrame({"cal_date": ["20181228"]})),
                      ("dividends", pd.DataFrame({"ts_code": ["000001.SZ"], "ex_date": ["20181228"]}))):
        with pytest.raises(X.SnapshotError, match="早于预热段起点|早于窗口"):
            X.validate_frame(table, df)
    mf = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20190603"], "net_mf_amount": [1.0]})
    with pytest.raises(X.SnapshotError, match="早于窗口"):                  # 非价格表没有预热段
        X.validate_frame("raw/moneyflow", mf)


def test_base_before_warmup_start_fails(wworld):
    b = dict(wworld[0])
    b["dates"] = ["20181228"] + list(b["dates"][1:])
    with pytest.raises(X.SnapshotError, match="预热段起点"):
        X.base_meta(b)


# ---------------- 统计守卫：决策日 ≥ 20200102 ----------------

def test_decision_floor_guards_labels_and_universe():
    from alpha_synth import make_base
    base, s = make_base(T=520, N=300, seed=5, start="2019-01-02", ext=False)
    k = E.decision_start_idx(base["dates"])
    assert base["dates"][k] == "20200102" and k > 250
    U = E.default_universe(base)
    assert not U[:k].any() and U[k:].any()
    for h in (1, 5, 10, 20):
        f = E.forward_returns(base, h)
        assert np.isnan(f[:k]).all() and np.isfinite(f[k:]).any()
        # 决策窗口内的标签与不带预热段的 base 完全一致（预热段只影响特征输入）
        sub = {key: (v[k:] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for key, v in base.items()}
        sub["dates"], sub["T"] = base["dates"][k:], base["T"] - k
        np.testing.assert_array_equal(f[k:], E.forward_returns(sub, h))
    ic = E.rank_ic_series(s, E.forward_returns(base, 10), U)
    assert np.isnan(ic[:k]).all() and np.isfinite(ic[k:]).sum() > 100


def test_warmup_feeds_long_lookback_features():
    """预热段的用途：250 日回看的特征在第一个决策日就有值；统计仍只从 20200102 起。"""
    from alpha_synth import make_base
    base, _ = make_base(T=520, N=300, seed=6, start="2019-01-02", ext=False)
    k = E.decision_start_idx(base["dates"])
    px = pd.DataFrame(base["chfq"])
    feat = (px / px.rolling(250, min_periods=250).mean()).to_numpy()
    assert np.isfinite(feat[k]).sum() > 0
    rep = E.evaluate_feature("pos250", feat, base, horizons=(10,))
    assert 0 < rep["decay"][10]["n_days"] <= base["T"] - k


def test_check_decision_window():
    assert E.check_decision_window("20200102") == "20200102"
    assert E.check_decision_window(None) is None
    for bad in ("20191231", "2019-06-03", 20190102):
        with pytest.raises(ValueError, match="决策日下限"):
            E.check_decision_window(bad)
    assert E.DECISION_FLOOR == X.DECISION_START
