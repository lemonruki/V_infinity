# -*- coding: utf-8 -*-
"""bb_flag / bb_net / bb_sell_dom 进 ALLOWED_INPUTS（#36 合成器真实数据运行报错）。

网格由 zscan_batch3.attach_grids(base, family) 构造（守卫测试见 test_batch3_guard.py）。这里用假的 top_list 检查：
(a) 白名单包含三个键，批次3 的 bb_* 特征能过 check_inputs；
(b) 网格只在上榜日的下一个交易日有值（第 t 行只用 t−1 及以前的上榜）；
(c) 网格本身截断一致：用前 t+1 个交易日构造 = 全量构造的前 t+1 行；
(d) 批次3 的 3 条 bb_* 特征通过 truncation.check_feature。
特征级截断检查只截断已经构造好的网格，查不出网格本身的时点错误，所以 (b)(c) 直接检查 attach_grids。
不连库：connect_ro 和 pandas.read_sql 都换成假的。
"""
import numpy as np
import pandas as pd
import pytest

from vinf.alpha import registry as R
from vinf.alpha import truncation
from vinf.alpha import zscan_batch3 as Z3

BB = ("bb_flag", "bb_net", "bb_sell_dom")
DATES = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=60)]
CODES = ["000001", "000002", "600000", "600001", "000004", "600004"]


def _top_list(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in DATES:
        for c in rng.choice(CODES + ["830001"], size=3, replace=False):   # 830001 不在 base 里（北交所），应丢弃
            suf = ".BJ" if c.startswith("8") else (".SH" if c.startswith("6") else ".SZ")
            amt = float(rng.uniform(1e7, 1e8))
            rows.append({"ts_code": c + suf, "trade_date": d,
                         "net_amount": str(rng.uniform(-0.5, 0.5) * amt), "amount": str(amt)})   # relay 是 TEXT
    return pd.DataFrame(rows)


@pytest.fixture
def fake_db(monkeypatch):
    import vinf.data.core as core
    tl = _top_list()

    class _Con:
        def close(self):
            pass

    def _read_sql(sql, con, params=None):
        assert "FROM top_list" in sql and isinstance(con, _Con)
        lo, hi = params
        return tl[(tl.trade_date >= lo) & (tl.trade_date <= hi)].reset_index(drop=True)

    monkeypatch.setattr(core, "connect_ro", lambda *a, **k: _Con())
    monkeypatch.setattr(Z3.pd, "read_sql", _read_sql)
    return tl


def _base(n_days):
    return {"dates": list(DATES[:n_days]), "codes": list(CODES), "T": n_days, "N": len(CODES)}


def _attached(n_days):
    b = _base(n_days)
    Z3.attach_grids(b, family="bb_whitelist_test")
    return b


def test_bb_keys_whitelisted():
    assert set(BB) <= R.ALLOWED_INPUTS
    assert not (set(BB) & set(R.FORBIDDEN_INPUTS))
    feats = [f for n, f in Z3.BATCH3_REGISTRY.items() if n.startswith("bb_")]
    assert {f.name for f in feats} == {"bb_freq20", "bb_sell_dom", "bb_cool5"}
    for f in feats:
        R.check_inputs(f.name, f.sources)                 # 不再报“不在输入白名单”
        assert set(f.sources) <= R.ALLOWED_INPUTS


def test_grid_only_on_next_trading_day(fake_db):
    b = _attached(len(DATES))
    di = {d: i for i, d in enumerate(DATES)}
    ci = {c: j for j, c in enumerate(CODES)}
    listed = np.zeros((len(DATES), len(CODES)), bool)
    for _, r in fake_db.iterrows():
        c = r.ts_code.split(".")[0]
        if c in ci:
            listed[di[r.trade_date], ci[c]] = True
    flag = b["bb_flag"]
    assert np.isnan(flag[0]).all()
    assert np.array_equal(np.isfinite(flag[1:]), listed[:-1])     # 第 t 行 = 第 t−1 天上榜
    for k in BB:
        assert b[k].shape == (len(DATES), len(CODES))
        assert np.array_equal(np.isfinite(b[k]), np.isfinite(flag))


@pytest.mark.parametrize("t", [0, 1, 7, 30, 58])
def test_grid_truncation_consistent(fake_db, t):
    full = _attached(len(DATES))
    part = _attached(t + 1)
    for k in BB:
        a, p = full[k][: t + 1], part[k]
        assert np.array_equal(np.isnan(a), np.isnan(p)), k
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(p), rtol=0, atol=0), k


def test_bb_features_pass_truncation(fake_db):
    b = _attached(len(DATES))
    names = [n for n in Z3.BATCH3_REGISTRY if n.startswith("bb_")]
    res = truncation.check_all(Z3.BATCH3_REGISTRY, b, names=names, n_points=8)
    assert all(ok for ok, _ in res.values()), {n: d for n, (ok, d) in res.items() if not ok}
