# -*- coding: utf-8 -*-
"""bb_flag / bb_net / bb_sell_dom 进 ALLOWED_INPUTS（#36 合成器真实数据运行报错）。

网格由 zscan_batch3.attach_grids(base, family) 构造（守卫测试见 test_batch3_guard.py）。这里用假的 top_list 检查：
(a) 白名单包含三个键，批次3 的 bb_* 特征能过 check_inputs；
(b) 网格只在上榜日的下一个交易日有值（第 t 行只用 t−1 及以前的上榜）；
(c) 网格本身截断一致：用前 t+1 个交易日构造 = 全量构造的前 t+1 行；
(d) 批次3 的 3 条 bb_* 特征通过 truncation.check_feature；
(e) 同一（股票，日期）多条按审查方裁定 (a) 合并：排除“连续三个交易日”累计类行、完全相同的单日行去重、
    仍有多条取 amount 最大的、只有累计类行的日子 bb_* 全缺失（结构仿导出表的 13 组，数值、代码全部合成）；
(f) 合成器本机加载器 combiner_run.load_local 显式传 family 调 attach_grids。
合成 top_list 里有同一天的重复条目，(b)–(d) 都是在合并之后检查的。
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


# 上榜原因的两类写法（导出表里出现过的格式；数值、代码、名称全部是合成的）
SD_UP, SD_DN, SD_TURN = "日涨幅偏离值达到7%的前五只证券", "日跌幅偏离值达到7%的前五只证券", "日换手率达到20%的前五只证券"
MD_UP = "连续三个交易日内，涨幅偏离值累计达到20%的证券"
MD_DN = "连续三个交易日内，跌幅偏离值累计达到20%的证券"
MD_SH = "非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计达到20%的证券"


def _row(c, d, net, amt, reason):
    return {"ts_code": c, "trade_date": d, "net_amount": str(net), "amount": str(amt), "reason": reason}   # relay 是 TEXT


def _top_list(seed=0):
    """每个（股票，日期）随机取一种结构：只有单日行 / 单日 + 累计（累计的 amount 更大）/
    两条完全相同的单日行 + 累计 / 只有累计 / 两条数值不同的单日行。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in DATES:
        for c in rng.choice(CODES + ["830001"], size=3, replace=False):   # 830001 不在 base 里（北交所），应丢弃
            code = c + (".BJ" if c.startswith("8") else (".SH" if c.startswith("6") else ".SZ"))
            amt = float(rng.uniform(1e7, 1e8))
            net = float(rng.uniform(-0.5, 0.5) * amt)
            md = MD_SH if c.startswith("6") else (MD_DN if net < 0 else MD_UP)
            kind = int(rng.integers(0, 5))
            if kind in (0, 1, 2):
                rows.append(_row(code, d, net, amt, SD_DN if net < 0 else SD_UP))
            if kind == 2:
                rows.append(_row(code, d, net, amt, SD_TURN))
            if kind in (1, 2, 3):
                rows.append(_row(code, d, net * 1.7, amt * 2.3, md))
            if kind == 4:
                rows.append(_row(code, d, net, amt, SD_UP))
                rows.append(_row(code, d, -net, amt * 0.6, SD_TURN))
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
        if c in ci and Z3.MULTI_DAY_REASON_MARK not in r.reason:     # 只有累计类行的日子不算上榜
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


# ---------------- 同一（股票，日期）多条合并 ----------------

def _rows(*rows):
    return pd.DataFrame([_row(c, d, n, a, r) for c, d, n, a, r in rows])


def _attach_with(monkeypatch, tl, n_days=6):
    import vinf.data.core as core

    class _Con:
        def close(self):
            pass

    monkeypatch.setattr(core, "connect_ro", lambda *a, **k: _Con())
    monkeypatch.setattr(Z3.pd, "read_sql", lambda sql, con, params=None: tl.copy())
    b = _base(n_days)
    b["_stats"] = Z3.attach_grids(b, family="bb_whitelist_test")
    return b


def test_multi_day_mark_covers_both_wordings():
    for r in (MD_UP, MD_DN, MD_SH):
        assert Z3.MULTI_DAY_REASON_MARK in r
    for r in (SD_UP, SD_DN, SD_TURN):
        assert Z3.MULTI_DAY_REASON_MARK not in r


def test_merge_rule_a(monkeypatch):
    """裁定 (a)，结构仿导出表的 13 组（数值合成）。"""
    d = DATES
    tl = _rows(
        # 单日行 + 累计行（累计的 amount 更大、net 符号相反）：只用单日行
        ("000001.SZ", d[1], 30, 100, SD_UP), ("000001.SZ", d[1], -90, 250, MD_UP),
        # 跌幅类：单日 + 累计
        ("000002.SZ", d[1], -20, 80, SD_DN), ("000002.SZ", d[1], 40, 300, MD_DN),
        # 两条完全相同的单日行 + 累计行（上交所写法）：去重为一条
        ("600000.SH", d[2], -10, 200, SD_TURN), ("600000.SH", d[2], -10, 200, SD_UP),
        ("600000.SH", d[2], 70, 500, MD_SH),
        # 只有累计行：bb_* 全部缺失
        ("600001.SH", d[2], 50, 400, MD_SH),
        # 去重后仍有两条数值不同的单日行：取 amount 最大的
        ("000004.SZ", d[3], 12, 60, SD_UP), ("000004.SZ", d[3], -30, 150, SD_TURN))
    b = _attach_with(monkeypatch, tl)
    j = {c: CODES.index(c) for c in ("000001", "000002", "600000", "600001", "000004")}
    assert b["bb_net"][2, j["000001"]] == pytest.approx(0.3) and b["bb_sell_dom"][2, j["000001"]] == 0.0
    assert b["bb_net"][2, j["000002"]] == pytest.approx(-0.25) and b["bb_sell_dom"][2, j["000002"]] == 1.0
    assert b["bb_net"][3, j["600000"]] == pytest.approx(-0.05) and b["bb_sell_dom"][3, j["600000"]] == 1.0
    assert all(np.isnan(b[k][3, j["600001"]]) for k in BB)                 # 含 bb_flag
    assert b["bb_net"][4, j["000004"]] == pytest.approx(-0.2) and b["bb_sell_dom"][4, j["000004"]] == 1.0
    assert int(np.isfinite(b["bb_flag"]).sum()) == 4
    s = b["_stats"]
    assert s["multi_day_rows_dropped"] == 4 and s["identical_single_day_rows_dropped"] == 1
    assert s["only_multi_day_groups"] == 1 and s["groups_out"] == 4
    assert s["multi_distinct_groups"] == {f"000004.SZ|{d[3]}": 2}


# ---------------- 合成器本机加载器 ----------------

def test_combiner_loader_attaches_with_explicit_family(monkeypatch):
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import combiner_run as CR
    import zscan_lib_run as ZL
    seen = {}

    def _load(**kw):
        seen["load"] = kw
        return _base(5)

    monkeypatch.setattr(ZL, "load_base_grid", _load)

    def _attach(base, family):                           # 与 attach_grids 同签名：漏传 family 就 TypeError
        seen["attach"] = family
        base["bb_flag"] = np.zeros((base["T"], base["N"]))

    monkeypatch.setattr(Z3, "attach_grids", _attach)
    b = CR.load_local("combiner_fam_x")
    assert seen["load"]["family"] == "combiner_fam_x" and seen["attach"] == "combiner_fam_x"
    assert "bb_flag" in b
    with pytest.raises(TypeError):
        CR.load_local()                                  # family 没有默认值
