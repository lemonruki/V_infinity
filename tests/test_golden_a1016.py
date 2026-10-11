# -*- coding: utf-8 -*-
"""R030-2 A1016 黄金测试：
1) 绝对基准：平台端口复现 runner 留存 tgt_doc（可复现的 4 个，数据版本见 a1016_port 模块头）；
2) 语义手算：每因子独立非空排名、<300 跳过、a101_6 缺值仍得分、同分按行序；
3) builtin.a1016_signal 与端口一致。

不可复现基准（数据已被 v2.20261004_prod 回填重写、原件未留备份）：20260924 f0b15870、
20260928 f251beca、20260930 7fd7734e —— 详见 logs/21_a1016_golden_*.log。
"""
import io, sys, os, json, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf.strategies.a1016_port import (scores_from_grid, target_from_scores, tgt_doc,
                                        target_hash, is_bj, FACTORS7)
from vinf.strategies.builtin import a1016_signal
from vinf.strategies.registry import SignalContext

LT = "file:D:/stockdb/gpt279/factor_library_longterm.db?mode=ro"

# (date, table, hash, ref_path, ref_key, 基准生成时的截面 ver) —— 4 个可复现绝对基准。
# REVIEW_032：黄金基准绑定截面 ver；ver 变化 → skip("数据版本已变、基准需重生成")。
# 哈希比对用基准文件内嵌名称（同一名称文件语义的近似）；主判据=代码/得分/权重逐项相等。
ANCHORS = [
    ("20251231", "factor_daily_v2", "5c9ebd99e89627c5",
     r"D:\stockdb\vinf_report\daily\v∞Forward监控日报_20251231.json", "tomorrow_target",
     "v2.20261004_prod"),
    ("20260630", "factor_daily_v2", "16b18864b499a474",
     r"D:\stockdb\vinf_report\daily\v∞Forward监控日报_20260630.json", "tomorrow_target",
     "v2.20261004_prod"),
    ("20260930", "factor_daily_v2_bak_0929fix", "6615ce3c239df839",
     r"D:\stockdb\gpt405\A12_20261004_0505\t_v2\OUT_p1_clean\GPT286_REB3_TARGET_DAILY\20260930_target.json",
     "positions", "v2.20261004_prod"),
    ("20260930", "factor_daily_v2", "133c703ac52e77c1",
     r"D:\stockdb\gpt405\R30_golden_20261005_1625\target_20260930.json", "positions",
     "v2.volfix0929.20261005"),
]

@pytest.fixture(scope="module")
def grids():
    try:
        con = sqlite3.connect(LT, uri=True)
    except sqlite3.Error:
        pytest.skip("gpt279 factor_library_longterm.db 不可读")
    con.execute("PRAGMA busy_timeout=60000")
    out = {}
    vers = {}
    for tbl, dates in [("factor_daily_v2", sorted({a[0] for a in ANCHORS if a[1] == "factor_daily_v2"})),
                       ("factor_daily_v2_bak_0929fix", sorted({a[0] for a in ANCHORS if a[1] != "factor_daily_v2"}))]:
        q = ",".join("?" * len(dates))
        df = pd.read_sql_query(
            f"SELECT date, code, {','.join(FACTORS7)} FROM [{tbl}] WHERE date IN ({q})", con,
            params=dates)
        for d in dates:
            vs = [r[0] for r in con.execute(
                f"SELECT DISTINCT ver FROM [{tbl}] WHERE date=?", (d,)).fetchall()]
            vers[(str(d), tbl)] = vs
        for d, g in df.groupby("date", sort=False):
            g = g.set_index("code", drop=True)
            for c in FACTORS7:
                g[c] = pd.to_numeric(g[c], errors="coerce")
            out[(str(d), tbl)] = g[FACTORS7]
    con.close()
    out_vers = vers
    return out, out_vers


def _ver_ok(grids_vers, date, table, exp_ver):
    """REVIEW_032：截面 ver 与基准生成时一致才比对，否则报数据版本已变。"""
    got = grids_vers.get((date, table), [])
    if got != [exp_ver]:
        pytest.skip(f"数据版本已变、基准需重生成: {date}/{table} ver={got} 基准ver={exp_ver}")


@pytest.mark.parametrize("date,table,exp_h,ref_p,ref_key,exp_ver", ANCHORS,
                         ids=[a[2][:8] for a in ANCHORS])
def test_anchor(grids, date, table, exp_h, ref_p, ref_key, exp_ver):
    grids_data, grids_vers = grids
    _ver_ok(grids_vers, date, table, exp_ver)
    with open(ref_p, encoding="utf-8") as _fh:
        ref = json.load(_fh)[ref_key]
    ref_triples = [(x["code"], x["score"], x["target_weight"]) for x in ref]
    ref_names = {x["code"]: x.get("name", "") for x in ref}
    fg = grids_data[(date, table)]
    score = scores_from_grid(fg)
    assert score is not None, f"{date}/{table} 门槛未过"
    tgt = target_from_scores(score)
    assert tgt == ref_triples, "前 20 三元组与基准不一致"
    assert target_hash(tgt_doc(tgt, ref_names)) == exp_h


@pytest.mark.parametrize("date,table,exp_h,ref_p,ref_key,exp_ver", ANCHORS,
                         ids=["sig-" + a[2][:8] for a in ANCHORS])
def test_builtin_matches_anchor(grids, date, table, exp_h, ref_p, ref_key, exp_ver):
    """builtin.a1016_signal 与端口在同一截面上产出相同的 tgt。"""
    grids_data, grids_vers = grids
    _ver_ok(grids_vers, date, table, exp_ver)
    with open(ref_p, encoding="utf-8") as _fh:
        ref = json.load(_fh)[ref_key]
    ref_triples = [(x["code"], x["score"], x["target_weight"]) for x in ref]
    fg = grids_data[(date, table)]
    res = a1016_signal(SignalContext(date=date, factor_grid=fg, codes=list(fg.index)))
    assert res.metadata.get("gate") == "pass"
    assert target_from_scores(res.candidates) == ref_triples


# ---------------- 语义手算（无 DB） ----------------
def _ref_loop(fg, _min=300):
    """runner 逐字循环版（独立实现，供对照）。fg: index=code。"""
    items = [(str(c_), tuple(None if pd.isna(v) else float(v) for v in row))
             for c_, row in zip(fg.index, fg[FACTORS7].to_numpy())]
    items = [(c_, fv) for c_, fv in items if not is_bj(c_)]
    if len(items) < _min:
        return None
    comp = {}

    def acc(k, invert=False):
        idx_ok = [i for i, v in enumerate([fv[k] for _, fv in items]) if v is not None]
        if len(idx_ok) < _min:
            return False
        vals = [items[i][1][k] for i in idx_ok]
        order = sorted(range(len(vals)), key=lambda j: vals[j])
        rk = [0.0] * len(vals)
        for pos, j in enumerate(order):
            rk[j] = pos / (len(vals) - 1) if len(vals) > 1 else 0
        for j, i in enumerate(idx_ok):
            comp[i] = comp.get(i, 0.0) + ((1 - rk[j]) if invert else rk[j])
        return True

    if not acc(0):
        return None
    for k in range(1, 7):
        acc(k, invert=True)
    full = sorted(((comp[i] / 7, items[i][0]) for i in comp), reverse=True)[:20]
    ws = [max(1e-6, s_ - 0.5) for s_, _ in full]
    tw = sum(ws)
    return [(c_, round(s_, 5), round(w / tw, 6)) for (s_, c_), w in zip(full, ws)]


def _syn_grid(n=400, seed=7):
    rng = np.random.default_rng(seed)
    fg = pd.DataFrame(rng.random((n, 7)), columns=FACTORS7)
    fg.index = [f"{600000 + i:06d}" for i in range(n)]
    return fg


def test_semantics_factor_skip_and_partial_null():
    """ret63 非空<_min → 整列跳过；a101_6 为空的股票仍计其余 6 项。"""
    fg = _syn_grid()
    fg.loc[fg.index[:101], "ret63"] = np.nan          # 299 非空 <300 → 跳过
    fg.loc[fg.index[5], "a101_6"] = np.nan            # 该股仍应得分（6 项/7）
    exp = _ref_loop(fg)
    assert exp is not None
    got = target_from_scores(scores_from_grid(fg))
    assert got == exp
    # 跳过列的影响：与手工把该列全置 NaN 的结果一致
    fg2 = fg.copy()
    fg2["ret63"] = np.nan
    assert target_from_scores(scores_from_grid(fg2)) == got


def test_semantics_gates():
    fg = _syn_grid(n=299)
    assert scores_from_grid(fg) is None               # 截面<300
    fg = _syn_grid(n=400)
    fg.loc[fg.index[:101], "a101_6"] = np.nan         # a101_6 非空 299<300 → 无信号
    assert scores_from_grid(fg) is None
    fg = _syn_grid(n=400)                             # 重新生成（避免上一行残留）
    fg.loc[fg.index[:100], "a101_6"] = np.nan         # 300 非空 → 有信号（边界含 300）
    assert scores_from_grid(fg) is not None


def test_semantics_bj_excluded_and_tie_row_order():
    fg = _syn_grid(n=400, seed=11)
    fg.index = [f"{430000 + i:06d}" for i in range(400)]   # 全部 4 开头=北交所
    assert scores_from_grid(fg) is None
    fg = _syn_grid(n=400, seed=13)
    fg.loc["600000", FACTORS7] = fg.loc["600001", FACTORS7].to_numpy()  # 完全同值
    exp = _ref_loop(fg)
    got = target_from_scores(scores_from_grid(fg))
    assert got == exp                                 # 同值并列按行序（600000 在前）


def test_builtin_min_param():
    fg = _syn_grid(n=5)
    res = a1016_signal(SignalContext(date="20260101", factor_grid=fg, codes=list(fg.index)), _min=5)
    assert res.metadata.get("gate") == "pass" and len(res.candidates) == 5
    res2 = a1016_signal(SignalContext(date="20260101", factor_grid=fg, codes=list(fg.index)), _min=6)
    assert res2.metadata.get("gate") == "fail"
