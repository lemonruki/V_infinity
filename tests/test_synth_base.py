# -*- coding: utf-8 -*-
"""C2：合成 base 与真实口径一致（docs/SCHEMA.md 第三节 + load_base / augment_base 的公式），
且覆盖停牌、涨跌停、ST、退市、新股、S 前缀、除权等情形。"""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_base import make_synth_base, board_of  # noqa: E402

from vinf.alpha import evaluate as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def sb():
    return make_synth_base(T=600, N=200, seed=11)


def _schema_keys():
    with open(os.path.join(ROOT, "docs", "SCHEMA.md"), encoding="utf-8") as f:
        sec = f.read().split("## 三、", 1)[1].split("## 四、", 1)[0]
    keys = set()
    for ln in sec.splitlines():
        m = re.match(r"^\|\s*([^|]+?)\s*\|", ln)
        if not m or m.group(1) in ("键", "---"):
            continue
        keys |= {k.strip() for k in re.split(r"[/,]", m.group(1)) if k.strip()}
    return keys


# ---------- 键、形状、类型、单位 ----------

def test_keys_match_schema_exactly(sb):
    base, _ = sb
    assert set(base) == _schema_keys()


def test_shapes_and_dtypes(sb):
    base, _ = sb
    T, N = base["T"], base["N"]
    assert len(base["dates"]) == T and base["dates"] == sorted(base["dates"])
    assert all(len(d) == 8 and d.isdigit() for d in base["dates"])
    codes = list(base["codes"])
    assert len(codes) == N and codes == sorted(codes) and len(set(codes)) == N
    assert all(len(c) == 6 and c.isdigit() for c in codes)
    assert not any(c[:1] in ("4", "8") or c[:2] == "92" for c in codes)      # 无北交所
    for k in ("ohfq", "chfq", "dn_h", "raw_open", "raw_close", "amount", "total_mv"):
        assert base[k].shape == (T, N) and base[k].dtype == np.float64, k
    for k in ("one_word_up", "one_word_dn", "close_lu", "close_ld", "traded", "delist",
              "st", "s_prefix", "limit_up_open", "open_le_dn"):
        assert base[k].shape == (T, N) and base[k].dtype == bool, k
    assert base["st_kind"].dtype == np.uint8 and set(np.unique(base["st_kind"])) <= {0, 1, 2}
    assert base["board"].shape == (N,)
    assert list(base["board"]) == [board_of(c) for c in codes]
    assert set(base["dl_map"]) == set(codes)


def test_units(sb):
    base, tr = sb
    amt, mv, c = base["amount"], base["total_mv"], base["raw_close"]
    assert 1e6 < np.nanmedian(amt) < 1e9                 # 元（千元已 ×1000）
    assert 1e4 < np.nanmedian(mv) < 1e7                  # 万元（1 亿 ~ 1000 亿）
    assert 1.0 < np.nanmedian(c) < 200.0                 # 元/股
    # 后复权 = 原价 × 当日复权因子（开盘、收盘、跌停价同一因子）
    af = tr["adj_factor"]
    ok = base["traded"]
    np.testing.assert_allclose(base["chfq"][ok], (c * af)[ok])
    np.testing.assert_allclose(base["ohfq"][ok], (base["raw_open"] * af)[ok])
    m = np.isfinite(tr["down_limit"])
    np.testing.assert_allclose(base["dn_h"][m], (tr["down_limit"] * af)[m])
    assert (af[np.isfinite(af)] >= 1.0).all()
    # 价格按分取整
    v = c[np.isfinite(c)]
    assert np.allclose(v, np.round(v, 2))


# ---------- 旗标口径（与 load_base 同一套公式）与涨跌停 ----------

def test_flags_follow_load_base_formulas(sb):
    base, tr = sb
    o, c, h, l = base["raw_open"], base["raw_close"], tr["high"], tr["low"]
    up, dn = tr["up_limit"], tr["down_limit"]
    fin = np.isfinite
    lu = fin(o) & fin(up) & (o >= up)
    assert (base["limit_up_open"] == lu).all()
    assert (base["one_word_up"] == (lu & (o == h) & (h == l))).all()
    assert (base["one_word_dn"] == (fin(o) & fin(h) & fin(l) & fin(dn)
                                    & (o == h) & (h == l) & (l == dn))).all()
    assert (base["close_lu"] == (fin(c) & fin(up) & (c >= up))).all()
    assert (base["close_ld"] == (fin(c) & fin(dn) & (c <= dn))).all()
    assert (base["open_le_dn"] == (fin(o) & fin(dn) & (o <= dn))).all()
    assert (base["traded"] == (fin(o) & fin(c))).all()


def test_prices_within_limits_and_ohlc_order(sb):
    base, tr = sb
    o, c, h, l = base["raw_open"], base["raw_close"], tr["high"], tr["low"]
    up, dn = tr["up_limit"], tr["down_limit"]
    m = np.isfinite(up)
    for x in (o, c, h, l):
        assert (x[m] <= up[m] + 1e-9).all() and (x[m] >= dn[m] - 1e-9).all()
    t = base["traded"]
    assert (h[t] >= np.maximum(o, c)[t] - 1e-9).all()
    assert (l[t] <= np.minimum(o, c)[t] + 1e-9).all()


def test_limit_width_by_board_and_st(sb):
    """涨跌幅：主板 10%、ST 5%、创业板/科创板 20%（新股首日 / 前 5 日除外）。"""
    base, tr = sb
    up, c = tr["up_limit"], base["raw_close"]
    N = base["N"]
    ex = {(k, j) for j, k, *_ in base["dividends"]}     # 除权日的前收是除权后价格，跳过
    seen = {"main": 0, "st": 0, "gem_star": 0}
    for j in range(N):
        days = np.where(base["traded"][:, j])[0]
        for a, b in zip(days[6:-1], days[7:]):          # 跳过上市头几天；相邻两个交易日（中间可隔停牌）
            pre = c[a, j]
            if not np.isfinite(up[b, j]) or any((k, j) in ex for k in range(a + 1, b + 1)):
                continue
            pct = round(up[b, j] / pre - 1, 2)
            if base["st"][b, j]:
                assert pct == pytest.approx(0.05, abs=0.011); seen["st"] += 1
            elif base["board"][j] == 2:
                assert pct == pytest.approx(0.10, abs=0.011); seen["main"] += 1
            else:
                assert pct == pytest.approx(0.20, abs=0.011); seen["gem_star"] += 1
    assert all(v > 0 for v in seen.values()), seen


def test_limit_events_present(sb):
    base, tr = sb
    assert base["one_word_up"].any() and base["one_word_dn"].any()
    assert (base["limit_up_open"] & ~base["one_word_up"]).any()      # 开盘涨停后打开
    assert base["close_lu"].any() and base["close_ld"].any()
    # 一字跌停当天开盘就在跌停价：open_le_dn 必为真
    assert (base["open_le_dn"] | ~base["one_word_dn"]).all()
    # 一字涨停的成交额明显缩小
    assert np.nanmedian(base["amount"][base["one_word_up"]]) < 0.2 * np.nanmedian(base["amount"])


# ---------- 停牌、新股、退市、ST、S 前缀 ----------

def test_suspension_rows_empty(sb):
    base, tr = sb
    assert tr["susp_spells"]
    for j, a, b in tr["susp_spells"]:
        assert not base["traded"][a:b, j].any()
        for k in ("raw_open", "raw_close", "ohfq", "chfq", "amount", "total_mv"):
            assert np.isnan(base[k][a:b, j]).all(), k


def test_ipo_no_data_before_listing(sb):
    base, tr = sb
    assert tr["ipo"]
    for j in tr["ipo"]:
        k = tr["list_t"][j]
        assert k > 0 and not base["traded"][:k, j].any()
        assert np.isnan(base["chfq"][:k, j]).all()
        first = k + int(np.argmax(base["traded"][k:, j]))
        if board_of(base["codes"][j]) == 2:             # 主板新股首日 +44% / −36%
            ratio = tr["up_limit"][first, j] / tr["down_limit"][first, j]
            assert ratio == pytest.approx(1.44 / 0.64, rel=0.02)
        else:                                           # 创业板/科创板前 5 日不设涨跌停
            assert np.isnan(tr["up_limit"][first, j])


def test_delisting_point_in_time(sb):
    base, tr = sb
    dl = base["delist"]
    assert tr["delisted"] and tr["delisted_before"]
    # 状态网格：一旦 True 就保持 True，不回填过去
    assert (np.diff(dl.astype(int), axis=0) >= 0).all()
    for j in tr["delisted"]:
        k = tr["delist_t"][j]
        code = str(base["codes"][j])
        assert base["dl_map"][code] == base["dates"][k]
        assert dl[k:, j].all() and not dl[:k, j].any()
        assert not base["traded"][k:, j].any()
        assert (base["st_kind"][max(0, k - 60):k, j] == 2).all()     # 退市前 *ST
    for j in tr["delisted_before"]:
        assert dl[:, j].all() and not base["traded"][:, j].any()
        assert base["dl_map"][str(base["codes"][j])] < base["dates"][0]
    others = set(range(base["N"])) - set(tr["delisted"]) - set(tr["delisted_before"])
    assert all(base["dl_map"][str(base["codes"][j])] == "" for j in others)


def test_st_and_s_prefix(sb):
    base, tr = sb
    assert (base["st"] == (base["st_kind"] > 0)).all()
    assert base["st"].any() and (base["st_kind"] == 1).any() and (base["st_kind"] == 2).any()
    assert tr["s_prefix_stocks"]
    for j in tr["s_prefix_stocks"]:
        assert base["board"][j] == 2
        col = base["s_prefix"][:, j]
        assert col[0] and not col[-1]                    # 样本前段才有 S 前缀
    assert not (base["s_prefix"] & base["st"]).any()


def test_dividends_match_augment_base_shape_and_hfq_continuity(sb):
    base, tr = sb
    divs = base["dividends"]
    assert divs and divs == sorted(divs, key=lambda x: (x[1], x[0]))
    assert any(bo > 0 for _, _, _, bo, _ in divs)
    af = tr["adj_factor"]
    for j, k, cash, bo, co in divs:
        assert isinstance(j, int) and isinstance(k, int)
        assert cash > 0 or bo > 0 or co > 0
        assert af[k, j] > af[k - 1, j]                   # 除权日复权因子跳升
    # 后复权收益不受除权影响：除权日 chfq 的跳动幅度在涨跌停以内
    for j, k, cash, bo, co in divs:
        prev = np.where(base["traded"][:k, j])[0]
        if len(prev) and base["traded"][k, j] and k - prev[-1] == 1:
            r = base["chfq"][k, j] / base["chfq"][prev[-1], j] - 1
            assert abs(r) < 0.25


def test_low_price_and_small_cap_exist(sb):
    base, tr = sb
    assert tr["low_px"] and tr["small_cap"]
    assert (base["raw_close"][:, tr["low_px"]][base["traded"][:, tr["low_px"]]] < 2.0).any()
    assert (base["total_mv"] < 1e5).any()


# ---------- 与研究框架的衔接 ----------

def test_clean_head_is_event_free_main_board(sb):
    base, tr = sb
    n = tr["clean_head"]
    assert n > 0
    assert (base["board"][:n] == 2).all()
    u = E.default_universe(base)
    for j in range(n):
        assert base["traded"][:, j].all() and not base["delist"][:, j].any()
        assert not base["st"][:, j].any() and not base["s_prefix"][:, j].any()
        assert u[:, j].all(), j


def test_default_universe_excludes_every_event_type(sb):
    base, tr = sb
    u = E.default_universe(base)
    assert not u[:, base["board"] != 2].any()            # 只要主板
    assert not u[base["st"]].any()
    assert not u[base["s_prefix"]].any()
    assert not u[~base["traded"]].any()
    assert not u[base["delist"]].any()
    assert not u[np.nan_to_num(base["raw_close"], nan=0.0) < 2.0].any()
    assert not u[np.nan_to_num(base["total_mv"], nan=0.0) < 1e5].any()
    assert u.sum(axis=1).min() >= 0.4 * (base["board"] == 2).sum()   # 每天仍有足够截面


def test_forward_returns_entry_and_delist_rules_on_synth(sb):
    """真实规则在合成事件上生效：入场开盘涨停 → NaN；持有期内退市 → −1。"""
    base, tr = sb
    h = 5
    f = E.forward_returns(base, h)
    lu = base["limit_up_open"]
    T = base["T"]
    ts, js = np.where(lu[1: T - h])
    assert len(ts)
    assert np.isnan(f[ts, js]).all()
    hit = 0
    for j in tr["delisted"]:
        k = tr["delist_t"][j]
        for t in range(max(0, k - h - 1), k - 1):
            if base["traded"][t + 1, j] and not lu[t + 1, j]:
                assert f[t, j] == -1.0
                hit += 1
    assert hit > 0


def test_deterministic_by_seed():
    a, _ = make_synth_base(T=80, N=30, seed=3)
    b, _ = make_synth_base(T=80, N=30, seed=3)
    c, _ = make_synth_base(T=80, N=30, seed=4)
    for k in ("raw_close", "amount", "total_mv"):
        np.testing.assert_array_equal(a[k], b[k])
    assert list(a["codes"]) == list(b["codes"])
    assert not np.array_equal(np.nan_to_num(a["raw_close"]), np.nan_to_num(c["raw_close"]))
