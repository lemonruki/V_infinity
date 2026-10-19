# -*- coding: utf-8 -*-
"""影子前推（vinf/ops/shadow.py）：合成数据测试 + 截断一致性测试。
所有写入都在 tmp_path；A1016 账本只用 tmp_path 下的假账本。"""
import hashlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

import numpy as np
import pytest

import research_engine
import vinf
from vinf.alpha import registry
from vinf.alpha.truncation import truncate_base
from vinf.ops import shadow as SH

FB = 0.00025 + 0.00001 + 0.001               # 2026 买：佣金 + 过户费 + 滑点
FS = 0.00025 + 0.0005 + 0.00001 + 0.001      # 2026 卖：+ 印花税


def test_00_origins(capsys):
    with capsys.disabled():
        print(f"\n[origin] sys.executable={sys.executable}")
        print(f"[origin] vinf.__file__={vinf.__file__}")
        print(f"[origin] research_engine.__file__={research_engine.__file__}")
    root = os.path.normcase(os.path.realpath(_ROOT))
    for f in (vinf.__file__, research_engine.__file__, SH.__file__):
        assert os.path.normcase(os.path.realpath(f)).startswith(root)


# ---------- 合成数据 ----------

CODES = ["600001", "600002", "600003", "000004", "300005", "600006"]
SCORE = [6.0, 5.0, 4.0, 3.0, 9.0, 1.0]


def _hand_base(T=10):
    N = len(CODES)
    import pandas as pd
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-01-05", periods=T)]
    one = np.ones((T, N))
    b = dict(dates=dates, T=T, N=N, codes=np.array(CODES),
             board=np.array([2, 2, 2, 2, 1, 2]),
             ohfq=10 * one, chfq=10 * one, raw_close=10 * one,
             total_mv=200_000 * one, amount=np.tile(SCORE, (T, 1)),
             traded=np.ones((T, N), bool), delist=np.zeros((T, N), bool),
             limit_up_open=np.zeros((T, N), bool),
             st_kind=np.zeros((T, N), np.uint8), s_prefix=np.zeros((T, N), bool))
    return b


def _feat(name, fn, sources=("amount",), lookback=0):
    return registry.Feature(name, "price_volume", "test", tuple(sources), lookback, fn)


@pytest.fixture
def feats(monkeypatch):
    monkeypatch.setitem(registry.REGISTRY, "shd_amt", _feat("shd_amt", lambda v: v["amount"]))
    monkeypatch.setitem(registry.REGISTRY, "shd_neg", _feat("shd_neg", lambda v: -v["amount"]))

    def _mom(v):
        c = v["chfq"]
        out = np.full(c.shape, np.nan)
        out[5:] = c[5:] / c[:-5] - 1
        return out
    monkeypatch.setitem(registry.REGISTRY, "shd_mom5", _feat("shd_mom5", _mom, ("chfq",), 5))

    def _peek(v):                                   # 故意偷看 t+1（截断测试必须抓到）
        c = v["chfq"]
        out = np.full(c.shape, np.nan)
        out[:-1] = c[1:] / c[:-1] - 1
        return out
    monkeypatch.setitem(registry.REGISTRY, "shd_peek", _feat("shd_peek", _peek, ("chfq",), 1))


def _cand(K=3, H=2, feats=(("shd_amt", 1),), cid="S01"):
    return {"id": cid, "K": K, "H": H,
            "features": [{"name": n, "sign": s} for n, s in feats]}


# ---------- 配置 ----------

L1 = [("s4_turn", 1, "strata"), ("s3_hnum", -1, "strata"), ("s1_zha20", -1, "strata"),
      ("a101_088", 1, "library"), ("a101_040", 1, "library"), ("a101_016", 1, "library"),
      ("a101_003", 1, "library"), ("a101_006", 1, "library"), ("a158_MIN5", 1, "library"),
      ("a158_MIN10", 1, "library"), ("a158_QTLD10", 1, "library")]


def test_repo_config_matches_prereg():
    """config/shadow_v1.json 与 SHADOW_PREREG @7742f65 的 v1 表逐项一致；每个因子都能
    从仓库已登记的定义里取到（原样复现）。"""
    cfg, sha = SH.load_config()
    with open(SH.CONFIG_PATH, "rb") as f:
        assert sha == hashlib.sha256(f.read()).hexdigest()
    c = {x["id"]: x for x in cfg["candidates"]}
    assert list(c) == ["F1", "F2", "F3", "C1", "C2a"]
    top = {k: (c[k]["K"], c[k]["H"], [(f["name"], f["sign"], f["source"]) for f in c[k]["features"]])
           for k in ("F1", "F2", "C1", "C2a")}
    assert top == {"F1": (10, 5, [("a191_095", -1, "library")]),
                   "F2": (30, 10, [("a191_095", -1, "library")]),
                   "C1": (30, 10, [("s4_mv", 1, "strata")]),
                   "C2a": (30, 5, [("a158_MAX60", 1, "library")])}
    f3 = c["F3"]
    assert (f3["kind"], f3["H"], f3["cut"], f3["rank_universe"], "K" in f3) == \
        ("pool_filter", 15, 0.10, "all_a", False)
    assert [(f["name"], f["sign"], f["source"]) for f in f3["filters"]] == L1
    for cand in cfg["candidates"]:
        for feat, _ in SH._features_of(cand):
            assert callable(feat.compute)
    assert [f.name for f, _ in SH._features_of(f3)] == [n for n, _, _ in L1]


@pytest.mark.parametrize("bad", [
    {"channel": "research", "candidates": []},
    {"channel": "production_planfill", "candidates": [dict(_cand(), id="../x")]},
    {"channel": "production_planfill", "candidates": [dict(_cand(), modules=["os"])]},
    {"channel": "production_planfill", "candidates": [_cand(feats=(("shd_amt", 0),))]},
    # R-20261019-07 三：不新造合成方式（不接受 weight）
    {"channel": "production_planfill", "candidates": [dict(_cand(), features=[
        {"name": "shd_amt", "sign": 1, "weight": 2.0}])]},
    {"channel": "production_planfill", "candidates": [dict(_cand(), features=[
        {"name": "shd_amt", "sign": 1, "source": "panel"}])]},
    {"channel": "production_planfill", "candidates": [dict(_cand(), kind="other")]},
])
def test_config_rejects(tmp_path, bad):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        SH.load_config(str(p))


# ---------- 选股 ----------

def test_pick_pool_filters(feats):
    b = _hand_base()
    t = 2
    b["st_kind"][t, 5] = 1                     # 600006 ST
    picks, n = SH.pick(b, t, _cand())
    assert [p["code"] for p in picks] == ["600001", "600002", "600003"]   # 300005 非主板
    assert n == 4
    b["s_prefix"][t, 1] = True                 # 600002 S 前缀
    b["raw_close"][t, 0] = 1.9                 # 600001 < 2 元
    assert [p["code"] for p in SH.pick(b, t, _cand())[0]] == ["600003", "000004"]
    b["total_mv"][t, 2] = 99_999               # 600003 < 10 亿
    b["traded"][t, 3] = False                  # 000004 t 日停牌
    assert SH.pick(b, t, _cand())[0] == []


def test_pick_sign_and_multi(feats):
    b = _hand_base()
    assert [p["code"] for p in SH.pick(b, 2, _cand(feats=(("shd_amt", -1),)))[0]] == \
        ["600006", "000004", "600003"]
    # 两个相反特征等权 → 全部并列 → 按代码升序
    picks = SH.pick(b, 2, _cand(K=6, feats=(("shd_amt", 1), ("shd_neg", 1))))[0]
    assert [p["code"] for p in picks] == sorted(c for c in CODES if c != "300005")


def test_r3_multi_feature_equal_weight_pct(feats, monkeypatch):
    """R-20261019-07 三：多特征 = 冻结方向下股票池内截面百分位等权平均。"""
    alt = np.array([3.0, 1.0, 2.0, 5.0, 0.0, 4.0])
    monkeypatch.setitem(registry.REGISTRY, "shd_alt",
                        _feat("shd_alt", lambda v: np.tile(alt, (v["T"], 1))))
    b = _hand_base()
    picks = SH.pick(b, 2, _cand(K=5, feats=(("shd_amt", 1), ("shd_alt", -1))))[0]
    # amt 百分位：600001 1.0, 600002 .8, 600003 .6, 000004 .4, 600006 .2
    # −alt 百分位：600001 .6, 600002 1.0, 600003 .8, 000004 .2, 600006 .4
    got = {p["code"]: p["score"] for p in picks}
    assert got == pytest.approx({"600001": .8, "600002": .9, "600003": .7,
                                 "000004": .3, "600006": .3})
    assert [p["code"] for p in picks] == ["600002", "600001", "600003", "000004", "600006"]


# ---------- 收益 ----------

def _gain(px_out, px_in=10.0):
    return px_out * (1 - FS) / (px_in * (1 + FB)) - 1


def test_r1_unfilled_slot_is_cash(feats):
    """R-20261019-07 一：未成交名额按现金 0、不从均值剔除；批次 = Σ名额/K；报成交率。"""
    b = _hand_base()
    t, H = 2, 2                                # 买 t+1=3 开盘，卖 t+1+H=5 开盘
    b["ohfq"][5, 0] = 12.0                     # 600001 +20%
    b["limit_up_open"][3, 2] = True            # 600003 开盘涨停 → 未成交
    b["traded"][3, 5] = False                  # 600006 t+1 停牌 → 未成交
    r = SH.cohort_path(b, t, H, ["600001", "600003"], 3, b["T"] - 1)   # 第 3 个名额空
    assert r["done"] and r["exit_t"] == 5
    flags = {p["code"]: (p["filled"], p["flag"]) for p in r["per_stock"]}
    assert flags == {"600001": (True, "ok"), "600003": (False, "limit_up_open_t1")}
    assert (r["n_filled"], r["fill_rate"]) == (1, pytest.approx(1 / 3))
    assert r["ret"] == pytest.approx(_gain(12.0) / 3, abs=1e-12)
    # 对照池 5 只（300005 非主板）：600001 +20%、600002/000004 平价、600003/600006 现金；不扣费
    bp = SH.bench_path(b, t, H, b["T"] - 1)
    assert (bp["n_picks"], bp["n_filled"]) == (5, 3)
    assert bp["value"] - 1 == pytest.approx(0.2 / 5, abs=1e-12)


def test_bench_no_fees_candidate_fees():
    """D-SO2-8：对照池不扣费；候选扣费与 A1016 一致（含 stale_exit 的卖出费）。"""
    b = _hand_base(T=32)
    t, H = 2, 2
    b["ohfq"][5, 0] = 12.0
    c = SH.cohort_path(b, t, H, ["600001"], 1, 31)
    assert c["ret"] == pytest.approx(_gain(12.0), abs=1e-12)          # 候选：买卖两侧扣费
    bp = SH.bench_path(b, t, H, 31)
    gross = {p["code"]: p["ret"] for p in bp["per_stock"]}
    assert gross["600001"] == pytest.approx(0.2, abs=1e-12)            # 对照：12/10 − 1
    assert gross["600002"] == 0.0                                      # 平价不扣费 → 正好 0
    # stale_exit：候选扣卖出费，对照不扣
    b["chfq"][4, 1] = 11.0
    b["traded"][5:, 1] = False
    b["ohfq"][5:, 1] = np.nan
    b["chfq"][5:, 1] = np.nan
    s_c = SH.slot_path(b, 1, t, H, 31)
    s_b = SH.slot_path(b, 1, t, H, 31, fees=False)
    assert s_c["flag"] == s_b["flag"] == "stale_exit"
    assert s_c["ret"] == pytest.approx(_gain(11.0), abs=1e-12)
    assert s_b["ret"] == pytest.approx(0.1, abs=1e-12)


def test_r2_exit_suspension_deferred_and_delist(feats):
    """R-20261019-07 二：退出日停牌顺延到第一个可交易日开盘卖，记顺延天数；退市 −1。"""
    b = _hand_base()
    t, H = 2, 2
    b["traded"][5:7, 1] = False                # 600002 退出日 5、6 停牌
    b["ohfq"][5:7, 1] = np.nan
    b["ohfq"][7, 1] = 11.0                     # 7 日开盘可卖
    s = SH.slot_path(b, 1, t, H, 9)
    assert (s["flag"], s["exit_t"], s["defer_days"]) == ("exit_deferred", 7, 2)
    assert s["ret"] == pytest.approx(_gain(11.0), abs=1e-12)
    # 7 日之前还卖不出：批次不结算
    r6 = SH.cohort_path(b, t, H, ["600002"], 1, 6)
    assert not r6["done"] and r6["n_open"] == 1
    assert SH.cohort_path(b, t, H, ["600002"], 1, 7)["done"]
    # 顺延期间退市 → −1
    b["traded"][5:, 3] = False
    b["delist"][7:, 3] = True
    s = SH.slot_path(b, 3, t, H, 9)
    assert (s["flag"], s["exit_t"], s["ret"]) == ("delisted", 7, -1.0)
    # 持有期内退市 → −1
    b2 = _hand_base()
    b2["delist"][4:, 0] = True
    assert SH.slot_path(b2, 0, t, H, 9)["ret"] == -1.0


def test_r7_stale_exit_symmetric(feats, env):
    """R-20261019-07 七：顺延满 20 个交易日仍停牌 → 最近收盘价结算、stale_exit，不追溯；
    候选与对照池同一规则；两者都卖完才结算。"""
    b = _hand_base(T=32)
    t, H = 2, 2                                # 退出日 x=5
    b["chfq"][4, 1] = 11.0
    b["traded"][5:28, 1] = False               # 600002 从 5 停到 27，28 复牌
    b["ohfq"][5:28, 1] = np.nan
    b["chfq"][5:28, 1] = np.nan
    b["ohfq"][28, 1] = 30.0                    # 复牌价不得被追溯
    assert SH.slot_path(b, 1, t, H, 24)["exit_t"] is None          # 顺延 19 日：仍挂着
    s = SH.slot_path(b, 1, t, H, 31)
    assert (s["flag"], s["exit_t"], s["defer_days"]) == ("stale_exit", 25, 20)
    assert s["ret"] == pytest.approx(_gain(11.0), abs=1e-12)
    cand = SH.cohort_path(b, t, H, ["600002"], 1, 31)
    bench = SH.bench_path(b, t, H, 31)
    row = [p for p in bench["per_stock"] if p["code"] == "600002"][0]
    same = ("filled", "flag", "defer_days")                         # 同一停牌规则
    assert {k: row[k] for k in same} == {k: cand["per_stock"][0][k] for k in same}
    assert row["ret"] == pytest.approx(0.1, abs=1e-12)              # 对照不扣费（D-SO2-8）
    assert bench["exit_t"] == cand["exit_t"] == 25
    # 候选（600001）在 5 日卖完，但对照池里 600002 未结 → 批次不结算，直到 25 日
    with open(env["plans"], "a", encoding="utf-8") as f:
        for d in b["dates"][10:]:
            f.write(json.dumps({"date": d, "hash": "h" + d, "targets": []}) + "\n")
    env["base"] = b
    cfg = os.path.join(os.path.dirname(env["cfg"]), "c7.json")
    with open(cfg, "w", encoding="utf-8") as f:
        json.dump({"channel": "production_planfill",
                   "candidates": [_cand(K=1, H=2, feats=(("shd_amt", 1),))]}, f)
    _run(env, b["dates"][2], cfg=cfg)          # 选中 600001（amount 最大的主板股）
    assert _run(env, b["dates"][24], cfg=cfg)["metrics"]["n_settled"] == 0
    assert _run(env, b["dates"][25], cfg=cfg)["metrics"]["n_settled"] == 1
    rets = SH._read_jsonl(os.path.join(env["out"], "S01", "returns.jsonl"))
    assert rets[0]["decision_date"] == b["dates"][2] and rets[0]["exit_date"] == b["dates"][5]


def test_r8_multi_feature_min_coverage(feats, monkeypatch):
    """R-20261019-07 八：至少一半特征有值才参与排名，按有值特征平均。"""
    nan = np.nan
    f2 = np.array([1.0, nan, 3.0, nan, 0.0, 5.0])
    f3 = np.array([2.0, nan, nan, 1.0, 0.0, 4.0])
    monkeypatch.setitem(registry.REGISTRY, "shd_f2",
                        _feat("shd_f2", lambda v: np.tile(f2, (v["T"], 1))))
    monkeypatch.setitem(registry.REGISTRY, "shd_f3",
                        _feat("shd_f3", lambda v: np.tile(f3, (v["T"], 1))))
    b = _hand_base()
    # 三个特征：600002 只有 1 个有值（<1.5）→ 不排名；600003、000004 各 2 个 → 排名
    p3 = SH.pick(b, 2, _cand(K=6, feats=(("shd_amt", 1), ("shd_f2", 1), ("shd_f3", 1))))[0]
    assert sorted(p["code"] for p in p3) == ["000004", "600001", "600003", "600006"]
    sc = {p["code"]: p["score"] for p in p3}
    # 股票池 5 只：amt 百分位 600001 1.0, 600003 .6, 000004 .4, 600006 .2；
    # f2 有值 3 只（600001 1/3, 600003 2/3, 600006 1）；f3 有值 3 只（000004 1/3, 600001 2/3, 600006 1）
    assert sc == pytest.approx({"600001": (1.0 + 1 / 3 + 2 / 3) / 3, "600003": (.6 + 2 / 3) / 2,
                                "000004": (.4 + 1 / 3) / 2, "600006": (.2 + 1 + 1) / 3})
    # 两个特征：1 个有值即达一半 → 600002 参与（只按 amt 百分位）
    p2 = SH.pick(b, 2, _cand(K=6, feats=(("shd_amt", 1), ("shd_f2", 1))))[0]
    assert {p["code"]: p["score"] for p in p2}["600002"] == pytest.approx(.8)


def _f3(universe="all_a", cut=0.2, H=2):
    return {"id": "F3", "kind": "pool_filter", "H": H, "cut": cut, "rank_universe": universe,
            "filters": [{"name": "shd_amt", "sign": 1}, {"name": "shd_alt", "sign": 1}]}


@pytest.fixture
def alt_feat(monkeypatch):
    alt = np.array([3.0, 1.0, 2.0, 5.0, 0.0, 4.0])
    monkeypatch.setitem(registry.REGISTRY, "shd_alt",
                        _feat("shd_alt", lambda v: np.tile(alt, (v["T"], 1))))


@pytest.mark.parametrize("bad", [
    dict(_f3(), K=10),                 # 全池持有，不设 K
    dict(_f3(), cut=0),
    dict(_f3(), rank_universe="main"),
    dict(_f3(), filters=[]),
])
def test_f3_config_rejects(tmp_path, bad):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"channel": "production_planfill", "candidates": [bad]}),
                 encoding="utf-8")
    with pytest.raises(ValueError):
        SH.load_config(str(p))


def test_f3_pool_filter_excludes_union(feats, alt_feat):
    """F3：每个排雷器 sign×值 在排名范围内的百分位 ≤ cut 即剔除，取并集；其余股票池内股票全部持有。"""
    b = _hand_base()
    # all_a（6 只，含创业板 300005）：amount 最低 600006（1/6≤.2）；alt 最低 300005（非主板）
    picks, n = SH.pick(b, 2, _f3("all_a"))
    assert n == 5 and [p["code"] for p in picks] == ["000004", "600001", "600002", "600003"]
    # pool（5 只主板）：amount 最低 600006（.2），alt 最低 600002（.2）
    picks = SH.pick(b, 2, _f3("pool"))[0]
    assert [p["code"] for p in picks] == ["000004", "600001", "600003"]
    # 排名范围只看当天有成交的：600006 停牌 → 不在 all_a，剩 5 只，amount 最低的 000004（.2）被剔除
    b["traded"][2, 5] = False
    assert [p["code"] for p in SH.pick(b, 2, _f3("all_a"))[0]] == ["600001", "600002", "600003"]


def test_f3_nightly_equal_weight_full_list(feats, alt_feat, env):
    """F3 每批等权持有剔除后的全部名单：K = 名单长度，批次收益 = 各名额收益均值（候选扣费）。"""
    b = _rand_base()
    env["base"].update(b)
    cfg = os.path.join(os.path.dirname(env["cfg"]), "f3.json")
    with open(cfg, "w", encoding="utf-8") as f:
        json.dump({"channel": "production_planfill", "candidates": [_f3("all_a")]}, f)
    for i in (2, 5):
        o = _run(env, b["dates"][i], cfg=cfg)
        assert all(s["ok"] for s in o["steps"]), o
    sd = os.path.join(env["out"], "F3")
    pk = SH._read_jsonl(os.path.join(sd, "picks.jsonl"))[0]
    codes = [x["code"] for x in pk["picks"]]
    assert pk["K"] == len(codes) == 4
    r = SH._read_jsonl(os.path.join(sd, "returns.jsonl"))[0]
    cut = truncate_base(b, 5)
    ci = {c: j for j, c in enumerate(CODES)}
    exp = np.mean([SH.slot_path(cut, ci[c], 2, 2, 5)["ret"] for c in codes])
    assert r["K"] == 4 and r["ret"] == pytest.approx(exp, abs=1e-9)


def test_r4_daily_path_compounds_to_cohort_return(feats):
    """批次逐日收益连乘 = 批次净收益（逐日组合的基础）。"""
    b = _rand_base()
    r = SH.cohort_path(b, 2, 3, ["600001", "600002", "000004"], 3, b["T"] - 1)
    assert r["done"]
    assert np.prod([1 + x for _, x in r["daily"]]) - 1 == pytest.approx(r["ret"], abs=1e-12)
    assert [d for d, _ in r["daily"]] == list(range(3, r["exit_t"] + 1))


def _rand_base(seed=3):
    b = _hand_base()
    rng = np.random.default_rng(seed)
    px = 10 * np.cumprod(1 + rng.normal(0, 0.02, (b["T"], b["N"])), axis=0)
    b["ohfq"] = px * (1 + rng.normal(0, 0.005, px.shape))
    b["chfq"] = px.copy()
    b["raw_close"] = px.copy()
    return b


def test_fees_match_engine2():
    from vinf.bt.engine2 import FEE, ExecConfig, fees_at
    fb, fs = SH._fee_rates("20260106", "20260108")
    assert fb == pytest.approx(FEE + fees_at("20260106", "buy")[1] + ExecConfig().slip)
    assert (fb, fs) == (pytest.approx(FB), pytest.approx(FS))


# ---------- 截断一致性 ----------

@pytest.fixture
def synth():
    from synth_base import make_synth_base
    base, _ = make_synth_base(T=80, N=60, seed=11)
    return base


def test_truncation_picks(feats, synth):
    cand = _cand(K=8, feats=(("shd_mom5", 1), ("shd_amt", -1)))
    for t in range(10, synth["T"]):
        assert SH.pick(synth, t, cand) == SH.pick(truncate_base(synth, t), t, cand), t
    ok, _ = __import__("vinf.alpha.truncation", fromlist=["x"]).check_feature(
        registry.get("shd_mom5"), synth)
    assert ok


def test_truncation_catches_lookahead(feats, synth):
    cand = _cand(K=8, feats=(("shd_peek", 1),))
    diff = [t for t in range(10, synth["T"] - 1)
            if SH.pick(synth, t, cand) != SH.pick(truncate_base(synth, t), t, cand)]
    assert diff                                 # 偷看未来的特征一定会被发现


def test_truncation_returns(synth):
    """批次路径（含对照）只用到 t_end 的数据：全量与截断到 t_end 的结果逐字节相同。"""
    H = 5
    codes = [str(c) for c in synth["codes"][:20]]
    for t in range(5, synth["T"] - H - 3, 7):
        for k in (t + 2, t + 1 + H, t + 3 + H):
            full = SH.cohort_path(synth, t, H, codes, 20, k)
            cut = SH.cohort_path(truncate_base(synth, k), t, H, codes, 20, k)
            assert json.dumps(full, sort_keys=True) == json.dumps(cut, sort_keys=True)
            bf, bc = SH.bench_path(synth, t, H, k), SH.bench_path(truncate_base(synth, k), t, H, k)
            assert json.dumps(bf, sort_keys=True) == json.dumps(bc, sort_keys=True)


# ---------- 每晚入口：顺序、隔离、幂等、失败 ----------

def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def env(tmp_path):
    led = tmp_path / "accounts"
    (led / "main_300k").mkdir(parents=True)
    plans = led / "main_300k" / "plans.jsonl"
    b = _hand_base()
    plans.write_text("".join(json.dumps({"date": d, "hash": "h" + d, "targets": []}) + "\n"
                             for d in b["dates"]), encoding="utf-8")
    cfgp = tmp_path / "shadow_cfg.json"
    cfgp.write_text(json.dumps({"channel": "production_planfill",
                                "candidates": [_cand()]}), encoding="utf-8")
    locks = tmp_path / "locks"
    locks.mkdir()
    return dict(led=str(led), plans=str(plans), cfg=str(cfgp), out=str(led / "shadow"),
                locks=str(locks), base=b)


def _run(env, d, loader=None, cfg=None):
    b = env["base"]
    loader = loader or (lambda dd, n: truncate_base(b, b["dates"].index(dd)))
    return SH.run_nightly(d, loader, config_path=cfg or env["cfg"], out_root=env["out"],
                          a1016_ledger_root=env["led"], lock_dir=env["locks"],
                          now_iso="2026-01-01T00:00:00+08:00")


def _files(root):
    return sorted(os.path.relpath(os.path.join(r, f), root)
                  for r, _, fs in os.walk(root) for f in fs)


def test_empty_config_noop(tmp_path, env):
    called = []
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"channel": "production_planfill", "candidates": []}),
                     encoding="utf-8")
    out = SH.run_nightly("20260107", lambda *a: called.append(a), config_path=str(empty),
                         out_root=env["out"], a1016_ledger_root=env["led"],
                         lock_dir=env["locks"], now_iso="x")
    assert called == [] and not os.path.exists(env["out"])
    assert all(s["ok"] for s in out["steps"]) and out["metrics"]["n_candidates"] == 0


def test_nightly_pick_settle_idempotent(feats, env):
    b = env["base"]
    before = _sha(env["plans"])
    o1 = _run(env, b["dates"][2])
    assert all(s["ok"] for s in o1["steps"]), o1
    o2 = _run(env, b["dates"][5])               # t=2、H=2 的批次在 t=5 到期
    assert all(s["ok"] for s in o2["steps"]), o2
    assert o2["metrics"]["n_settled"] == 1
    o3 = _run(env, b["dates"][5])               # 重跑：不重复
    assert o3["metrics"]["n_settled"] == 0 and o3["metrics"]["n_picked"] == 0
    assert all(s["ok"] for s in o3["steps"])
    sd = os.path.join(env["out"], "S01")
    picks = SH._read_jsonl(os.path.join(sd, "picks.jsonl"))
    rets = SH._read_jsonl(os.path.join(sd, "returns.jsonl"))
    assert [p["decision_date"] for p in picks] == [b["dates"][2], b["dates"][5]]
    assert picks[0]["a1016_plan_hash"] == "h" + b["dates"][2]
    assert [r["decision_date"] for r in rets] == [b["dates"][2]]
    assert (rets[0]["entry_date"], rets[0]["exit_date"]) == (b["dates"][3], b["dates"][5])
    # A1016 账本一个字节不变；账本目录下只多出 shadow\S01 下的文件
    assert _sha(env["plans"]) == before
    assert _files(env["led"]) == sorted(
        [os.path.join("main_300k", "plans.jsonl")]
        + [os.path.join("shadow", "S01", f)
           for f in ("picks.jsonl", "returns.jsonl", "daily.jsonl", "phases.json")])


def test_r4_overlap_daily_mean_and_phases(feats, env):
    """R-20261019-07 四：每批独立记账；某日组合收益 = 当日在持批次日收益等权平均；
    另报各起始相位。"""
    b = _rand_base()
    env["base"].update(b)
    H, idx = 2, range(2, b["T"])
    for i in idx:
        o = _run(env, b["dates"][i])
        assert all(s["ok"] for s in o["steps"]), o
    sd = os.path.join(env["out"], "S01")
    picks = SH._read_jsonl(os.path.join(sd, "picks.jsonl"))
    assert [p["phase"] for p in picks] == [(i - 2) % H for i in idx]
    daily = SH._read_jsonl(os.path.join(sd, "daily.jsonl"))
    assert [d["date"] for d in daily] == b["dates"][3:]
    for row in daily:
        k = b["dates"].index(row["date"])
        cut = truncate_base(b, k)
        rs, bs = [], []
        for p in picks:
            t = b["dates"].index(p["decision_date"])
            if t >= k:
                continue
            cp = SH.cohort_path(cut, t, H, [x["code"] for x in p["picks"]], 3, k)
            day = dict(cp["daily"])
            if k in day:
                rs.append(day[k])
                bs.append(dict(SH.bench_path(cut, t, H, k)["daily"]).get(k, 0.0))
        assert row["n_cohorts"] == len(rs) and len(rs) >= 1
        assert row["ret"] == pytest.approx(np.mean(rs), abs=1e-9)
        assert row["bench_ret"] == pytest.approx(np.mean(bs), abs=1e-9)
    assert max(r["n_cohorts"] for r in daily) == H + 1   # 重叠：建仓日与上批卖出日同日
    rets = SH._read_jsonl(os.path.join(sd, "returns.jsonl"))
    with open(os.path.join(sd, "phases.json"), encoding="utf-8") as f:
        ph = json.load(f)["phases"]
    for p in ("0", "1"):
        mine = [r for r in rets if r["phase"] == int(p)]
        assert ph[p]["n_cohorts"] == len(mine) >= 2
        assert ph[p]["cum_ret"] == pytest.approx(np.prod([1 + r["ret"] for r in mine]) - 1)
        assert ph[p]["cum_excess"] == pytest.approx(
            ph[p]["cum_ret"] - (np.prod([1 + r["bench_ret"] for r in mine]) - 1))


def test_r5_conftest_whitelists_shadow():
    """R-20261019-07 五：生产 ALERTS 白名单含 shadow。"""
    with open(os.path.join(_ROOT, "tests", "conftest.py"), encoding="utf-8") as f:
        src = f.read()
    block = src[src.index("_PROD_JOBS = {"):]
    assert '"shadow"' in block[:block.index("}")]


def test_r6_config_lf_and_gitattributes():
    """R-20261019-07 六：配置按 LF 字节算 sha；.gitattributes 防 CRLF。"""
    with open(os.path.join(_ROOT, ".gitattributes"), encoding="utf-8") as f:
        assert "config/*.json text eol=lf" in [ln.strip() for ln in f]
    with open(SH.CONFIG_PATH, "rb") as f:
        raw = f.read()
    assert b"\r" not in raw
    assert SH.load_config()[1] == hashlib.sha256(raw).hexdigest()


def test_gate_requires_a1016_plan(feats, env):
    called = []
    env["base"]["dates"].append("20260119")    # 账本里没有这天的计划
    o = _run(env, "20260119", loader=lambda *a: called.append(a))
    assert not o["steps"][0]["ok"] and called == [] and not os.path.exists(env["out"])
    open(os.path.join(env["locks"], "plan.lock"), "w").close()
    o = _run(env, env["base"]["dates"][2], loader=lambda *a: called.append(a))
    assert "plan.lock" in o["steps"][0]["error"] and called == []


def test_failure_only_reported(feats, env, monkeypatch):
    before = _sha(env["plans"])

    def boom(v):
        raise RuntimeError("feature exploded")
    monkeypatch.setitem(registry.REGISTRY, "shd_amt", _feat("shd_amt", boom))
    o = _run(env, env["base"]["dates"][2])     # 不抛异常
    bad = [s for s in o["steps"] if not s["ok"]]
    assert [s["name"] for s in bad] == ["candidate:S01"] and "exploded" in bad[0]["error"]
    o = _run(env, env["base"]["dates"][2], loader=lambda *a: 1 / 0)
    assert o["steps"][-1]["name"] == "load_base" and not o["steps"][-1]["ok"]
    assert _sha(env["plans"]) == before
    assert not os.path.exists(os.path.join(env["out"], "S01", "picks.jsonl"))


def test_existing_different_picks_not_overwritten(feats, env):
    d = env["base"]["dates"][2]
    _run(env, d)
    p = os.path.join(env["out"], "S01", "picks.jsonl")
    before = _sha(p)
    env["base"]["amount"][2, 0] = -100          # 当日名单变了
    o = _run(env, d)
    assert not [s for s in o["steps"] if s["name"] == "pick:S01"][0]["ok"]
    assert _sha(p) == before


# ---------- 守卫改动（红线第 4 条）：PITGrids 生产通道例外 ----------

def _log_lines():
    from vinf.research import protocol as P
    if not os.path.isfile(P.UNSEAL_LOG_P):
        return []
    with open(P.UNSEAL_LOG_P, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


@pytest.fixture
def fake_pit(monkeypatch):
    """替身 PITGrids：构造时调用真实的 s10_guard（调用栈从 jobs._shadow_add_grids 进来），
    网格方法返回合成值。"""
    from vinf.data import pit_grids as PG
    guard = PG.s10_guard

    class FakePG:
        def __init__(self, con, dates, codes, *, family):
            guard(family, dates[0], dates[-1])
            self.shape = (len(dates), len(codes))

        def _g(self, *names):
            return {n: np.ones(self.shape) for n in names}

        def daily_hl(self):
            return self._g("raw_high", "raw_low")

        def daily_vol(self):
            return self._g("raw_vol")

        def daily_basic(self, cols):
            return self._g(*cols)

        def limit_touch(self):
            return self._g("touch_lu")

        def holder_number(self):
            return self._g("holder_num_chg")
    monkeypatch.setattr(PG, "PITGrids", FakePG)


def test_guard_production_call_allowed_and_logged(fake_pit):
    from vinf.ops import jobs
    b = _hand_base()                                    # 2026-01-05..2026-01-16，早于当天
    before = len(_log_lines())
    out = jobs._shadow_add_grids(b, con=None)
    assert {"raw_high", "raw_low", "raw_vol", "turnover_rate", "touch_lu",
            "holder_num_chg"} <= set(out)
    new = _log_lines()[before:]
    assert len(new) == 1
    assert (new[0]["study"], new[0]["purpose"], new[0]["range"], new[0]["segments"]) == \
        ("production_planfill", "production_pit_grids", [b["dates"][0], b["dates"][-1]], ["2026+"])


def test_guard_research_call_refused(fake_pit):
    from vinf.data import pit_grids as PG
    from vinf.research.protocol import ResearchSealedError
    before = len(_log_lines())
    with pytest.raises(ResearchSealedError):
        PG.s10_guard("production_planfill", "20260105", "20260116")   # 调用栈里没有生产文件
    with pytest.raises(ResearchSealedError):
        PG.PITGrids(None, ["20260105", "20260106"], ["600001"], family="production_planfill")
    assert len(_log_lines()) == before


def test_guard_production_end_after_today_refused(fake_pit):
    from vinf.ops import jobs
    from vinf.research.protocol import ResearchSealedError
    b = _hand_base()
    b["dates"] = b["dates"][:-1] + ["20991231"]
    before = len(_log_lines())
    with pytest.raises(ResearchSealedError, match="晚于当天"):
        jobs._shadow_add_grids(b, con=None)
    assert len(_log_lines()) == before


def test_guard_production_still_guards_2016_2019(fake_pit):
    from vinf.ops import jobs
    from vinf.research.protocol import ResearchSealedError
    b = _hand_base()
    b["dates"] = ["20190102"] + b["dates"][1:]
    with pytest.raises(ResearchSealedError):
        jobs._shadow_add_grids(b, con=None)


def test_job_registered_without_schedule(monkeypatch):
    from vinf.ops import jobs
    assert jobs.JOBS["shadow"].schedule == {}
    assert jobs.JOBS["shadow"].fn is jobs.job_shadow
    seen = {}
    monkeypatch.setattr(SH, "run_nightly",
                        lambda d, loader: seen.update(d=d, loader=loader) or {"steps": []})
    jobs.job_shadow({})
    assert seen["loader"] is jobs._shadow_load_base and len(seen["d"]) == 8
