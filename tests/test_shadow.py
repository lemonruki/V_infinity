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
    dates = [f"202601{d:02d}" for d in (5, 6, 7, 8, 9, 12, 13, 14, 15, 16)][:T]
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
            "features": [{"name": n, "sign": s, "weight": 1.0} for n, s in feats]}


# ---------- 配置 ----------

def test_repo_config_frozen_empty():
    cfg, sha = SH.load_config()
    assert cfg["candidates"] == [] and cfg["channel"] == "production_planfill"
    with open(SH.CONFIG_PATH, "rb") as f:
        assert sha == hashlib.sha256(f.read()).hexdigest()


@pytest.mark.parametrize("bad", [
    {"channel": "research", "candidates": []},
    {"channel": "production_planfill", "candidates": [dict(_cand(), id="../x")]},
    {"channel": "production_planfill", "candidates": [dict(_cand(), modules=["os"])]},
    {"channel": "production_planfill", "candidates": [_cand(feats=(("shd_amt", 0),))]},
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


# ---------- 收益 ----------

def test_cohort_returns_hand(feats):
    b = _hand_base()
    t, H = 2, 2                                # 买 t+1=3 开盘，卖 t+1+H=5 开盘
    b["ohfq"][5, 0] = 12.0                     # 600001 +20%
    b["limit_up_open"][3, 2] = True            # 600003 开盘涨停 → 未成交
    b["delist"][4:, 3] = True                  # 000004 持有期内退市 → −1
    b["traded"][3, 5] = False                  # 600006 t+1 停牌 → 未成交
    b["traded"][5, 1] = False                  # 600002 退出日停牌 → 按收盘计价
    b["chfq"][4, 1] = 11.0
    b["chfq"][5, 1] = np.nan
    b["ohfq"][5, 1] = np.nan
    r = SH.cohort_returns(b, t, H, ["600001", "600003", "000004"], K=3)
    win = 12 * (1 - FS) / (10 * (1 + FB)) - 1
    flags = {p["code"]: (p["filled"], p["flag"]) for p in r["per_stock"]}
    assert flags == {"600001": (True, "ok"), "600003": (False, "limit_up_open_t1"),
                     "000004": (True, "delisted")}
    assert r["n_filled"] == 2
    assert r["ret_filled"] == pytest.approx((win - 1) / 2, abs=1e-9)
    assert r["ret_slots"] == pytest.approx((win - 1) / 3, abs=1e-9)
    # 对照池（t 日主板 5 只）：600001 win，600002 退出日停牌 11/10，600003 未成交，
    # 000004 −1，600006 未成交
    susp = 11 * (1 - FS) / (10 * (1 + FB)) - 1
    assert (r["bench_n"], r["bench_n_filled"]) == (5, 3)
    assert r["bench_ret"] == pytest.approx((win + susp - 1) / 3, abs=1e-9)
    assert r["excess"] == pytest.approx(r["ret_filled"] - r["bench_ret"], abs=1e-12)
    assert SH.stock_return(b, 1, t, H)["flag"] == "exit_suspended"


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
    H = 5
    codes = [str(c) for c in synth["codes"][:20]]
    for t in range(5, synth["T"] - H - 1, 7):
        full = SH.cohort_returns(synth, t, H, codes, K=20)
        cut = SH.cohort_returns(truncate_base(synth, t + 1 + H), t, H, codes, K=20)
        assert json.dumps(full, sort_keys=True) == json.dumps(cut, sort_keys=True)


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
    out = SH.run_nightly("20260107", lambda *a: called.append(a), out_root=env["out"],
                         a1016_ledger_root=env["led"], lock_dir=env["locks"], now_iso="x")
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
    # A1016 账本一个字节不变；账本目录下只多出 shadow\S01 两个文件
    assert _sha(env["plans"]) == before
    assert _files(env["led"]) == sorted([os.path.join("main_300k", "plans.jsonl"),
                                         os.path.join("shadow", "S01", "picks.jsonl"),
                                         os.path.join("shadow", "S01", "returns.jsonl")])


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
    assert [s["name"] for s in bad] == ["pick:S01"] and "exploded" in bad[0]["error"]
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


def test_job_registered_without_schedule(monkeypatch):
    from vinf.ops import jobs
    assert jobs.JOBS["shadow"].schedule == {}
    assert jobs.JOBS["shadow"].fn is jobs.job_shadow
    seen = {}
    monkeypatch.setattr(SH, "run_nightly",
                        lambda d, loader: seen.update(d=d, loader=loader) or {"steps": []})
    jobs.job_shadow({})
    assert seen["loader"] is jobs._shadow_load_base and len(seen["d"]) == 8
