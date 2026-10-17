# -*- coding: utf-8 -*-
"""A7 金丝雀验收测试（常设指令 v3 第 2 段第 4 条）。

今晚可测（合成数据，轻量）：#2 作弊因子拦截、#4 试验计数、#5 一条命令报告、
外加封存段默认拒绝。#1/#3 需 Layer-4（重任务，21:30 后）——占位 skip。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.bt import gate
from vinf.bt.gate import (PITView, FutureDataError, FactorSpec, run_gate,
                          layer1_screen, cumulative_trials)


@pytest.fixture(autouse=True)
def _isolate_gate(tmp_path, monkeypatch):
    """台账与报告目录指向 tmp（不碰生产 experiments.jsonl / out）。"""
    import vinf.research.protocol as P
    exp = tmp_path / "experiments.jsonl"
    monkeypatch.setattr(P, "EXPERIMENTS_P", str(exp))
    monkeypatch.setattr(gate, "GATE_DIR", str(tmp_path / "gate_out"))
    yield


def _synthetic_frames(T=60, N=80, seed=7):
    rng = np.random.default_rng(seed)
    dates = [f"2020{m:02d}{d:02d}" for m in range(1, 5) for d in range(1, 16)][:T]
    codes = [f"{300000+i}" for i in range(N)]
    px = 10 + np.cumsum(rng.normal(0, 0.2, (T, N)), axis=0)
    df = pd.DataFrame({"date": np.repeat(dates, N),
                       "code": np.tile(codes, T),
                       "close": px.ravel()})
    return {"daily": df}, dates, codes, px


# ---------- 金丝雀 2：作弊因子必须被拦截 ----------

def test_canary2_cheating_factor_blocked(tmp_path):
    frames, dates, codes, px = _synthetic_frames()

    def cheat(view, as_of):
        # 声明要读 as_of+1（=未来）的行情 → PITView 必须抛 FutureDataError
        want = [as_of, _next_day(as_of)]
        view.strict_check("daily", want)
        return None

    spec = FactorSpec(name="cheat_t1", builder=cheat)
    rep = run_gate(spec, segment="design", frames=frames, layer="L1",
                   factor_panel=np.zeros((10, 10)), fwd_ret=np.zeros((10, 10)))
    assert rep["status"] == "BLOCKED_PIT"
    assert "之后" in rep["reason"]
    # 报告文件带 BLOCKED 标记（不出数值结果）
    blocked = [f for f in os.listdir(gate.GATE_DIR) if "BLOCKED" in f]
    assert blocked
    with open(os.path.join(gate.GATE_DIR, blocked[0]), encoding="utf-8") as _fh:
        j = json.load(_fh)
    assert "l1" not in j                        # 无任何门结果


def test_canary2b_pitview_truncates():
    frames, dates, codes, px = _synthetic_frames(T=30)
    v = PITView(frames=frames, as_of=dates[10])
    df = v.query("daily")
    assert df["date"].max() <= dates[10]        # 只见 ≤ as_of


def _next_day(d):
    dt = pd.Timestamp(str(d))
    return f"{(dt + pd.Timedelta(days=1)):%Y%m%d}"


# ---------- 金丝雀 4：试验计数自动累计 ----------

def test_canary4_trial_counting(tmp_path):
    frames, dates, codes, px = _synthetic_frames()
    rng = np.random.default_rng(3)
    f = rng.normal(0, 1, (60, 80))
    fwd = rng.normal(0, 0.01, (60, 80))
    spec = FactorSpec(name="synthetic_a",
                      builder=lambda v, a: None)   # L1 用面板，builder 不调用
    before = cumulative_trials()
    rep1 = run_gate(spec, segment="design", frames=frames, layer="L1",
                    factor_panel=f, fwd_ret=fwd)
    rep2 = run_gate(spec, segment="design", frames=frames, layer="L1",
                    factor_panel=f, fwd_ret=fwd)
    after = cumulative_trials()
    assert after - before >= 2                   # 两次运行两条登记
    assert rep2["trial_seq"] == rep1["trial_seq"] + 1   # 当次 study 计数递增
    # 累计口径 = 台账全量（含 1B/HEXT 登记；A8 合并后如有散落再补差值）
    import vinf.research.protocol as P
    with open(P.EXPERIMENTS_P, encoding="utf-8") as _fh:
        total = sum(1 for ln in _fh if ln.strip())
    assert after == total


# ---------- 金丝雀 5：一条命令出报告（含数据段标注） ----------

def test_canary5_one_command_report(tmp_path):
    frames, dates, codes, px = _synthetic_frames()
    rng = np.random.default_rng(11)
    T, N = 60, 80
    f = rng.normal(0, 1, (T, N))
    fwd = 0.01 * f + rng.normal(0, 0.02, (T, N))   # 植入已知强度信号
    spec = FactorSpec(name="planted", builder=lambda v, a: None)
    rep = run_gate(spec, segment="design", frames=frames, layer="L1",
                   factor_panel=f, fwd_ret=fwd)
    assert rep["status"] == "OK_L1" and rep["segment"] == "design"
    assert rep["range"] == ["20200101", "20231231"]          # 数据段标注
    assert os.path.isfile(rep["_report"])
    with open(rep["_report"], encoding="utf-8") as _fh:
        j = json.load(_fh)
    assert j["l1"]["ic_mean"] > 0.05                          # 信号被识别
    # 纯噪声对照
    rep0 = run_gate(FactorSpec(name="noise", builder=None),
                    segment="design", frames=frames, layer="L1",
                    factor_panel=rng.normal(0, 1, (T, N)),
                    fwd_ret=rng.normal(0, 0.02, (T, N)))
    assert abs(rep0["l1"]["ic_mean"]) < 0.05


# ---------- 封存段默认拒绝（A4 精神：门级封存守卫） ----------

def test_sealed_segment_rejected():
    frames, _, _, _ = _synthetic_frames(T=5)
    spec = FactorSpec(name="x", builder=lambda v, a: None)
    from vinf.research.protocol import ResearchSealedError
    with pytest.raises(ResearchSealedError):
        run_gate(spec, segment="sealed_1619", frames=frames, layer="L1",
                 factor_panel=np.zeros((5, 5)), fwd_ret=np.zeros((5, 5)))


# ---------- 金丝雀 1/3（Layer-4，重任务）占位 ----------

@pytest.mark.skip(reason="金丝雀1/3 需 Layer-4 Engine2（重任务，21:30 后跑）")
def test_canary1_random_factor_fp():
    pass


@pytest.mark.skip(reason="金丝雀3 植入因子单调性需 Layer-4（重任务）")
def test_canary3_planted_monotonic():
    pass
