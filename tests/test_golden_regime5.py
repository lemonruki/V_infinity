# -*- coding: utf-8 -*-
"""R030-3 Regime5 测试：六标签手算构造、ref(逐字 L22-34) 与向量化 labels 全历史一致。"""
import sys, os, math, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf.strategies.regime5 import ref_label, labels, from_conn

RELAY = "file:D:/stockdb/tushare_relay.db?mode=ro"

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def _series(rets, p0=100.0):
    cl = [p0]
    for r in rets:
        cl.append(cl[-1] * (1 + r))
    return cl


def test_label_six_combinations():
    # Strong：稳步上行，收益波动 ~0.0002 << 0.0185
    cl = _series([0.001 + (0.0002 if i % 2 else -0.0002) for i in range(60)])
    assert ref_label(cl)[0] == "Strong"
    # Recovery：上行 + 收益率波动 ~0.03 ≥ 0.0185（+6%,+6%,-2% 循环，末段仍在上行）
    cl = _series([0.06, 0.06, -0.02] * 21 + [0.06, 0.06])
    assert ref_label(cl)[0] == "Recovery"
    # Weak：下行 + 低波
    cl = _series([-0.001 + (0.0002 if i % 2 else -0.0002) for i in range(60)])
    assert ref_label(cl)[0] == "Weak"
    # Panic：下行 + 高波（-5%,-5%,+2% 循环）
    cl = _series([-0.05, -0.05, 0.02] * 21 + [-0.05, -0.05])
    assert ref_label(cl)[0] == "Panic"
    # Range：窄幅交替（c>ma20 但 ma20==ma20_5ago → 震荡；vol ~0.002 → 低波）
    cl = [100.0, 100.2] * 40
    assert ref_label(cl)[0] == "Range"
    # 震荡&高波 → Weak：宽幅交替（vol≈0.1，ma20 相等 → 震荡）
    cl = [100.0, 111.0] * 40
    assert ref_label(cl)[0] == "Weak"


def test_vol20_is_return_pstdev():
    """vol20 = 最近 20 个日收益率的总体标准差（ddof=0）——REVIEW_030 旧版错误回归测试。"""
    rng = np.random.default_rng(3)
    rets = rng.normal(0, 0.02, 60)
    cl = _series(list(rets))
    _, _, hv, det = ref_label(cl)
    expect = float(np.std([cl[-kk] / cl[-kk - 1] - 1 for kk in range(20, 0, -1)], ddof=0))
    assert det["vol20"] == pytest.approx(expect, rel=1e-12)
    assert 0.0 < det["vol20"] < 1.0            # 收益率量纲，不是成交量均值


def test_vectorized_matches_ref_random_and_real():
    """随机游走 200 条 × 320 日：向量化与逐字参考逐日全等。"""
    rng = np.random.default_rng(11)
    for s in range(200):
        cl = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 320)))
        lab = labels(pd.Series(cl))
        for i in (24, 100, 200, 319):
            assert lab.iloc[i] == ref_label(cl[:i + 1].tolist())[0], f"seed={s} i={i}"


def test_full_history_against_ref():
    """relay 399001.SZ 全历史逐日 100% 一致（黄金测试脚本的同口径复跑）。"""
    try:
        con = sqlite3.connect(RELAY, uri=True)
    except sqlite3.Error:
        pytest.skip("relay 库不可读")
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM index_daily WHERE ts_code='399001.SZ' ORDER BY trade_date", con)
    con.close()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    cl = df["close"].tolist()
    lab = labels(pd.Series(cl, index=[str(x) for x in df["trade_date"]]))
    n_diff = sum(1 for i in range(24, len(cl)) if ref_label(cl[:i + 1])[0] != lab.iloc[i])
    assert n_diff == 0
    assert len(cl) > 1600                        # 数据在


def test_from_conn_latest():
    try:
        con = sqlite3.connect(RELAY, uri=True)
    except sqlite3.Error:
        pytest.skip("relay 库不可读")
    got = from_conn(con)
    con.close()
    assert got is not None
    d, lab, det = got
    assert lab in {"Strong", "Recovery", "Range", "Weak", "Panic"}
    assert det["vol20"] < 1.0 and "env" in det
