# -*- coding: utf-8 -*-
"""合成器输入预检（scripts/combiner_preflight.py）与 zscan_technical 进合成器的查找路径。
(a) 配置里的全部选股、排雷、L1 都能找到，输入都在白名单（MINE_ROSTER 主列的 tech_gap_ret 以前找不到）；
(b) 有缺失时一次列全，不在第一个处停下，并给出因子族；
(c) 预检不连数据库；
(d) tech_gap_ret（以及合成数据上能算的全部 zscan_technical 特征）通过截断一致性测试。
合成数据，不读任何真实数据。"""
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import combiner as C  # noqa: E402
from vinf.alpha import truncation  # noqa: E402
from vinf.alpha import zscan_technical as ZT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import combiner_preflight as P  # noqa: E402


def test_config_roster_complete():
    res = P.check()
    assert res["missing"] == [] and res["inputs_not_allowed"] == []
    names = {r["name"] for r in res["rows"]}
    assert {n for n, *_ in C.parse_mines()} <= names and set(C.L1_FACTORS) <= names
    assert len({n for n, _ in C.parse_selectors()} & names) == 52
    assert C.feature("tech_gap_ret") is ZT.TECH_REGISTRY["tech_gap_ret"]


def test_lists_all_missing_with_family():
    entries = [("no_such_a", "selector"), ("a101_nope", "mine"), ("tech_nope", "L1"), ("bb_nope", "mine"),
               ("a191_095", "selector"), ("no_such_a", "mine")]
    res = P.check(entries)
    miss = {r["name"]: r for r in res["missing"]}
    assert set(miss) == {"no_such_a", "a101_nope", "tech_nope", "bb_nope"}
    assert miss["no_such_a"]["roles"] == ["selector", "mine"] and miss["no_such_a"]["family"] == "unknown"
    assert (miss["a101_nope"]["family"], miss["tech_nope"]["family"], miss["bb_nope"]["family"]) == \
        ("alpha101", "zscan_technical", "zscan_batch3")
    assert res["n_ok"] == 1 and res["families_to_fix"]["alpha101"] == ["a101_nope"]


def test_main_exit_code_and_json(tmp_path, monkeypatch):
    out = tmp_path / "pf.json"
    assert P.main(["--json", str(out)]) == 0 and out.exists()
    monkeypatch.setattr(P, "roster", lambda: [("no_such_a", "selector")])
    assert P.main([]) == 1


def test_preflight_does_not_touch_db(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("预检不应连库")
    monkeypatch.setattr(sqlite3, "connect", boom)
    assert P.check()["missing"] == []


@pytest.fixture(scope="module")
def synth():
    b, _ = make_base(T=260, N=60, seed=5, ext=False)
    return b


def test_tech_gap_ret_truncation(synth):
    ok, det = truncation.check_feature(ZT.TECH_REGISTRY["tech_gap_ret"], synth, n_points=8)
    assert ok, det


def test_tech_family_truncation(synth):
    names = [n for n, f in ZT.TECH_REGISTRY.items() if set(f.sources) <= set(synth)]
    assert "tech_gap_ret" in names and len(names) >= 20
    res = truncation.check_all(ZT.TECH_REGISTRY, synth, names=names, n_points=6)
    bad = {n: d for n, (ok, d) in res.items() if not ok}
    assert not bad, bad
