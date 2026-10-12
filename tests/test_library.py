# -*- coding: utf-8 -*-
"""因子库（Alpha101 / Alpha191 / Alpha158）：登记表结构、输入白名单、合成数据上能算、截断一致性（逐个特征）。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_synth import make_lib_base  # noqa: E402

from vinf.alpha import library as L  # noqa: E402
from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha.truncation import check_feature  # noqa: E402

L.load_all()
NAMES = list(L.LIB_REGISTRY)


@pytest.fixture(scope="module")
def lbase():
    return make_lib_base()


def test_catalog_structure():
    names = [e.name for e in L.LIB_CATALOG]
    assert len(names) == len(set(names))
    for e in L.LIB_CATALOG:
        assert e.origin in L.ORIGINS and e.status in L.STATUSES and e.formula, e.name
        assert e.name.startswith({"alpha101": "a101_", "alpha191": "a191_", "alpha158": "a158_"}[e.origin])
        if e.status == "ok":
            assert e.name in L.LIB_REGISTRY and e.sign_prior in (-1, 0, 1)
        else:
            assert e.name not in L.LIB_REGISTRY and e.note, e.name       # 数据缺 / 重复 必须写明原因
        if e.status == "重复":
            assert e.dup_of and (e.dup_of in L.LIB_REGISTRY or e.dup_of in _main_names()), e.name
    assert not set(L.LIB_REGISTRY) & set(_main_names())                 # 不进主登记表、不与主登记表重名


def _main_names():
    """主登记表的特征名（按模块名排序 import，与 export_registry 一致）。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import export_registry
    export_registry.load_all_features()
    return set(R.REGISTRY)


def test_library_does_not_touch_main_registry():
    before = dict(R.REGISTRY)
    L.load_all()
    assert R.REGISTRY == before and not any(n.startswith(("a101_", "a191_", "a158_")) for n in R.REGISTRY)


def test_sources_are_whitelisted():
    for f in L.LIB_REGISTRY.values():
        R.check_inputs(f.name, f.sources)
        assert set(f.sources) <= R.ALLOWED_INPUTS


@pytest.mark.parametrize("name", NAMES)
def test_feature_computes_and_is_truncation_consistent(name, lbase):
    f = L.LIB_REGISTRY[name]
    x = f.compute(lbase)
    assert x.shape == (lbase["T"], lbase["N"])
    assert np.isfinite(x[f.lookback + 5:]).sum() > 0, "合成数据上全是 NaN"
    ok, det = check_feature(f, lbase, n_points=4)
    assert ok, det


def test_fields(lbase):
    F = L.Fields({k: lbase[k] for k in ("ohfq", "chfq", "raw_high", "raw_low", "raw_close", "raw_vol", "amount")})
    adj = lbase["chfq"] / lbase["raw_close"]
    np.testing.assert_allclose(F.high, lbase["raw_high"] * adj)
    with np.errstate(invalid="ignore"):
        assert np.nanmax(np.abs(F.low - np.fmin(F.low, F.high))) == 0
        v = F.vwap
        ok = np.isfinite(v)
        assert ok.any() and np.all(v[ok] > 0)


def test_no_exact_duplicates_among_computable(lbase):
    """可计算的库公式之间、以及与主登记表的价量特征之间，没有每个截面排序完全相同或完全相反的（那样的应记“重复”）。"""
    import hashlib
    import pandas as pd
    _main_names()
    feats = {n: f for n, f in R.REGISTRY.items() if set(f.sources) <= set(lbase)}
    feats.update(L.LIB_REGISTRY)
    days = list(range(lbase["T"] - 60, lbase["T"], 3))
    seen, dups = {}, []
    for n, f in feats.items():
        rk = pd.DataFrame(f.compute(lbase)[days]).rank(axis=1, pct=True).to_numpy()
        if np.isfinite(rk).sum() < 200:
            continue
        ok = np.isfinite(rk)
        fwd = np.round(np.where(ok, rk, -9), 6)
        rev = np.round(np.where(ok, 1 + 1 / np.maximum(ok.sum(1, keepdims=True), 1) - rk, -9), 6)
        for h in (hashlib.md5(fwd.tobytes()).hexdigest(), hashlib.md5(rev.tobytes()).hexdigest()):
            if h in seen:
                dups.append((n, seen[h]))
        seen.setdefault(hashlib.md5(fwd.tobytes()).hexdigest(), n)
    assert not dups, dups


def test_mark_duplicate_rules():
    e = next(x for x in L.LIB_CATALOG if x.name == "a191_176")
    assert e.status == "重复" and e.dup_of == "a101_055" and "a191_176" not in L.LIB_REGISTRY
    with pytest.raises(ValueError):
        L.mark_duplicate("a191_176", "a101_055", "again")
    assert len(L.LIB_REGISTRY) <= 450


def test_committed_catalog_up_to_date_and_prereg_counts():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import export_library
    assert export_library.main(["--check"]) == 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "LIB_PREREG.md"), encoding="utf-8") as fh:
        pre = fh.read()
    s = L.summary()
    n_ok = sum(c["ok"] for c in s.values())
    assert f"本次计划 {n_ok} 次" in pre and f"| **{n_ok}** |" in pre
    for o, c in s.items():
        assert f"| {o} | {c['ok']} |" in pre


def test_every_catalog_entry_has_a_source():
    for e in L.LIB_CATALOG:
        src = L.source_of(e)
        assert src and (("Alpha#" in src) if e.origin == "alpha101" else
                        ("附录因子定义" in src) if e.origin == "alpha191" else ("Alpha158DL" in src)), e.name
