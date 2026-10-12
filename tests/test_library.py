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
