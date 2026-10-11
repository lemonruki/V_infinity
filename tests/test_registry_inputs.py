# -*- coding: utf-8 -*-
"""C0b 特征输入白名单：dl_map / dividends 这类不随截断变化的键藏着未来信息，
截断一致性测试查不出来，必须在登记和计算两道口子挡住。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vinf.alpha.features_basic  # noqa: F401,E402  登记首批特征
from vinf.alpha import registry as R  # noqa: E402
from vinf.alpha.truncation import check_feature, truncate_base  # noqa: E402
from alpha_synth import make_base  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def base():
    b, _ = make_base(T=160, N=12)
    # 模拟 load_base 的非网格键：未来退市日、未来除权事件
    b["dl_map"] = {b["codes"][3]: b["dates"][120]}
    b["dividends"] = [(5, 130, 0.5, 0.0, 0.0)]
    return b


@pytest.fixture
def scratch_registry(monkeypatch):
    """测试里登记的特征不污染全局 REGISTRY。"""
    monkeypatch.setattr(R, "REGISTRY", dict(R.REGISTRY))
    return R.REGISTRY


# ---------- 登记时检查 ----------

@pytest.mark.parametrize("key", ["dl_map", "dividends", "delist_date", "list_date",
                                 "dates", "codes", "board"])
def test_register_rejects_forbidden_key_with_reason(scratch_registry, key):
    with pytest.raises(ValueError, match=key) as ei:
        R.register(f"bad_{key}", "price_volume", "x", ("chfq", key), 1)(lambda b: b["chfq"])
    assert R.FORBIDDEN_INPUTS[key] in str(ei.value)
    assert f"bad_{key}" not in scratch_registry


def test_register_rejects_unknown_key(scratch_registry):
    with pytest.raises(ValueError, match="不在输入白名单"):
        R.register("bad_unknown", "price_volume", "x", ("chfq_typo",), 1)(lambda b: b["chfq"])


def test_register_rejects_string_or_empty_sources(scratch_registry):
    with pytest.raises(ValueError, match="不是字符串"):
        R.register("bad_str", "price_volume", "x", "chfq", 1)(lambda b: b["chfq"])
    with pytest.raises(ValueError, match="没有声明 sources"):
        R.register("bad_empty", "price_volume", "x", (), 1)(lambda b: b["chfq"])


def test_whitelist_and_forbidden_disjoint():
    assert not (R.ALLOWED_INPUTS & set(R.FORBIDDEN_INPUTS))
    assert {"dl_map", "dividends"} <= set(R.FORBIDDEN_INPUTS)


def test_whitelist_keys_documented_in_schema():
    """白名单里的每个键都要在 docs/SCHEMA.md 的 base 网格表里有口径说明。"""
    import re
    with open(os.path.join(ROOT, "docs", "SCHEMA.md"), encoding="utf-8") as f:
        schema = f.read()
    sec = schema.split("## 三、", 1)[1].split("## 四、", 1)[0]      # base 网格表那一节
    if "## 六、" in schema:                                          # C3a：PIT 扩展网格
        sec += schema.split("## 六、", 1)[1]
    missing = [k for k in sorted(R.ALLOWED_INPUTS)
               if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", sec)]
    assert not missing, missing


def test_all_registered_features_use_whitelisted_inputs():
    assert R.REGISTRY
    for f in R.REGISTRY.values():
        assert set(f.sources) <= R.ALLOWED_INPUTS, (f.name, f.sources)


# ---------- 计算时检查 ----------

def test_compute_rejects_directly_constructed_forbidden_feature(base):
    """绕过 register 直接构造 Feature 也挡得住。"""
    leak = R.Feature("leak_dl", "price_volume", "读未来退市日", ("chfq", "dl_map"), 1,
                     lambda b: b["chfq"])
    with pytest.raises(ValueError, match="dl_map"):
        leak.compute(base)


def test_compute_passes_only_declared_keys(base):
    seen = {}

    def fn(b):
        seen["keys"] = set(b)
        return b["chfq"]

    R.Feature("probe", "price_volume", "x", ("chfq", "amount"), 1, fn).compute(base)
    assert seen["keys"] == {"T", "N", "chfq", "amount"}


def test_undeclared_key_raises(base):
    """声明了 chfq 却读 dividends / 未声明的 amount → KeyError（读不到，不会静默用上）。"""
    sneaky = R.Feature("sneaky", "price_volume", "x", ("chfq",), 1,
                       lambda b: b["chfq"] * (1 + len(b["dividends"])))
    with pytest.raises(KeyError, match="dividends"):
        sneaky.compute(base)
    undeclared = R.Feature("undeclared", "price_volume", "x", ("chfq",), 1,
                           lambda b: b["amount"])
    with pytest.raises(KeyError, match="amount"):
        undeclared.compute(base)


def test_hole_demo_future_key_invisible_to_truncation(base):
    """说明白名单为什么必要：dl_map 不随截断变化，读它的特征能通过截断测试。
    这里直接把 fn 包成不经白名单的对象来演示漏洞（生产路径上 compute 会拒绝）。"""
    T, N = base["T"], base["N"]
    j = int(np.where(base["codes"] == next(iter(base["dl_map"])))[0][0])

    def future_delist_flag(b):
        out = np.zeros((b["T"], N))
        out[:, j] = 1.0                    # 每一天都"知道"这只股票将来会退市
        return out

    class _Unguarded:
        lookback = 0
        name = "unguarded"

        @staticmethod
        def compute(b):
            return future_delist_flag(b) if "dl_map" in b else np.zeros((b["T"], N))

    assert truncate_base(base, 50)["dl_map"] == base["dl_map"]      # 不随截断变化
    ok, _ = check_feature(_Unguarded, base)
    assert ok                                                        # 截断测试抓不到
    guarded = R.Feature("guarded", "price_volume", "x", ("chfq", "dl_map"), 0,
                        future_delist_flag)
    with pytest.raises(ValueError, match="dl_map"):
        guarded.compute(base)                                        # 白名单挡住


def test_basic_features_unchanged_and_truncation_still_passes(base):
    """白名单不改变已登记特征的结果；base 里多了 dl_map/dividends 也照样通过截断测试。"""
    for name, f in R.REGISTRY.items():
        got = f.compute(base)
        ref = np.array(f.fn(base), dtype=float)          # 直接喂完整 base 的旧行为
        ref[~np.isfinite(ref)] = np.nan
        np.testing.assert_array_equal(got, ref, err_msg=name)
        ok, detail = check_feature(f, base, n_points=4)
        assert ok, (name, detail)
