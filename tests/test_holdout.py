# -*- coding: utf-8 -*-
"""D-SO2-7 封存段一次性检验：冻结 SPEC 与代码哈希、注册表 / 台账 / 输出文件的前置核对、判定规则、
合成数据上的完整运行（合成数据的日期延到 2025 年，只为测通脚本；云端没有任何 2024 年以后的真实数据）。"""
import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import combo as C  # noqa: E402
from vinf.alpha import holdout as HO  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FEATS = ("mom_20", "vol_20", "amihud_20")


@pytest.fixture(scope="module")
def base():
    b, _ = make_base(T=1600, N=220, seed=61, ext=False)
    d = b["dates"]
    k = sum(1 for x in d if x <= HO.HOLDOUT_TO)
    assert d[k - 1][:4] == "2025"
    b = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v)
         for key, v in b.items()}
    b["dates"], b["T"] = list(d[:k]), k
    return b


def _spec(tmp_path, files=("vinf/alpha/combo.py",)):
    import export_registry
    export_registry.load_all_features()
    w3j = {"features": {n: {"verdict": "存活", "direction": -1} for n in FEATS}}
    w3j["features"]["skew_20"] = {"verdict": "淘汰", "direction": -1}
    combo = {"features": list(FEATS), "candidates": list(HO.CANDIDATES),
             "configs": {c.cid: {"config": c.as_dict()} for c in C.grid()}}
    spec = HO.build_spec(w3j, {"features": {}}, combo, files=list(files))
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    return spec, str(p), HO.file_sha256(str(p))


def _registry(**kw):
    e = {"study": HO.FAMILY, "purpose": "holdout_2425", "status": "open", "max_uses": 2, "used": 0}
    e.update(kw)
    return {"entries": [e]}


def _check(tmp_path, sha, ok=True):
    """D-SO2-9：2020–2023 一致性核对报告（合成）。"""
    p = tmp_path / "check.json"
    p.write_text(json.dumps({"ok": ok, "spec_sha256": sha}), encoding="utf-8")
    return str(p)


def _no_load(family):
    raise AssertionError("前置核对没通过时不应读数据")


def test_committed_spec_and_code_hashes():
    spec = HO.load_spec()                                            # sha256 与 SPEC_SHA256 一致
    assert HO.verify_code(spec)
    assert spec["code_basis"] == HO.CODE_BASIS == "d039eb3" and spec["family"] == HO.FAMILY
    assert [c["cid"] for c in spec["candidates"]] == list(HO.CANDIDATES)
    assert len(spec["features"]) == 99 and len({f["name"] for f in spec["features"]}) == 99
    assert all(f["direction"] in (-1, 1) for f in spec["features"])
    assert "e10_seal_ratio" not in {f["name"] for f in spec["features"]}
    assert "vinf/alpha/combo.py" in spec["code"] and "vinf/bt/engine2.py" in spec["code"]
    assert set(spec["code_added"]) == {"vinf/alpha/benchmark.py"} and spec["code_added_basis"] == HO.ADDED_BASIS
    assert len(HO.CANDIDATES) == 3 and HO.CANDIDATES[2] == "hier_ridge_0.1|hmulti|none|H10K10"     # D-SO2-8 第 1 条
    with open(os.path.join(ROOT, "docs", "HOLDOUT_PREREG.md"), encoding="utf-8") as fh:
        pre = fh.read()
    assert HO.SPEC_SHA256 in pre and "推送后不能再改" in pre and "max_uses = 2" in pre
    assert "开盘到开盘" in pre and "持有期内退市记 −1" in pre and "不扣费" in pre and "R3 状态分组：不可用" in pre
    assert "≥ 2.0" in pre and "−10%" in pre and "共 3 次" in pre
    for cid in HO.CANDIDATES:
        assert f"`{cid}`" in pre


def test_spec_matches_combo_order(tmp_path):
    spec, _, _ = _spec(tmp_path)
    assert [f["name"] for f in spec["features"]] == list(FEATS)
    bad = {"features": list(reversed(FEATS)), "candidates": list(HO.CANDIDATES),
           "configs": {c.cid: {"config": c.as_dict()} for c in C.grid()}}
    w3j = {"features": {n: {"verdict": "存活", "direction": -1} for n in FEATS}}
    with pytest.raises(RuntimeError, match="顺序"):
        HO.build_spec(w3j, {"features": {}}, bad, files=[])


def test_verify_code_detects_changes(tmp_path):
    spec, _, _ = _spec(tmp_path)
    s2 = copy.deepcopy(spec)
    s2["code"]["vinf/alpha/combo.py"] = "0" * 40
    with pytest.raises(RuntimeError, match="d039eb3"):
        HO.verify_code(s2)
    s4 = copy.deepcopy(spec)
    s4["code_added"]["vinf/alpha/benchmark.py"] = "0" * 40
    with pytest.raises(RuntimeError, match=HO.ADDED_BASIS):
        HO.verify_code(s4)
    s5 = copy.deepcopy(spec)
    del s5["code_added"]
    with pytest.raises(RuntimeError, match="基准模块"):
        HO.verify_code(s5)
    s3 = copy.deepcopy(spec)
    s3["candidates"][0]["K"] = 5
    with pytest.raises(RuntimeError, match="配置"):
        HO.verify_code(s3)


def test_blob_sha_ignores_crlf(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_bytes(b"x = 1\ny = 2\n")
    b.write_bytes(b"x = 1\r\ny = 2\r\n")
    import hashlib
    want = hashlib.sha1(b"blob 12\0x = 1\ny = 2\n").hexdigest()            # 与 git hash-object 相同
    assert HO.blob_sha(str(a)) == HO.blob_sha(str(b)) == want


@pytest.mark.parametrize("reg, msg", [({"entries": []}, "0 条"), (_registry(max_uses=1), "max_uses=1"),
                                      (_registry(used=1), "used=1"), (_registry(status="closed"), "0 条")])
def test_registry_checked_before_reading(tmp_path, reg, msg):
    import holdout_run
    _, sp, sha = _spec(tmp_path)
    with pytest.raises(RuntimeError, match=msg):
        holdout_run.main(["--data", "local", "--trials", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "o.md")],
                         loader=_no_load, registry=reg, spec_path=sp, spec_sha=sha)
    assert not (tmp_path / "t.jsonl").exists() and not (tmp_path / "o.md").exists()


def test_other_preflight_refusals(tmp_path):
    import holdout_run
    _, sp, sha = _spec(tmp_path)
    args = ["--data", "local", "--trials", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "o.md")]
    with pytest.raises(SystemExit):
        holdout_run.main(["--data", "snapshot:/x", "--out", str(tmp_path / "o.md")], loader=_no_load,
                         registry=_registry(), spec_path=sp, spec_sha=sha)
    with pytest.raises(RuntimeError, match="sha256"):
        holdout_run.main(args, loader=_no_load, registry=_registry(), spec_path=sp, spec_sha="0" * 64)
    (tmp_path / "t.jsonl").write_text(json.dumps({"params": {"family": HO.FAMILY}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="只检验一次"):
        holdout_run.main(args, loader=_no_load, registry=_registry(), spec_path=sp, spec_sha=sha)
    (tmp_path / "t.jsonl").unlink()
    (tmp_path / "o.md").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="已存在"):
        holdout_run.main(args, loader=_no_load, registry=_registry(), spec_path=sp, spec_sha=sha)


def test_dates_guard(base):
    b = dict(base)
    b["dates"] = list(base["dates"][:-1]) + ["20260105"]
    with pytest.raises(PermissionError, match="2026"):
        HO.check_dates(b)
    b["dates"] = [x for x in base["dates"]]
    b["dates"][0] = "20191231"
    with pytest.raises(PermissionError):
        HO.check_dates(b)
    assert HO.check_dates(base)[-1] <= HO.HOLDOUT_TO


def test_patch_window_restores():
    before = (C.FIRST_TEST, C.LAST_TEST, C.TRAIN_FROM, C.EMBARGO)
    with pytest.raises(ZeroDivisionError):
        with HO.patch_window():
            assert (C.FIRST_TEST, C.LAST_TEST) == (HO.HOLDOUT_FROM, HO.HOLDOUT_TO)
            assert (C.TRAIN_FROM, C.EMBARGO) == before[2:]
            1 / 0
    assert (C.FIRST_TEST, C.LAST_TEST, C.TRAIN_FROM, C.EMBARGO) == before


def test_verdict_rules():
    def ex(a, b, t, y24, y25):
        return {"candidate": {"ann_return": a}, "benchmark": {"ann_return": b}, "nw_t": t}, \
            {"2024": {"excess": y24}, "2025": {"excess": y25}}
    assert HO.verdict(*ex(0.2, 0.1, 2.0, 0.05, -0.10))["verdict"] == "存活"         # 边界：t = 2.0、超额 = −10% 都算满足
    v = HO.verdict(*ex(0.2, 0.1, 1.99, 0.05, 0.1))
    assert v["verdict"] == "淘汰" and v["conditions"] == {"ann_beats_benchmark": True, "nw_t_ge_2": False,
                                                          "no_year_below_minus_10pct": True}
    assert HO.verdict(*ex(0.1, 0.1, 3, 0.05, 0.1))["verdict"] == "淘汰"             # 年化相等不算超过
    assert HO.verdict(*ex(0.3, 0.1, 3, -0.1001, 0.5))["verdict"] == "淘汰"
    assert HO.verdict(*ex(0.3, 0.1, np.nan, 0.1, 0.1))["verdict"] == "无法评估"
    e, y = ex(0.3, 0.1, 3, 0.1, 0.1)
    del y["2025"]
    assert HO.verdict(e, y)["verdict"] == "无法评估"


def test_full_run_on_synthetic(tmp_path, base):
    pytest.importorskip("lightgbm", reason="LightGBM 没装：第 2 个候选（lgbm）会直接报错（不降级），这里跳过")
    import holdout_run
    _, sp, sha = _spec(tmp_path)
    reg = _registry()
    reg_before = copy.deepcopy(reg)
    calls = []

    def loader(family):
        calls.append(family)
        return base
    out = tmp_path / "outbox" / "COMBO_HOLDOUT_RESULTS.md"
    tp = tmp_path / "t.jsonl"
    rc = holdout_run.main(["--data", "local", "--trials", str(tp), "--out", str(out)], loader=loader, registry=reg,
                          spec_path=sp, spec_sha=sha, check_path=_check(tmp_path, sha))
    assert rc == 0 and calls == [HO.FAMILY] and reg == reg_before            # 只读一次；核对时不改注册表
    recs = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 3 and [r["factor"] for r in recs] == list(HO.CANDIDATES)
    assert all(r["params"]["family"] == HO.FAMILY and r["params"]["n_configs"] == 1 for r in recs)
    assert all(r["range"] == [HO.HOLDOUT_FROM, HO.HOLDOUT_TO] for r in recs)
    md = out.read_text(encoding="utf-8")
    js = json.loads((tmp_path / "outbox" / "COMBO_HOLDOUT_RESULTS.json").read_text(encoding="utf-8"))
    assert (C.FIRST_TEST, C.LAST_TEST) == ("20220104", "20231229")          # 运行后测试段已还原
    for cid in HO.CANDIDATES:
        x = js["candidates"][cid]
        assert x["verdict"] in ("存活", "淘汰", "无法评估") and f"| {cid} |" in md
        assert set(x["by_year"]) == {"2024", "2025"} and len(x["by_quarter"]) == 8
        assert x["janfeb_2024"]["days"] > 30 and x["portfolio"]["days"] > 400
        assert 0 <= x["portfolio"]["size_pctl_mean"] <= 1 and np.isfinite(x["rank_ic_mean"])
        assert x["nw_lags"] == 10 and x["benchmark"]["ann_return"] == js["benchmark"]["ann_return"]
    from vinf.alpha import benchmark as B
    s0, s1 = B.window_idx(base["dates"], HO.HOLDOUT_FROM, HO.HOLDOUT_TO)
    want = B.stats(B.benchmark_daily_open(base, C.E.default_universe(base))[s0 + 1:s1])["ann_return"]
    assert abs(js["benchmark"]["ann_return"] - want) < 1e-12                   # 基准 = 开盘到开盘（D-SO2-8）
    assert "开盘到开盘" in md and "R3" in md and "不可用" in md and "不调参、不重测" in md
    assert "显著" not in md and "有效" not in md
    with pytest.raises(RuntimeError, match="已存在|只检验一次"):                # 再跑一次：拒绝
        holdout_run.main(["--data", "local", "--trials", str(tp), "--out", str(out)], loader=loader,
                         registry=_registry(), spec_path=sp, spec_sha=sha)
    assert calls == [HO.FAMILY]


def test_holdout_scores_only_use_past_labels(base):
    """封存段里，改动某个测试季度及以后的价格，不改变该季度的分数（训练标签止于 purge 之前）。"""
    import export_registry
    export_registry.load_all_features()
    from vinf.alpha import registry as R
    feats = {n: -R.get(n).compute(base) for n in FEATS}
    cfg = C.Config("t", "ridge", 0.1, 10, "none", 10, 10)
    with HO.patch_window():
        U = C.E.default_universe(base)
        X, _ = C.build_tensor(feats, U)
        s1 = C.score_config(cfg, X, ["x"] * 3, C.targets(base, U), U, base["dates"])
        q = C.quarter_blocks(base["dates"])
        assert [x[0] for x in q] == ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4"]
        _, a, b = q[3]
        b2 = dict(base)
        for k in ("ohfq", "chfq"):
            v = base[k].copy()
            v[a:] *= np.random.default_rng(0).uniform(0.5, 1.5, v[a:].shape)
            b2[k] = v
        s2 = C.score_config(cfg, X, ["x"] * 3, C.targets(b2, U), U, base["dates"])
    np.testing.assert_array_equal(np.nan_to_num(s1[a:b], nan=9), np.nan_to_num(s2[a:b], nan=9))
    assert not np.allclose(np.nan_to_num(s1[q[4][1]:]), np.nan_to_num(s2[q[4][1]:]))
