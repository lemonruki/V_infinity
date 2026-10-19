# -*- coding: utf-8 -*-
"""第四阶段库内 W2：清单哈希、上限、先登记后计算、相关性抽样与 feature_corr 一致、方向与冻结文件、> 85 的处理（合成数据）。"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_synth import make_lib_base  # noqa: E402

from vinf.alpha import evaluate as E  # noqa: E402
from vinf.alpha import lib_stage as LS  # noqa: E402
from vinf.alpha import library as L  # noqa: E402

L.load_all()
PICK = ["a101_001", "a101_003", "a101_012", "a191_002", "a191_014", "a158_ROC10", "a158_STD20", "a158_MA5",
        "a158_CORR20", "a158_RSV60"]


@pytest.fixture(scope="module")
def world():
    return make_lib_base(T=560, N=260, seed=17)


def _feats(names=PICK):
    return {n: L.LIB_REGISTRY[n] for n in names}


def test_hash_and_cap_guards(world, tmp_path):
    with pytest.raises(ValueError, match="sha256"):
        LS.run_lib_w2(world, _feats(), trials_path=str(tmp_path / "t"), expect_hash="0" * 64)
    from vinf.alpha import trials
    p = str(tmp_path / "t2")
    for _ in range(437):
        trials.register("x", "lib_w2_screen_2020_2021", "x", {}, "a", "b", {}, _fallback_path=p)
    with pytest.raises(RuntimeError, match="上限 442"):
        LS.run_lib_w2(world, _feats(), trials_path=p, expect_hash=LS.ok_names_hash(PICK))


def test_run_lib_w2(world, tmp_path):
    p, fz = str(tmp_path / "t.jsonl"), str(tmp_path / "fz.json")
    res = LS.run_lib_w2(world, _feats(), trials_path=p, expect_hash=LS.ok_names_hash(PICK), frozen_path=fz,
                        prereg="abc")
    assert res["status"] == "lib_w2_complete" and res["trials_registered"] == len(PICK)
    with open(p, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert [r["factor"] for r in recs] == PICK and recs[0]["metrics"] == {"stage": "preregistered"}
    assert set(res["elimination"]) == set(PICK)
    for n in PICK:
        sp = L.LIB_REGISTRY[n].sign_prior
        if sp:
            assert res["direction"][n] == (-sp if res["elimination"][n] == "sign_flip" else sp)
    fro = {}
    if os.path.exists(fz):
        with open(fz, encoding="utf-8") as fh:
            fro = json.load(fh)
    assert set(fro) <= {n for n in res["survivors"] if L.LIB_REGISTRY[n].sign_prior == 0}
    assert res["dsr"]["n_trials"] == len(PICK)
    md = LS.lib_w2_markdown(res)
    assert "存活" in md or "淘汰" in md
    assert "显著" not in md and "有效" not in md


def test_subsampled_corr_equals_feature_corr(world):
    U = E.default_universe(world)
    d = np.asarray(world["dates"], dtype=object)
    scr = d <= "20211231"
    feats = {n: L.LIB_REGISTRY[n].compute(world).astype(np.float32) for n in PICK[:4]}
    full = E.feature_corr(feats, U & scr[:, None], every=5)
    rows = np.arange(0, world["T"], 5)
    sub = E.feature_corr({n: x[rows] for n, x in feats.items()}, (U & scr[:, None])[rows], every=1)
    np.testing.assert_allclose(full.to_numpy(), sub.to_numpy(), equal_nan=True)


def test_tight_redundancy_when_too_many(world, tmp_path, monkeypatch):
    monkeypatch.setattr(LS, "W3_CAP", 0)
    res = LS.run_lib_w2(world, _feats(), trials_path=str(tmp_path / "t"), expect_hash=LS.ok_names_hash(PICK),
                        frozen_path=str(tmp_path / "fz.json"))
    first = [n for n in PICK if res["elimination"][n] in ("keep", "sign_flip")]
    assert first, "合成数据上应至少有一个存活，才能检验收紧门槛"
    assert res["tight"] is not None and res["survivors"][0] == first[0]          # 按登记顺序，第一个总保留
    assert res["status"] == "too_many_survivors" and "停止" in res["stopped_at"]


def test_lib_w3_from_completed_w2(tmp_path, monkeypatch):
    """D-SO2-4：库内 W3 直接读取已完成的库内 W2 结果（不重跑 W2）；方向由数据决定的公式在结果表里标注。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import lib_run
    from vinf.alpha import longrun
    assert longrun.STAGES["lib_w2"][1] == 442 and longrun.STAGES["lib_w3"][1] == 93 and LS.W3_CAP == 93
    b = make_lib_base(T=1060, N=260, seed=19)
    d = b["dates"]
    k = sum(1 for x in d if x <= "20231229")
    b = {kk: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v) for kk, v in b.items()}
    b["dates"], b["T"] = list(d[:k]), k
    surv = ["a101_003", "a191_014", "a158_STD20"]
    w2 = {"list_sha256": "h", "status": "too_many_survivors", "survivors": surv,
          "elimination": {"a101_003": "keep", "a191_014": "sign_flip", "a158_STD20": "keep"},
          "direction": {"a101_003": 1, "a191_014": -1, "a158_STD20": 1}}
    p = tmp_path / "lib_w2.json"
    p.write_text(json.dumps(w2), encoding="utf-8")
    monkeypatch.setattr(lib_run, "catalog_hash", lambda: "h")
    t = tmp_path / "t.jsonl"
    out = tmp_path / "o"
    assert lib_run.main(["--data", "snapshot:/x", "--trials", str(t), "--prereg", "p", "--out", str(out),
                         "--from-w2", str(p)], loader=lambda s, f: b) == 0
    with open(t, encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    assert {r["factor"] for r in recs} == set(surv) and {r["params"]["family"] for r in recs} == {"lib_w3_rolling_2022_2023"}
    md = (out / "LIB_W3.md").read_text(encoding="utf-8")
    assert "| a191_014 | -1 | 方向由 2020–2021 年数据决定 |" in md
    assert "| a158_STD20 | +1 | 方向由 2020–2021 年数据决定 |" in md and "| a101_003 | +1 | 事先 |" in md
    w2["survivors"] = [f"x{i}" for i in range(94)]
    p.write_text(json.dumps(w2), encoding="utf-8")
    with pytest.raises(ValueError, match="上限 93"):
        lib_run.main(["--data", "snapshot:/x", "--trials", str(t), "--prereg", "p", "--from-w2", str(p)],
                     loader=lambda s, f: b)
