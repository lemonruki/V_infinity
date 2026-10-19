# -*- coding: utf-8 -*-
"""D-SO2-9：封存段检验的本机数据路径——按快照导出端的规则过滤股票、逐个特征转排名（与 build_tensor 逐元素相同）、
峰值内存、2020–2023 一致性核对脚本、封存段检验要求核对报告（合成数据）。"""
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
from vinf.alpha import holdout_data as HD  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="module")
def raw():
    """“本机读入”的合成数据：有创业板、科创板和窗口内从没成交过的主板股票（快照规则会去掉）。截到 20231229。"""
    b, _ = make_base(T=1060, N=260, seed=71, ext=False)
    d = b["dates"]
    k = sum(1 for x in d if x <= "20231229")
    b = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(d) else v)
         for key, v in b.items()}
    b["dates"], b["T"] = list(d[:k]), k
    board = np.full(b["N"], 2)
    board[:40] = 1                                     # 创业板
    board[40:60] = 0                                   # 科创板
    b["board"] = board
    b["traded"] = b["traded"].copy()
    b["traded"][:, 60:65] = False                      # 窗口内从没成交的主板股票
    for k2 in ("ohfq", "chfq", "raw_open", "raw_close"):
        b[k2] = b[k2].copy()
        b[k2][:, 60:65] = np.nan
    return b


@pytest.fixture(scope="module")
def spec_small():
    """冻结的 SPEC（取其中一小段用：3 个主特征 + 合成数据上算得出的截面排名类库公式）。"""
    HO.load_all()
    return HO.load_spec()


def _features(spec, base, n_lib=4):
    main = [f for f in spec["features"] if f["kind"] == "main" and f["name"] in ("mom_20", "vol_20", "amihud_20")]
    from vinf.alpha import library as L
    formula = {e.name: e.formula.lower() for e in L.LIB_CATALOG}
    libs = [f for f in spec["features"] if f["kind"] == "library"]
    libs.sort(key=lambda f: "rank" not in formula[f["name"]])              # 截面排名类的库公式优先
    lib = []
    for f in libs:
        if len(lib) >= n_lib:
            break
        try:
            HD.compute_feature(base, f)
        except Exception:  # noqa: BLE001  合成数据缺某些网格的库公式跳过
            continue
        lib.append(f)
    assert len(main) == 3 and len(lib) == n_lib
    return {**spec, "features": main + lib}


def test_restrict_universe_matches_snapshot_rule(raw):
    from vinf.data.snapshot_export import universe_mask
    b, keep = HD.restrict_universe(raw)
    np.testing.assert_array_equal(keep, np.flatnonzero(universe_mask(raw)))
    assert b["N"] == len(keep) and keep.min() >= 65 and (np.asarray(b["board"]) == 2).all()   # 前 65 只都被去掉
    assert list(b["codes"]) == list(np.asarray(raw["codes"])[keep])
    for k, v in raw.items():
        if isinstance(v, np.ndarray) and v.ndim == 2:
            np.testing.assert_array_equal(b[k], v[:, keep])
    pos = {int(j): n for n, j in enumerate(keep)}
    want = sorted(((pos[j],) + tuple(x[1:]) for x in raw["dividends"] for j in (x[0],) if j in pos),
                  key=lambda x: (x[1], x[0]))
    assert b["dividends"] == want
    assert set(b["dl_map"]) == {str(c) for c in b["codes"]}
    bad = dict(raw)
    bad["mystery"] = np.zeros((3, 3))
    with pytest.raises(RuntimeError, match="mystery"):
        HD.restrict_universe(bad)


def test_universe_changes_cross_sectional_features(raw, spec_small):
    """不按快照规则过滤时，截面排名类的特征在保留下来的股票上也会变（这就是 D-SO2-9 的问题）。"""
    sp = _features(spec_small, raw)
    b, keep = HD.restrict_universe(raw)
    changed = 0
    for f in sp["features"]:
        a = HD.compute_feature(raw, f)[:, keep]
        r = HD.compute_feature(b, f)
        same = np.array_equal(np.isfinite(a), np.isfinite(r)) and \
            np.allclose(a[np.isfinite(a)], r[np.isfinite(r)], rtol=0, atol=1e-12)
        changed += not same
    assert changed >= 1


def test_stream_tensor_equals_build_tensor(raw, spec_small):
    b, _ = HD.restrict_universe(raw)
    sp = _features(spec_small, b)
    U = C.E.default_universe(b)
    X1, cats1 = HD.stream_tensor(b, sp, U)
    feats = {f["name"]: HD.compute_feature(b, f) for f in sp["features"]}
    X2, names = C.build_tensor(feats, U)
    assert X1.dtype == X2.dtype == np.float32 and names == [f["name"] for f in sp["features"]]
    np.testing.assert_array_equal(X1, X2)                                    # 逐元素相同
    assert cats1 == [f["category"] for f in sp["features"]]
    assert HD.peak_gb() > 0


def _verify(tmp_path, local, snap, spec):
    import holdout_verify_universe as V
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    sha = HO.file_sha256(str(p))
    out = tmp_path / "check.md"
    rc = V.main(["--snapshot", "/x", "--out", str(out)], local_loader=lambda f: copy.deepcopy(local),
                snap_loader=lambda f: copy.deepcopy(snap), spec_path=str(p), spec_sha=sha)
    rep = json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))
    return rc, rep, out.read_text(encoding="utf-8"), sha


def test_verify_script_passes_and_fails(tmp_path, raw, spec_small):
    b, _ = HD.restrict_universe(raw)
    sp = _features(spec_small, b)
    local = dict(b)
    local["_n_before_universe"] = raw["N"]
    rc, rep, md, sha = _verify(tmp_path, local, b, sp)
    assert rc == 0 and rep["ok"] is True and rep["spec_sha256"] == sha and rep["n_local_raw"] == raw["N"]
    assert all(rep["checks"].values()) and len(rep["features"]) == len(sp["features"])
    assert "通过" in md and rep["peak_gb"] > 0 and rep["end"] == "20231229"
    # 价格差一点 → 特征对不上 → 未通过、退出码 1
    snap = dict(b)
    snap["chfq"] = b["chfq"].copy()
    snap["chfq"][-30:, 5] *= 1.001
    rc2, rep2, md2, _ = _verify(tmp_path, local, snap, sp)
    assert rc2 == 1 and rep2["ok"] is False and rep2["failures"] and "未通过" in md2
    assert rep2["grids"]["chfq"]["max_abs_diff"] > 0
    # 股票列表不同（没按快照规则过滤）→ 未通过
    rc3, rep3, _, _ = _verify(tmp_path, dict(raw), b, sp)
    assert rc3 == 1 and rep3["checks"]["codes_equal"] is False and rep3["codes"]["n_only_local"] == raw["N"] - b["N"]
    # 越过 20231229 → 停下
    late = dict(b)
    late["dates"] = list(b["dates"][:-1]) + ["20240102"]
    with pytest.raises(PermissionError):
        _verify(tmp_path, late, b, sp)


def test_holdout_run_requires_passing_check(tmp_path):
    import holdout_run
    import test_holdout as TH
    _, sp, sha = TH._spec(tmp_path)
    args = ["--data", "local", "--trials", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "o.md")]
    with pytest.raises(RuntimeError, match="一致性核对报告"):
        holdout_run.main(args, loader=TH._no_load, registry=TH._registry(), spec_path=sp, spec_sha=sha,
                         check_path=str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="没有通过"):
        holdout_run.main(args, loader=TH._no_load, registry=TH._registry(), spec_path=sp, spec_sha=sha,
                         check_path=TH._check(tmp_path, sha, ok=False))
    with pytest.raises(RuntimeError, match="重新核对"):
        holdout_run.main(args, loader=TH._no_load, registry=TH._registry(), spec_path=sp, spec_sha=sha,
                         check_path=TH._check(tmp_path, "0" * 64))
    assert not (tmp_path / "t.jsonl").exists()


def test_spec_freezes_data_path():
    spec = HO.load_spec()
    assert set(spec["code_dso29"]) == set(HO.DSO29_FILES) and spec["code_dso29_basis"] == HO.DSO29_BASIS
    s2 = copy.deepcopy(spec)
    s2["code_dso29"]["vinf/alpha/holdout_data.py"] = "0" * 40
    with pytest.raises(RuntimeError, match=HO.DSO29_BASIS):
        HO.verify_code(s2)
    s3 = copy.deepcopy(spec)
    del s3["code_dso29"]
    with pytest.raises(RuntimeError, match="D-SO2-9"):
        HO.verify_code(s3)
    with open(os.path.join(ROOT, "docs", "HOLDOUT_PREREG.md"), encoding="utf-8") as fh:
        pre = fh.read()
    assert "D-SO2-9 修订" in pre and HO.SPEC_SHA256 in pre.split("D-SO2-9 修订")[1]
