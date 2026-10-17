# -*- coding: utf-8 -*-
"""R3 市场状态分类（合成数据）：
定义与阈值事先写定（SPEC 哈希、冻结登记表只写一次）；阈值只用 2020–2021 年（之后的数据怎么改都不影响）；
状态切换只用当天收盘以前的信息（按时点重放 + 两种泄漏反例）；手算口径；S10；接 R2 仓位与 C7 周报。"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import regime as RG  # noqa: E402
from vinf.alpha.truncation import truncate_base  # noqa: E402

FAMILY = "synthetic_regime_test"
COLS = ("idx", "adv_share_5", "limit_net_5", "amount_pctl", "vol_pctl", *RG.COMPONENTS, "regime")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base, s = make_base(T=980, N=120, seed=31, ext=False)          # 20200102..20231004
    tp = str(tmp_path_factory.mktemp("tr") / "t.jsonl")
    rec = RG.calibrate(base, family=FAMILY, _trials_path=tp)
    lab = RG.regime_labels(base, family=FAMILY, thresholds=rec)
    return base, s, rec, lab, tp


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return (np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=1e-12, atol=1e-15)


def _replay_mismatches(base, rec, full, rows):
    bad = []
    for t in rows:
        part = RG.regime_labels(truncate_base(base, t), family=FAMILY, thresholds=rec)
        for c in COLS:
            if not _same(full[c].iloc[t], part[c].iloc[t]):
                bad.append((t, c))
    return bad


def _switch_rows(lab, k=12):
    r = lab["regime"].to_numpy(object)
    sw = [t for t in range(1, len(r)) if r[t] != r[t - 1] and r[t] != RG.UNKNOWN]
    return sw[:: max(1, len(sw) // k)][:k]


# ---------- 定义与阈值 ----------

def test_spec_is_fixed_and_registered(world):
    _, _, rec, lab, tp = world
    assert rec["spec_hash"] == RG.spec_hash() and rec["window"][1] <= RG.CALIB_TO
    assert set(lab["regime"]) <= {*RG.STATES["regime"], RG.UNKNOWN}
    for k in RG.COMPONENTS:
        assert set(lab[k]) <= {*RG.STATES[k], RG.UNKNOWN}, k
    with open(tp, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    assert len(rows) == 1 and rows[0]["study"] == "regime_calibrate" and rows[0]["params"]["family"] == FAMILY
    assert rows[0]["range"][1] <= RG.CALIB_TO
    from vinf.alpha.registry import ALLOWED_INPUTS
    assert not ({"regime", "regime_r3", "regime_ma60"} & set(ALLOWED_INPUTS))     # 状态不是特征输入


def test_calibration_uses_only_2020_2021(world, tmp_path):
    """2021-12-31 以后的数据随便改，阈值完全不变；校准段内改一点，阈值就变。"""
    base, _, rec, _, _ = world
    d = np.asarray(base["dates"])
    after = d > RG.CALIB_TO
    rng = np.random.default_rng(0)
    b2 = dict(base)
    for k in ("chfq", "amount"):
        x = np.array(base[k], float, copy=True)
        x[after] *= rng.uniform(0.5, 1.5, size=x[after].shape)
        b2[k] = x
    for k in ("close_lu", "close_ld"):
        x = np.array(base[k], bool, copy=True)
        x[after] = rng.random(x[after].shape) < 0.2
        b2[k] = x
    rec2 = RG.calibrate(b2, family=FAMILY, _trials_path=str(tmp_path / "t.jsonl"))
    assert rec2["thresholds"] == rec["thresholds"] and rec2["window"] == rec["window"]
    b3 = dict(base)
    x = np.array(base["chfq"], float, copy=True)
    x[100:200] *= rng.uniform(0.9, 1.1, size=x[100:200].shape)
    b3["chfq"] = x
    assert RG.calibrate(b3, family=FAMILY, _trials_path=str(tmp_path / "t.jsonl"))["thresholds"] != \
        rec["thresholds"]


def test_freeze_once_and_spec_hash_checked(world, tmp_path):
    _, _, rec, _, _ = world
    p = str(tmp_path / "th.json")
    assert RG.load_thresholds(p) is None
    out = RG.freeze(rec, p)
    assert RG.load_thresholds(p)["thresholds"] == rec["thresholds"] and "frozen_at" in out
    assert RG.freeze(rec, p)["frozen_at"] == out["frozen_at"]                 # 同样内容：不重写
    bad = json.loads(json.dumps(rec))
    bad["thresholds"]["breadth"][0] += 0.01
    with pytest.raises(PermissionError, match="已冻结"):
        RG.freeze(bad, p)
    for mutate, msg in ((lambda r: r.update(spec_hash="0" * 16), "spec_hash"),
                        (lambda r: r.update(window=["20200102", "20220104"]), "校准段")):
        r = dict(out)
        mutate(r)
        q = tmp_path / f"x_{msg}.json"
        q.write_text(json.dumps(r), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            RG.load_thresholds(str(q))
    with pytest.raises(ValueError, match="尚未冻结"):
        RG.regime_labels(world[0], family=FAMILY, path=str(tmp_path / "none.json"))


# ---------- 只用当天收盘以前的信息 ----------

def test_regime_switches_replay_as_of_close(world):
    """在状态切换日（以及均匀取的日子），只给截至当天收盘的 base 算出的指标和状态，与全样本完全相同。"""
    base, _, rec, lab, _ = world
    rows = sorted(set(_switch_rows(lab)) | set(range(130, base["T"], 97)))
    assert len(_switch_rows(lab)) >= 8
    assert _replay_mismatches(base, rec, lab, rows) == []


def test_future_perturbation_does_not_change_past_labels(world):
    """t 日之后的数据整个换掉，t 日及以前的状态一个都不变。"""
    base, _, rec, lab, _ = world
    t = 700
    rng = np.random.default_rng(3)
    b2 = dict(base)
    for k in ("chfq", "amount"):
        x = np.array(base[k], float, copy=True)
        x[t + 1:] *= rng.uniform(0.3, 3.0, size=x[t + 1:].shape)
        b2[k] = x
    lab2 = RG.regime_labels(b2, family=FAMILY, thresholds=rec)
    for c in COLS:
        a, b = lab[c].iloc[: t + 1].to_numpy(), lab2[c].iloc[: t + 1].to_numpy()
        if a.dtype == object:
            assert (a == b).all(), c
        else:
            np.testing.assert_array_equal(a, b, err_msg=c)
    assert (lab["regime"].iloc[t + 1:].to_numpy() != lab2["regime"].iloc[t + 1:].to_numpy()).any()


@pytest.mark.parametrize("leak", ["full_sample_pctl", "centered_smooth"])
def test_leaks_are_caught_by_replay(world, monkeypatch, leak):
    """反例：分位用全样本排名、平滑用居中窗口——按时点重放都会对不上。"""
    base, _, rec, _, _ = world
    if leak == "full_sample_pctl":
        monkeypatch.setattr(RG, "_trailing_pctl", lambda x, w, m: pd.Series(x).rank(pct=True).to_numpy())
    else:
        monkeypatch.setattr(RG, "_smooth",
                            lambda x, w: pd.Series(x).rolling(w, min_periods=w, center=True).mean().to_numpy())
    full = RG.regime_labels(base, family=FAMILY, thresholds=rec)
    assert _replay_mismatches(base, rec, full, list(range(150, base["T"], 120)))


def test_hand_computed_breadth_and_limits():
    """3 天 × 4 只：涨跌家数、涨停跌停净占比、成交额合计、等权指数收益。"""
    chfq = np.array([[10, 10, 10, 10], [11, 9, 10, 12], [11, 8.1, 10, 13.2]], float)
    lu = np.zeros((3, 4), bool)
    ld = np.zeros((3, 4), bool)
    lu[1, 3] = lu[2, 3] = True
    ld[2, 1] = True
    b = {"T": 3, "N": 4, "dates": ["20200102", "20200103", "20200106"], "chfq": chfq,
         "traded": np.ones((3, 4), bool), "close_lu": lu, "close_ld": ld,
         "amount": np.full((3, 4), 1e8), "raw_close": chfq, "total_mv": np.full((3, 4), 2e5),
         "board": np.full(4, 2)}
    ind = RG.indicators(b)
    np.testing.assert_allclose(ind["adv_share"], [np.nan, 2 / 3, 1 / 2], equal_nan=True)
    np.testing.assert_allclose(ind["limit_net"], [0, 0.25, 0.0])
    np.testing.assert_allclose(ind["idx_ret"], [0, (0.1 - 0.1 + 0 + 0.2) / 4, (0 - 0.1 + 0 + 0.1) / 4], atol=1e-15)
    np.testing.assert_allclose(ind["amount_total"], [4e8] * 3)


def test_s10_guard(world):
    base, _, rec, _, _ = world
    with pytest.raises(ValueError, match="family"):
        RG.regime_labels(base, family="", thresholds=rec)
    late = dict(base, dates=list(base["dates"][:-1]) + ["20240105"])
    with pytest.raises(PermissionError):
        RG.regime_labels(late, family=FAMILY, thresholds=rec)
    with pytest.raises(PermissionError):
        RG.calibrate(late, family=FAMILY, _trials_path=os.devnull)
    with pytest.raises(ValueError, match="family"):
        RG.report(RG.regime_labels(base, family=FAMILY, thresholds=rec), family="")


# ---------- 报告与下游 ----------

def test_report_splits_periods_and_stays_descriptive(world):
    base, _, rec, lab, _ = world
    rep = RG.report(lab, family=FAMILY)
    cal, rp = rep["periods"]["calibration"], rep["periods"]["report"]
    d = np.asarray(base["dates"])
    assert cal["n_days"] == int((d <= RG.CALIB_TO).sum()) and rp["n_days"] == int((d >= RG.REPORT_FROM).sum())
    for per in (cal, rp):
        for k, rows in per["components"].items():
            assert sum(r["days"] for r in rows.values()) == per["n_days"], k
    md = RG.to_markdown(rep)
    assert "结论由审查方裁定" in md and "报告段 20220101..20231229" in md
    assert "显著" not in md and "有效" not in md                       # 措辞规则（SO-20261012-01）


def test_exposure_feeds_portfolio_engine(world):
    """R2：综合状态 → 仓位序列 → PortfolioConfig.regime_key；决策日 t 用 t 日收盘的状态，t+1 开盘成交。"""
    from vinf.alpha import param_study as PS
    from vinf.alpha.portfolio_engine import PortfolioConfig, PortfolioEngine
    from vinf.bt.engine2 import ExecConfig
    base, s, rec, lab, _ = world
    b = dict(base)
    added = PS.add_layers(b, family=FAMILY, regime_thresholds=rec)
    assert "regime_r3" in added and len(b["regime_r3"]) == b["T"]
    np.testing.assert_array_equal(b["regime_r3"], RG.exposure(lab))
    assert set(np.unique(b["regime_r3"])) <= set(RG.SPEC["exposure"].values())
    assert "regime_r3" not in PS.add_layers(dict(base))                       # 不给 family：不加
    eng = PortfolioEngine(b, ExecConfig(), PortfolioConfig(regime_key="regime_r3"))
    _, nav, _ = eng.run(s, 10, 5, "main")
    ones = dict(b, regime_r3=np.ones(b["T"]))
    _, nav1, _ = PortfolioEngine(ones, ExecConfig(), PortfolioConfig(regime_key="regime_r3")).run(s, 10, 5, "main")
    assert np.isfinite(nav).all() and not np.array_equal(nav, nav1)


def test_weekly_report_section(world, tmp_path):
    """C7：给了阈值，周报带截止日的市场状态；没有冻结的阈值时写明不报告。"""
    from vinf.alpha import weekly_report as W
    base, _, rec, lab, _ = world
    asof = 900
    fp = str(tmp_path / "fs.json")
    rep = W.weekly_report(base, {}, family=FAMILY, asof=asof, frozen_signs={}, regime_thresholds=rec,
                          _forward_path=fp)
    rg = rep["regime"]
    assert rg["date"] == base["dates"][asof]
    assert rg["states"] == {k: lab[k].iloc[asof] for k in (*RG.COMPONENTS, "regime")}
    assert rg["exposure"] == RG.SPEC["exposure"][lab["regime"].iloc[asof]] and sum(rg["recent"].values()) == 20
    md = W.to_markdown(rep)
    assert "## 市场状态" in md and f"综合状态 **{lab['regime'].iloc[asof]}**" in md
    rep0 = W.weekly_report(base, {}, family=FAMILY, asof=asof, frozen_signs={}, _forward_path=fp,
                           _regime_path=str(tmp_path / "none.json"))
    assert rep0["regime"] is None and "本期没有市场状态" in W.to_markdown(rep0)


def _spy_section(monkeypatch):
    seen = []
    real = RG.weekly_section

    def spy(labels, asof_row, **kw):
        seen.append(labels.copy())
        return real(labels, asof_row, **kw)
    monkeypatch.setattr(RG, "weekly_section", spy)
    return seen


def test_weekly_module_gets_only_label_columns_research_family(world, tmp_path, monkeypatch):
    """D-R3-4：研究家族在读数区间内从 base 计算，但交给周报的只有状态标签列。"""
    from vinf.alpha import weekly_report as W
    base, _, rec, _, _ = world
    seen = _spy_section(monkeypatch)
    W.weekly_report(base, {}, family=FAMILY, asof=900, frozen_signs={}, regime_thresholds=rec,
                    _forward_path=str(tmp_path / "fs.json"))
    assert len(seen) == 1 and list(seen[0].columns) == list(RG.LABEL_COLS)
    for c in RG.LABEL_COLS:                                                  # 只有状态取值，没有数值
        assert set(seen[0][c]) <= {*RG.STATES[c], RG.UNKNOWN}, c


def test_weekly_reads_production_labels_from_forward_start(tmp_path, monkeypatch):
    """D-R3-4：前推家族的周报只读生产通道给的标签序列（forward_start 及以后），不碰任何原始数据、不计算指标；
    生产通道在全部历史上计算，forward_start 当天起就没有预热空窗。"""
    from vinf.alpha import family_registry as FR
    from vinf.alpha import weekly_report as W
    fam, fs = "fwd_regime_test", "20261009"
    fp = str(tmp_path / "fs.json")
    FR.register_forward_start(fam, fs, fp)
    prod, _ = make_base(T=260, N=80, seed=5, start="2026-01-05", ext=False)        # 生产通道：全部历史
    calib, _ = make_base(T=400, N=80, seed=5, ext=False)
    rec = RG.calibrate(calib, family=FAMILY, _trials_path=str(tmp_path / "t.jsonl"))
    with pytest.raises(PermissionError, match="forward_start"):
        RG.live_labels(prod, family=FAMILY, thresholds=rec, _forward_path=fp)        # 研究家族不能走这条路
    live = RG.live_labels(prod, family=fam, thresholds=rec, _forward_path=fp)
    assert list(live.columns) == list(RG.LABEL_COLS)
    csv = RG.write_labels(live, str(tmp_path / "labels.csv"))
    d = list(prod["dates"])
    i0 = next(i for i, x in enumerate(d) if x >= fs)
    assert live["regime"].iloc[i0] != RG.UNKNOWN                                  # 没有预热空窗
    seen = _spy_section(monkeypatch)
    for name in ("indicators", "regime_labels", "load_thresholds"):            # 周报不准碰原始数据和阈值
        monkeypatch.setattr(RG, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调用")))
    asof = i0 + 3
    rep = W.weekly_report(prod, {}, family=fam, asof=asof, frozen_signs={}, regime_labels_src=csv,
                          _forward_path=fp)
    assert rep["window"][0] == fs and rep["regime"]["date"] == d[asof]
    assert rep["regime"]["states"]["regime"] == live["regime"].iloc[asof]
    assert len(seen) == 1 and list(seen[0].columns) == list(RG.LABEL_COLS)
    assert seen[0].index.min() >= fs and seen[0].index.max() == d[asof]
    rep_none = W.weekly_report(prod, {}, family=fam, asof=asof, frozen_signs={}, _forward_path=fp)
    assert rep_none["regime"] is None


def test_label_file_rejects_raw_data_columns(world, tmp_path):
    _, _, _, lab, _ = world
    with pytest.raises(ValueError, match="状态以外的列"):
        RG.read_labels(lab)                                                  # 含指标列的整表不行
    ok = RG.read_labels(RG.labels_only(lab))
    assert list(ok.columns) == list(RG.LABEL_COLS)
    bad = RG.labels_only(lab)
    bad.iloc[5, 0] = "boom"
    with pytest.raises(ValueError, match="非法取值"):
        RG.read_labels(bad)
    p = RG.write_labels(lab, str(tmp_path / "l.csv"))
    df = pd.read_csv(p, dtype=str)
    assert list(df.columns) == ["date", *RG.LABEL_COLS, "spec_hash"]
    df["spec_hash"] = "0" * 16
    df.to_csv(tmp_path / "l2.csv", index=False)
    with pytest.raises(ValueError, match="spec_hash"):
        RG.read_labels(str(tmp_path / "l2.csv"))
    assert RG.read_labels(p).equals(RG.labels_only(lab))


def test_regime_map_is_a_grid_dimension_counted_in_trials(world, tmp_path):
    """D-R3-3：仓位映射可以作为 R2 参数研究的网格维度，按网格大小计入试验次数；预热期 unknown 恒为 1.0。"""
    from vinf.alpha import param_study as PS
    base, s, rec, lab, _ = world
    b = dict(base)
    PS.add_layers(b, family=FAMILY, regime_thresholds=rec)
    spec = {"grid": {"regime_map": [[1.0, 0.8, 0.5], [1.0, 0.5, 0.0], [0.9, 0.6, 0.3]]},
            "fixed": {"regime_key": "regime_r3", "H": 10, "K": 5}}
    tp = tmp_path / "t.jsonl"
    rep = PS.run_study(b, s, spec, family=FAMILY, start_order="REVIEW_999", trials_path=str(tp),
                       forward_path=str(tmp_path / "fs.json"), n_random=2)
    with open(tp, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    assert rep["n_configs"] == 3 and [r["params"]["n_configs"] for r in rows if r["study"] == "param_study"] == [3]
    navs = [PS.run_config(b, s, dict(PS.PROD, **spec["fixed"], regime_map=m))[0] for m in spec["grid"]["regime_map"]]
    assert not np.array_equal(navs[0], navs[1])
    e = PS.regime_series(b, dict(PS.PROD, regime_key="regime_r3", regime_map=[0.9, 0.6, 0.3]))["regime_r3"]
    st = lab["regime"].to_numpy(object)
    exp = {"risk_on": 0.9, "neutral": 0.6, "risk_off": 0.3, RG.UNKNOWN: 1.0}
    np.testing.assert_array_equal(e, [exp[x] for x in st])
    np.testing.assert_array_equal(PS.regime_series(b, dict(PS.PROD, regime_key="regime_r3"))["regime_r3"],
                                  RG.exposure(lab))                         # 不给映射 = 默认 1.0 / 0.8 / 0.5
    for bad in ({"grid": {"regime_map": [[1, 0.8, 0.5], [1, 0.5, 0]]}, "fixed": {"H": 10}},      # 没有 regime_r3
                {"grid": {"regime_map": [[1, 0.8], [1, 0.5, 0]]}, "fixed": {"regime_key": "regime_r3"}},
                {"grid": {"regime_map": [[1, 0.8, 1.5], [1, 0.5, 0]]}, "fixed": {"regime_key": "regime_r3"}}):
        with pytest.raises(ValueError, match="regime_map"):
            PS.check_spec(bad, FAMILY, str(tmp_path / "fs.json"))


def test_cli_calibrate_and_freeze(world, tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import regime_calibrate as RC
    base = world[0]
    th = tmp_path / "th.json"
    rc = RC.main(["--family", FAMILY, "--start-order", "REVIEW_999", "--freeze", "--out", str(tmp_path / "o")],
                 loader=lambda fam: base, trials_path=str(tmp_path / "t.jsonl"), thresholds_path=str(th))
    assert rc == 0 and RG.load_thresholds(str(th))["thresholds"] == world[2]["thresholds"]
    assert (tmp_path / "o" / "REPORT.md").exists() and (tmp_path / "o" / "labels.csv").exists()
    with pytest.raises(SystemExit):
        RC.main(["--family", FAMILY, "--start-order", "bad"], loader=lambda fam: base)
