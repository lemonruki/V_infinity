# -*- coding: utf-8 -*-
"""C7 衰减监控与周报：滚动 IC 只用截止日已知的数据；方向反转的特征会报警、稳定的不报警；
前推账户与同口径随机组合对照；S10 守卫；按周批量；Markdown 报告。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import family_registry as FR  # noqa: E402
from vinf.alpha import sign_freeze as SF  # noqa: E402
from vinf.alpha import weekly_report as W  # noqa: E402
from vinf.alpha.bridge import replay  # noqa: E402

FAMILY = "c7_test"
H = 10


@pytest.fixture(scope="module")
def world():
    base, s = make_base(T=520, N=260, seed=21, ext=False)   # 股票池约 60%，IC 要求截面 ≥ 100
    noise = np.random.default_rng(2121).standard_normal(s.shape)   # 与信号的种子分开
    return base, s, noise


def _flip(s, at):
    f = s.copy()
    f[at:] *= -1
    return f


def test_planted_vs_noise_metrics(world):
    base, s, noise = world
    rep = W.weekly_report(base, {"planted": s, "noise": noise}, family=FAMILY, asof=500,
                          sign_priors={"planted": 1}, h=H)
    p, n = rep["features"]["planted"], rep["features"]["noise"]
    assert p["ic_all"] > 0.1 and p["t_all"] > 3
    assert abs(n["ic_all"]) < 0.03
    assert p["expected_sign"] == 1 and p["sign_source"] == "prior"
    # sign_prior 缺省为 0 且没有冻结方向 → 不报警（D-C7-2：不按滚动历史定方向）
    assert n["expected_sign"] is None and n["sign_source"] == "none" and not n["alarm"]
    assert not p["alarm"] and rep["alerts"] == []
    assert rep["asof"] == base["dates"][500]


def test_report_uses_only_data_known_at_asof(world):
    """截止日之后的价格、成交、特征全部改掉，报告（含账户对照）必须完全不变。"""
    base, s, noise = world
    asof = 400
    nav = np.full(base["T"], np.nan)
    nav[300:] = 1e6 * np.cumprod(1 + np.random.default_rng(3).normal(0, 0.01, base["T"] - 300))
    kw = dict(family=FAMILY, asof=asof, h=H, sign_priors={"planted": 1},
              accounts={"acc": nav}, account_kw={"n_random": 5, "seed": 1})
    r0 = W.weekly_report(base, {"planted": s, "noise": noise}, **kw)

    b2 = dict(base)
    rng = np.random.default_rng(99)
    for k in ("ohfq", "chfq"):
        g = b2[k].copy()
        g[asof + 1:] *= np.exp(rng.normal(0, 0.2, g[asof + 1:].shape))
        b2[k] = g
    s2, n2, nav2 = s.copy(), noise.copy(), nav.copy()
    s2[asof + 1:] = rng.standard_normal(s2[asof + 1:].shape)
    n2[asof + 1:] = 0
    nav2[asof + 1:] = 1.0
    kw["accounts"] = {"acc": nav2}
    r1 = W.weekly_report(b2, {"planted": s2, "noise": n2}, **kw)
    assert r0 == r1 or _deep_equal(r0, r1)


def _deep_equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


def test_ic_window_ends_at_label_realization(world):
    """第 asof−h−1 行的标签恰好在 asof 开盘实现，计入；第 asof−h 行的不计入。"""
    base, s, _ = world
    asof = 300
    r = W.feature_monitor(base, s, asof=asof, h=H, sign_prior=1)
    s2 = s.copy()
    s2[asof - H:] = np.random.default_rng(5).standard_normal(s2[asof - H:].shape)
    assert W.feature_monitor(base, s2, asof=asof, h=H, sign_prior=1) == r
    s3 = s.copy()
    s3[asof - H - 1] = np.random.default_rng(6).standard_normal(s3.shape[1])
    assert W.feature_monitor(base, s3, asof=asof, h=H, sign_prior=1)["ic_20"] != r["ic_20"]


def test_flipped_feature_alarms_stable_does_not(world):
    base, s, _ = world
    flip_at = 400
    f = _flip(s, flip_at)
    feats = {"flip": f, "stable": s}
    pri = {"flip": 1, "stable": 1}
    before = W.weekly_report(base, feats, family=FAMILY, asof=flip_at + H, sign_priors=pri, h=H)
    assert before["alerts"] == []
    after = W.weekly_report(base, feats, family=FAMILY, asof=flip_at + H + 1 + 45,
                            sign_priors=pri, h=H)
    assert after["alerts"] == ["flip"]
    assert after["features"]["flip"]["streak"] >= 3 and after["features"]["flip"]["z"] <= -2
    assert after["features"]["flip"]["ic_20"] < 0


def test_negative_sign_prior_is_respected(world):
    """sign_prior = −1 的特征：IC 一直为负是正常的，转正才报警。"""
    base, s, _ = world
    f = _flip(-s, 400)                                  # 前段 IC 为负（符合预期），之后转正
    r = W.weekly_report(base, {"neg": f}, family=FAMILY, asof=400 + H + 1 + 45,
                        sign_priors={"neg": -1}, h=H)
    assert r["features"]["neg"]["expected_sign"] == -1 and r["alerts"] == ["neg"]
    r0 = W.weekly_report(base, {"neg": -s}, family=FAMILY, asof=400 + H + 1 + 45,
                         sign_priors={"neg": -1}, h=H)
    assert r0["alerts"] == []


def test_week_ends_and_batch(world):
    base, s, _ = world
    we = W.week_ends(base["dates"])
    assert we == sorted(we) and we[-1] == base["T"] - 1
    import pandas as pd
    d = pd.to_datetime(base["dates"], format="%Y%m%d")
    for a, b in zip(we[:-1], we[1:]):
        assert d[a].isocalendar()[:2] != d[b].isocalendar()[:2]
        assert d[a + 1].isocalendar()[:2] != d[a].isocalendar()[:2]      # 周内最后一个交易日
    start, end = base["dates"][440], base["dates"][500]
    reps = W.weekly_batch(base, {"s": s}, family=FAMILY, start=start, end=end, h=H)
    exp = [i for i in we if start <= base["dates"][i] <= end]
    assert [r["asof"] for r in reps] == [base["dates"][i] for i in exp]


def test_account_vs_random(world):
    base, s, _ = world
    a0, asof = 200, 500
    sub = W._slice_base(base, a0, asof)
    good = replay(sub, s[a0: asof + 1], top_n=None)["nav"]
    nav = np.full(base["T"], np.nan)
    nav[a0: asof + 1] = good
    r = W.account_vs_random(base, nav, asof=asof, n_random=20, seed=4)
    assert r["n_random"] == 20 and r["n_days"] == asof - a0 + 1
    assert r["random_p05"] <= r["random_median"] <= r["random_p95"]
    assert r["account_return"] == pytest.approx(good[-1] / good[0] - 1)
    assert r["percentile"] >= 0.9                     # 植入信号的账户位于随机分布上端
    assert W.account_vs_random(base, nav, asof=asof, n_random=20, seed=4) == r   # 固定种子可复现
    empty = W.account_vs_random(base, np.full(base["T"], np.nan), asof=asof)
    assert empty == {"n_days": 0}


def test_slice_base_shifts_dividends(world):
    base, _, _ = world
    b = dict(base)
    b["dividends"] = [(3, 10, 0.1), (4, 250, 0.2), (5, 600, 0.3)]
    sub = W._slice_base(b, 200, 400)
    assert sub["T"] == 201 and sub["dates"][0] == base["dates"][200]
    assert sub["dividends"] == [(4, 50, 0.2)]
    assert sub["ohfq"].shape == (201, base["N"])


def test_s10_guard_without_forward_start(tmp_path):
    fp = str(tmp_path / "fs.json")
    base, s = make_base(T=1100, N=40, seed=8, ext=False)
    d = base["dates"]
    last_ok = max(i for i, x in enumerate(d) if x <= FR.DESIGN_TO)
    with pytest.raises(ValueError, match="family"):
        W.weekly_report(base, {"s": s}, family="", asof=300, h=H, _forward_path=fp)
    W.weekly_report(base, {"s": s}, family=FAMILY, asof=last_ok, h=H, _forward_path=fp)
    for fam in (FAMILY, "A1016"):                      # A1016 没登记 forward_start，同样只能回放设计期
        with pytest.raises(PermissionError, match="封存线"):
            W.weekly_report(base, {"s": s}, family=fam, asof=last_ok + 1, h=H, _forward_path=fp)
    with pytest.raises(PermissionError, match="封存线"):
        W.weekly_batch(base, {"s": s}, family=FAMILY, start=d[last_ok - 3], h=H, _forward_path=fp)


def test_rows_before_design_window_are_not_read(tmp_path):
    base, s = make_base(T=400, N=260, seed=9, start="2019-06-03", ext=False)
    d = base["dates"]
    a = next(i for i, x in enumerate(d) if x >= FR.DESIGN_FROM)
    assert a > 50
    kw = dict(family=FAMILY, asof=380, h=H, sign_priors={"s": 1}, _forward_path=str(tmp_path / "f"))
    r0 = W.weekly_report(base, {"s": s}, **kw)
    assert r0["window"][0] == d[a]
    b2 = dict(base)
    for k in ("ohfq", "chfq", "total_mv"):
        g = b2[k].copy()
        g[:a] *= 3.0
        b2[k] = g
    s2 = s.copy()
    s2[:a] = 0
    assert _deep_equal(W.weekly_report(b2, {"s": s2}, **kw), r0)


def test_forward_family_reads_only_from_forward_start(tmp_path):
    fp = str(tmp_path / "fs.json")
    base, s = make_base(T=300, N=260, seed=10, start="2026-09-01", ext=False)
    d = base["dates"]
    fs_i = next(i for i, x in enumerate(d) if x >= "20261009")
    FR.register_forward_start("fwd_test", d[fs_i], path=fp)
    kw = dict(family="fwd_test", h=H, sign_priors={"s": 1}, _forward_path=fp)
    with pytest.raises(PermissionError, match="forward_start"):
        W.weekly_report(base, {"s": s}, asof=fs_i - 1, **kw)
    r0 = W.weekly_report(base, {"s": s}, asof=290, **kw)
    assert r0["window"] == [d[fs_i], d[290]]
    assert r0["features"]["s"]["ic_all"] > 0.1
    # forward_start 之前（含已暴露的 2026-09）的数据改成任何值，报告都不变
    b2 = dict(base)
    for k in ("ohfq", "chfq"):
        g = b2[k].copy()
        g[:fs_i] *= 5.0
        b2[k] = g
    s2 = s.copy()
    s2[:fs_i] = -s2[:fs_i]
    assert _deep_equal(W.weekly_report(b2, {"s": s2}, asof=290, **kw), r0)
    # 没登记的家族在同一份数据上不能出报告
    with pytest.raises(PermissionError):
        W.weekly_report(base, {"s": s}, family=FAMILY, asof=290, h=H, _forward_path=fp)


def test_forward_start_registration_is_frozen(tmp_path):
    fp = str(tmp_path / "fs.json")
    assert FR.load_forward_starts(fp) == {}
    for bad in ("20260930", "20240102", "2026-10-09"):
        with pytest.raises(ValueError):
            FR.register_forward_start("x", bad, path=fp)
    FR.register_forward_start("x", "20261012", path=fp)
    FR.register_forward_start("x", "20261012", path=fp)          # 同一日期：幂等
    with pytest.raises(PermissionError, match="冻结"):
        FR.register_forward_start("x", "20261019", path=fp)
    assert FR.forward_start("x", fp) == "20261012" and FR.forward_start("y", fp) is None
    with open(fp, "w", encoding="utf-8") as f:                  # 手改成封存段的日期也会被读入时拒绝
        f.write('{"x": "20250102"}')
    with pytest.raises(ValueError):
        FR.load_forward_starts(fp)
    # 仓库里的登记表：A1016 的前推起始日 20261012（Zcode 在 main 上登记，提交 aa336c0；合并 PR #28 时并入，审查方 10-18 03:35 同意）
    assert FR.load_forward_starts() == {"A1016": "20261012"}


def test_frozen_sign_uses_only_elimination_window(tmp_path):
    base, s = make_base(T=1000, N=260, seed=11, ext=False)
    d = base["dates"]
    end = max(i for i, x in enumerate(d) if x <= SF.ELIM_TO)
    p, tp = str(tmp_path / "signs.json"), tmp_path / "trials.jsonl"
    with pytest.raises(ValueError, match="family"):
        SF.freeze_sign("my_feat", base, s, family="", path=p, _trials_path=str(tp))
    # 淘汰窗口之后反号、价格乱改，不影响冻结出来的方向和 IC
    b2 = dict(base)
    g = b2["ohfq"].copy()
    g[end + 1:] *= np.exp(np.random.default_rng(1).normal(0, 0.3, g[end + 1:].shape))
    b2["ohfq"] = g
    f2 = _flip(s, end + 1)
    ic_a, w = SF.elim_window_ic(base, s, h=H)
    ic_b, _ = SF.elim_window_ic(b2, f2, h=H)
    np.testing.assert_array_equal(ic_a, ic_b)
    assert w == (d[0], d[end])
    rec = SF.freeze_sign("my_feat", b2, f2, family="synthetic_test", h=H, path=p, _trials_path=str(tp))
    assert rec["sign"] == 1 and rec["window"] == [d[0], d[end]]
    # 冻结后不再重算：换成反号特征也返回原记录
    again = SF.freeze_sign("my_feat", base, -s, family="synthetic_test", h=H, path=p,
                           _trials_path=str(tp))
    assert again == rec and SF.frozen_sign("my_feat", p) == 1
    assert len(tp.read_text(encoding="utf-8").splitlines()) == 1   # 只算过一次、登记一次
    # 仓库里的登记表（SO-20261012-01 写入 5 条）：方向都是 ±1，窗口都在淘汰窗口内，都是 sign_prior = 0 的特征
    import importlib, pkgutil  # noqa: E401
    import vinf.alpha as A
    from vinf.alpha import registry as R
    for m in sorted(m.name for m in pkgutil.iter_modules(A.__path__) if m.name.startswith("features_")):
        importlib.import_module(f"vinf.alpha.{m}")      # 按模块名排序登记（与 export_registry 一致）
    for n, r in SF.load_frozen_signs().items():
        assert r["sign"] in (1, -1) and SF.ELIM_FROM <= r["window"][0] and r["window"][1] <= SF.ELIM_TO, n
        assert n not in R.REGISTRY or R.get(n).sign_prior == 0, n


def test_freeze_refuses_features_with_a_prior(tmp_path):
    import vinf.alpha.features_daily  # noqa: F401  登记特征
    from vinf.alpha import registry as R
    name = next(n for n in R.names() if R.get(n).sign_prior != 0)
    base, s = make_base(T=300, N=60, seed=1, ext=False)
    with pytest.raises(ValueError, match="sign_prior"):
        SF.freeze_sign(name, base, s, family="synthetic_test", path=str(tmp_path / "x.json"),
                       _trials_path=str(tmp_path / "t.jsonl"))


def test_monitor_uses_frozen_sign_for_zero_prior(world):
    base, s, _ = world
    f = _flip(s, 400)
    asof = 400 + H + 1 + 45
    r = W.weekly_report(base, {"f": f}, family=FAMILY, asof=asof, h=H, frozen_signs={"f": 1})
    assert r["features"]["f"]["sign_source"] == "frozen" and r["alerts"] == ["f"]
    r = W.weekly_report(base, {"f": f}, family=FAMILY, asof=asof, h=H, frozen_signs={})
    assert r["features"]["f"]["expected_sign"] is None and r["alerts"] == []


def test_registry_export_shows_frozen_sign(tmp_path, monkeypatch):
    import vinf.alpha.features_fin  # noqa: F401
    from vinf.alpha import registry as R
    zero = [n for n in R.names() if R.get(n).sign_prior == 0]
    assert zero
    p = tmp_path / "signs.json"
    p.write_text('{"%s": {"sign": -1}}' % zero[0], encoding="utf-8")
    monkeypatch.setattr(SF, "DEFAULT_PATH", str(p))
    md = R.export_markdown()
    assert f"| {zero[0]} |" in md and "未知（冻结 −）" in md


def test_markdown(world):
    base, s, noise = world
    nav = np.full(base["T"], np.nan)
    nav[400:] = np.linspace(1e6, 1.05e6, base["T"] - 400)
    rep = W.weekly_report(base, {"stable": s, "flip": _flip(s, 400), "noise": noise},
                          family=FAMILY, asof=400 + H + 1 + 45,
                          sign_priors={"stable": 1, "flip": 1}, h=H,
                          accounts={"main_300k": nav, "empty": np.full(base["T"], np.nan)},
                          account_kw={"n_random": 5})
    md = W.to_markdown(rep)
    for k in ("## 滚动 IC", "## 报警", "## 前推账户与随机组合对照", "不构成显著性结论",
              "**报警**", "未冻结（不报警）", "读数区间", "main_300k", "| empty | 0 |"):
        assert k in md
    assert "flip：近期 IC" in md and "stable：" not in md
    early = W.to_markdown(W.weekly_report(base, {"s": s}, family=FAMILY, asof=5, h=H))
    assert "样本不足" in early and "- 无" in early
