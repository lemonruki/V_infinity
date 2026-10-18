# -*- coding: utf-8 -*-
"""2026 年一次性检验的配置、打分（含“剔除头部 x% + 排雷层 + Top-K”变体）、判定与运行前核对（合成数据；不读任何真实数据）。"""
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpha_synth import make_base  # noqa: E402

from vinf.alpha import y2026 as Y  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="module")
def base():
    """合成数据，日期换成 2026-01-05 起的工作日（截到 20261016）。"""
    from vinf.alpha import library as L
    L.load_all()
    b, _ = make_base(T=200, N=160, seed=91, ext=False)
    d = [x.strftime("%Y%m%d") for x in pd.bdate_range("20260105", periods=b["T"])]
    k = sum(1 for x in d if x <= "20261016")
    b = {key: (v[:k] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == b["T"] else v) for key, v in b.items()}
    b["dates"], b["T"] = d[:k], k
    return b


def _cfg(**over):
    cfg = Y.load_config()
    cfg = copy.deepcopy(cfg)
    cfg["prereg_commit"] = "abc1234"
    cfg["strategies"] = [s for s in cfg["strategies"] if s["id"] in ("zscan_a191_095", "composite_drop_top_x")]
    for s in cfg["strategies"]:
        s["status"] = "frozen"
    cfg["rules"] = [dict(cfg["rules"][0], status="frozen", factors=[["a158_QTLU20", 1], ["a191_046", 1]])]
    cfg["final_strategies"] = ["zscan_a191_095", "composite_drop_top_x"]
    cfg["max_holdings"] = 10
    cfg.update(over)
    return cfg


def _registry(**kw):
    e = {"id": "Y2026-01", "study": "y2026_oneshot", "purpose": "oneshot_2026", "status": "open", "max_uses": 1, "used": 0,
         "approved_by": "user AUTH:Y2026-ONESHOT, prereg abc1234"}
    e.update(kw)
    return {"entries": [e]}


def test_repo_config_is_not_runnable_yet_and_x_is_fixed():
    cfg = Y.load_config()
    s = {x["id"]: x for x in cfg["strategies"]}
    assert cfg["window"] == ["20260102", "20261016"] and cfg["auth"] == "AUTH:Y2026-ONESHOT" and cfg["prereg_commit"] is None
    z = s["zscan_a191_095"]
    assert z["status"] == "frozen" and (z["factor"], z["direction"], z["H"], z["K"]) == ("a191_095", 1, 15, 10)
    v = s["composite_drop_top_x"]
    assert v["drop_top_pct"] == 2 and v["base"] == "composite" and v["mine_layer"] == "L1_bottom10"
    assert "不在 W2、W3 上调 x" in v["source"]
    c = cfg["criteria"]
    assert c["strategy"] == {"ann_excess_gt": 0.0, "nw_t_ge": 2.0, "quarter_excess_ge": -0.08, "nw_lags": 10}
    assert c["rule"] == {"bottom_excess_lt": 0.0, "nw_t_le": -2.0}
    assert cfg["final_strategies"] is None and cfg["max_holdings"] is None                # 名额留空，由用户定
    assert len(cfg["strategies"]) == 5                                                     # 现在不砍掉任何一个
    w = s["model_rank_wide"]                                                               # 补充九第 3 条：只写配置
    assert w["status"] == "pending" and w["K_grid"] == [20, 30] and w["K"] is None and w["train"] == ["20200102", "20231229"]
    assert "2024–25 既不训练也不评估" in w["source"]
    assert "让出名额" in s["so02_candidate_1"]["source"]
    with pytest.raises(RuntimeError, match="final_strategies"):
        Y.active(cfg)


def test_config_validation(tmp_path):
    cfg = Y.load_config()
    bad = copy.deepcopy(cfg)
    next(s for s in bad["strategies"] if s["kind"] == "drop_top_mine_topk")["drop_top_pct"] = [0, 2, 5]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="事先固定"):
        Y.load_config(str(p))
    bad2 = copy.deepcopy(cfg)
    bad2["rules"][0]["status"] = "maybe"
    p.write_text(json.dumps(bad2, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="status"):
        Y.load_config(str(p))
    too_many = _cfg()
    too_many["strategies"] += [dict(too_many["strategies"][0], id=f"x{i}") for i in range(2)]
    too_many["final_strategies"] += ["x0", "x1"]
    with pytest.raises(RuntimeError, match="最多 3 个策略"):
        Y.active(too_many)
    with pytest.raises(RuntimeError, match="max_holdings"):
        Y.active(_cfg(max_holdings=None))
    with pytest.raises(RuntimeError, match="超过持股上限"):
        Y.active(_cfg(max_holdings=5))
    c = _cfg()
    c["strategies"].append({"id": "so02", "status": "conditional", "kind": "holdout_candidate", "cid": "x", "K": 10})
    assert [s["id"] for s in Y.active(c)[0]] == ["zscan_a191_095", "composite_drop_top_x"]
    c["final_strategies"].append("so02")
    with pytest.raises(RuntimeError, match="封存段检验"):                                  # 没通过：不能入选
        Y.active(c)
    assert len(Y.active(c, holdout_passed=True)[0]) == 3
    p2 = _cfg()
    p2["strategies"][1]["status"] = "pending"
    with pytest.raises(RuntimeError, match="还没冻结"):
        Y.active(p2)


def test_drop_top_mines_and_bottom():
    U = np.ones((2, 100), bool)
    U[1, :50] = False
    s = np.tile(np.arange(100, dtype=float), (2, 1))
    d = Y.drop_top(s, U, 5)
    assert np.isnan(d[0, 95:]).all() and np.isfinite(d[0, :95]).all()                 # 100 只 × 5% = 5 只
    assert np.isnan(d[1, 98:]).all() and np.isfinite(d[1, :98]).all()                 # 池内 50 只 × 5% = 2 只
    assert np.array_equal(Y.drop_top(s, U, 0), s) and np.isfinite(s).all()             # 原数组不变
    m = np.zeros((2, 100), bool)
    m[0, 3] = True
    assert np.isnan(Y.apply_mines(s, m)[0, 3]) and np.isfinite(Y.apply_mines(s, m)[1, 3])
    b = Y.bottom_mask(s, U, 0.1)
    assert b[0].sum() == 10 and b[0, :10].all() and b[1].sum() == 5 and b[1, 50:55].all()


def test_run_on_synthetic(base):
    cfg = _cfg()
    strategies, rules = Y.active(cfg)
    U = Y.E.default_universe(base)
    comp = np.random.default_rng(1).normal(size=(base["T"], base["N"]))
    out = Y.run(base, cfg, strategies, rules, scores={"composite": comp})
    z = out["strategies"]["zscan_a191_095"]
    assert z["verdict"] in ("存活", "淘汰", "无法评估") and z["H"] == 15 and z["K"] == 10
    assert z["first_rebalance"] > base["dates"][0]                                     # 回看期在窗口内：开头几天算不出
    assert set(z["by_quarter"]) <= {"2026Q1", "2026Q2", "2026Q3", "2026Q4"}
    v = out["strategies"]["composite_drop_top_x"]
    assert v["verdict"] in ("存活", "淘汰", "无法评估") and v["first_rebalance"] == base["dates"][0]
    r = out["rules"]["L1_bottom10"]
    assert r["periods"] > 5 and r["verdict"] in ("存活", "淘汰", "无法评估") and r["nw_lags"] == 1
    # 变体的分数：头部 2% 和排雷层标记的股票都不在候选里
    mines = Y.mine_union(base, U, [("a158_QTLU20", 1), ("a191_046", 1)], 0.1)
    sc = Y.strategy_score(base, strategies[1], U, mines, comp)
    t = 120
    idx = np.flatnonzero(U[t])
    top = idx[np.argsort(-comp[t, idx])[:int(len(idx) * 0.02)]]
    assert np.isnan(sc[t, top]).all() and np.isnan(sc[t, mines[t]]).all()
    late = dict(base)
    late["dates"] = list(base["dates"][:-1]) + ["20261019"]
    with pytest.raises(PermissionError):
        Y.run(late, cfg, strategies, rules, scores={"composite": comp})


def _write_cfg(tmp_path, cfg, name="cfg.json"):
    p = tmp_path / name
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(p), Y.config_sha256(str(p))


def _no_load(family, window):
    raise AssertionError("前置核对没通过时不应读数据")


def test_runner_preflight_and_full_run(tmp_path, base):
    import y2026_run as R
    args = ["--data", "local", "--auth", "AUTH:Y2026-ONESHOT", "--trials", str(tmp_path / "t.jsonl"),
            "--out", str(tmp_path / "o.md")]
    with pytest.raises(RuntimeError, match="预登记还没写"):
        R.main(args, loader=_no_load)                                                   # 仓库里的状态：拒绝
    p, sha = _write_cfg(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match="不一致"):
        R.main(args, loader=_no_load, config_path=p, config_sha="0" * 64)
    p2, sha2 = _write_cfg(tmp_path, _cfg(prereg_commit=None), "cfg2.json")
    with pytest.raises(RuntimeError, match="prereg_commit"):
        R.main(args, loader=_no_load, config_path=p2, config_sha=sha2)
    with pytest.raises(RuntimeError, match="授权号"):
        R.main(args[:3] + ["AUTH:OTHER"] + args[4:], loader=_no_load, config_path=p, config_sha=sha)
    pend = _cfg()
    pend["rules"][0]["status"] = "pending"
    p3, sha3 = _write_cfg(tmp_path, pend, "cfg3.json")
    with pytest.raises(RuntimeError, match="没冻结"):
        R.main(args, loader=_no_load, config_path=p3, config_sha=sha3, registry=_registry())
    for reg, msg in ((_registry(approved_by="user AUTH:Y2026-ONESHOT"), "预登记提交号"),     # 补充六第 2 条
                     (_registry(id=None), "id"), (_registry(id=""), "id"),                    # 补充十四
                     (_registry(approved_by=None), "预登记提交号"),
                     (_registry(max_uses=2), "守卫调用次数"), (_registry(used=1), "used"),
                     (_registry(purpose="holdout_2425"), "应为 1"), ({"entries": []}, "应为 1")):
        with pytest.raises(RuntimeError, match=msg):
            R.main(args, loader=_no_load, config_path=p, config_sha=sha, registry=reg)
    (tmp_path / "t.jsonl").write_text(json.dumps({"params": {"family": "y2026_oneshot"}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="只检验一次"):
        R.main(args, loader=_no_load, config_path=p, config_sha=sha, registry=_registry())
    (tmp_path / "t.jsonl").unlink()
    calls = []

    def loader(family, window, pit):
        calls.append((family, tuple(window), pit))
        return base
    comp = np.random.default_rng(1).normal(size=(base["T"], base["N"]))
    rc = R.main(args, loader=loader, config_path=p, config_sha=sha, scores={"composite": comp}, registry=_registry())
    assert rc == 0 and calls == [("y2026_oneshot", ("20260102", "20261016"), ())]
    recs = [json.loads(x) for x in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["factor"] for r in recs] == ["zscan_a191_095", "composite_drop_top_x", "L1_bottom10"]
    assert all(r["params"]["family"] == "y2026_oneshot" and r["range"] == ["20260102", "20261016"] for r in recs)
    md = (tmp_path / "o.md").read_text(encoding="utf-8")
    js = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    assert js["config_sha256"] == sha and js["holdout_candidate_kept"] is False
    assert "zscan_a191_095" in md and "显著" not in md and "有效" not in md
    with pytest.raises(RuntimeError, match="已存在|只检验一次"):
        R.main(args, loader=loader, config_path=p, config_sha=sha, scores={"composite": comp}, registry=_registry())


def test_load_local_goes_through_oneshot_guard(monkeypatch):
    """读数据接上 oneshot_2026 守卫：load_base 带 seal_purpose = oneshot_2026；用 PIT 网格时 PITGrids 也带上，守卫调用 2 次。"""
    import research_engine as RE
    import y2026_run as R
    from vinf.bt import engine2
    from vinf.data import core
    from vinf.data import pit_grids as PG
    seen = {}

    class Con:
        def close(self):
            seen["closed"] = True
    monkeypatch.setattr(core, "connect_ro", lambda: Con())

    def lb(con, start, end, family, seal_purpose):
        seen["load_base"] = (start, end, family, seal_purpose)
        return {"dates": ["20260105"], "codes": ["600000"], "T": 1, "N": 1}
    monkeypatch.setattr(RE, "load_base", lb)
    monkeypatch.setattr(engine2, "augment_base", lambda b, con: b)

    class G:
        def __init__(self, con, dates, codes, *, family, seal_purpose):
            seen["pit"] = (family, seal_purpose)

        def top10(self):
            return {"top10_ratio": "g"}
    monkeypatch.setattr(PG, "PITGrids", G)
    b = R.load_local("y2026_oneshot", ["20260102", "20261016"], ("top10",))
    assert seen["load_base"] == ("20260102", "20261016", "y2026_oneshot", "oneshot_2026")
    assert seen["pit"] == ("y2026_oneshot", "oneshot_2026") and b["top10_ratio"] == "g" and seen["closed"]
    assert R.guard_calls(()) == 1 and R.guard_calls(("top10",)) == 2


def test_holdout_candidate_kept_only_if_survived(tmp_path):
    import y2026_run as R
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"candidates": {"c1": {"verdict": "存活"}, "c2": {"verdict": "淘汰"}}}), encoding="utf-8")
    assert R.holdout_passed(str(p), "c1") and not R.holdout_passed(str(p), "c2") and not R.holdout_passed(None, "c1")
