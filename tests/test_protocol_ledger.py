# -*- coding: utf-8 -*-
"""研究协议 / 冻结账本 / 推荐结构测试（SYSTEM_SPEC 3.2/3.3/3.6）。"""
import sys, os, json, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import pandas as pd

import vinf.research.protocol as P
from vinf.bt.frozen import FrozenLedger
from vinf.recommend.schema import Recommendation, BuyPlan, Reason, HoldingRecord, DiagnosisReport


# ---------------- 封存守卫 ----------------
def test_seal_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal.jsonl"))
    # 隔离注册表（否则 unseal 分支依赖生产 unseal_registry.json 的状态）
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(tmp_path / "unseal_registry.json"))
    (tmp_path / "unseal_registry.json").write_text(
        json.dumps({"entries": [{"study": "X", "purpose": "最终验收",
                                 "range": ["20250101", "20260630"]}]}),
        encoding="utf-8")
    # 全在封存线之前：直接通过
    assert P.guard_range("20200101", "20251231") == ("20200101", "20251231")
    # 相交：拒绝
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20250101", "20260630")
    # 显式解封：通过 + 记日志
    P.guard_range("20250101", "20260630", unseal=True, purpose="最终验收", study="X")
    with open(str(tmp_path / "unseal.jsonl"), encoding="utf-8") as _fh:
        logs = [json.loads(l) for l in _fh]
    assert len(logs) == 1 and logs[0]["purpose"] == "最终验收" and logs[0]["range"] == ["20250101", "20260630"]


def test_seal_guard_between_hole(tmp_path, monkeypatch):
    """回归（ai_review 20261010）：起点在 2020-2025 空档、终点伸进 2026 的区间
    曾因 between 早退分支不检查终点而静默放行。"""
    monkeypatch.setattr(P, "RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal.jsonl"))
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20200102", "20261009")       # 跨过封存线
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20200101", "20260930")       # _st_v2_base.py 当时的调用
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260630")       # 全在 2026 封存段内
    # 真正的空档区间（整体在 2020-2025）仍然直接通过
    assert P.guard_range("20200102", "20251231") == ("20200102", "20251231")


def test_experiment_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(P, "EXPERIMENTS_P", str(tmp_path / "exp.jsonl"))
    assert P.experiment_count() == 0
    P.register_experiment(study="s1", factor="f1", params={"a": 1},
                          start="20200101", end="20251231", metrics={"ic": 0.05})
    P.register_experiment(study="s1", factor="f2", params={}, start="20200101",
                          end="20251231", metrics={"ic": 0.03})
    P.register_experiment(study="s2", factor="f1", params={}, start="20200101",
                          end="20251231", metrics={})
    assert P.experiment_count() == 3 and P.experiment_count("s1") == 2


def test_regime_grouped_summary():
    rets = pd.Series([0.01, -0.02, 0.03, 0.02, -0.01],
                     index=["20260101", "20260102", "20260103", "20260104", "20260105"])
    labs = pd.Series(["Strong", "Weak", "Strong", "Strong", "Weak"],
                     index=["20260101", "20260102", "20260103", "20260104", "20260105"])
    s = P.regime_grouped_summary(rets, labs)
    assert s["Strong"]["n"] == 3 and s["Weak"]["n"] == 2
    assert s["Strong"]["win_rate"] == 1.0 and s["Weak"]["win_rate"] == 0.0


# ---------------- 冻结账本（哈希链，vinf/bt/frozen.py FrozenLedger） ----------------
# 2026-10-10：原 FrozenAccount（vinf/research/ledger.py）已在 71c7baa 删除，
# 移植到现行 FrozenLedger（该删除未记录在提交信息里，见 ai_review/20261010_5646f09 P2-6）。
def test_frozen_ledger_chain(tmp_path):
    led = FrozenLedger("acc_test", root=str(tmp_path))
    led.append_plan("20261008", [{"code": "600001", "board": "main"}])
    led.append_fill("20261008",
                    [{"code": "600001", "shares": 500, "px": 10.02}],
                    nav=295000.0,
                    positions=[{"code": "600001", "shares": 500}])
    ok, bad = led.verify_chain()
    assert ok and bad == 0
    ok_f, bad_f = led.verify_chain(which="fills")
    assert ok_f and bad_f == 0
    # 同日重复计划 → 拒绝（R5）
    with pytest.raises(ValueError):
        led.append_plan("20261008", [{"code": "600002", "board": "main"}])
    # 篡改计划行 → 断链
    p = str(tmp_path / "acc_test" / "plans.jsonl")
    with open(p, encoding="utf-8") as _fh:
        rows = _fh.readlines()
    r = json.loads(rows[0])
    r["targets"] = []                            # 篡改目标名单
    rows[0] = json.dumps(r, ensure_ascii=False) + "\n"
    with open(p, "w", encoding="utf-8") as _fh:
        _fh.writelines(rows)
    led2 = FrozenLedger("acc_test", root=str(tmp_path))
    ok2, bad2 = led2.verify_chain()
    assert not ok2 and bad2 == 1


# ---------------- 推荐结构 ----------------
def test_recommendation_roundtrip():
    rec = Recommendation(code="600001", name="X", theme="银行", regime="Strong",
                         buy=BuyPlan(method="auction", stop_loss=9.2, max_hold_days=8),
                         reason=Reason(factor_contribs={"a101_6": 0.9}, regime="Strong"),
                         risks=["流动性"], asof="20261008")
    d = rec.to_dict()
    assert d["buy"]["method"] == "auction" and d["reason"]["factor_contribs"]["a101_6"] == 0.9
    h = HoldingRecord(code="600001", cost=10.0, shares=500, buy_date="20261007")
    assert h.buy_date < "20261008"                        # T+1 判定素材


def test_diagnosis_schema():
    r = DiagnosisReport(code="000001", name="X", asof="20260930")
    d = r.to_dict()
    assert set(d) >= {"code", "name", "asof", "basic", "price_volume", "factors",
                      "market_env", "events", "news", "risks", "conclusion"}
