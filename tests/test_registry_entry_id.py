# -*- coding: utf-8 -*-
"""[守卫] 注册表写回按条目 id 定位（SO-20261018-01 补充十四，审查方 10-18 20:15）。

本机真实注册表出现的异常：两条 combo_holdout_2425 / holdout_2425 条目，旧的一条 closed、已用 2 次，今天新登记的一条
open。检验跑完后旧条目被新条目的内容覆盖成 open、已用 2 次，新条目 open、已用 1 次。原因：_save_registry_entry 按
(study, purpose) 找“第一个匹配”的条目写回——第一次调用把新条目的内容写到了旧条目的位置上（旧条目被复活），第二次调用
匹配到的就是被复活的旧条目。b50a843 和 #32（23d7f8e）的写回逻辑相同，都有这个问题；#32 的读回核对也按第一个匹配
核对，核对的正好是被写错的那条，所以没有拦下。

修复（改守卫，理由见 PR）：每个条目要有唯一的 id，写回按 id 定位；同一 (study, purpose) 有不止一条 open 条目直接拒绝；
写回前备份，写回后重读核对“只有目标条目变了”，否则拒绝；每次写回在 unseal_log 追加一条（id、used 从几到几）。
不需要本机数据库（临时注册表文件）。"""
import glob
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.research import protocol as P  # noqa: E402

CALLER = os.path.abspath(__file__).replace("\\", "/")
OLD = {"id": "R008", "study": "combo_holdout_2425", "purpose": "holdout_2425", "status": "closed", "max_uses": 2,
       "used": 2, "approved_by": "user 10-13", "note": "旧条目"}
NEW = {"id": "R033", "study": "combo_holdout_2425", "purpose": "holdout_2425", "status": "open", "max_uses": 3,
       "used": 0, "approved_by": "user 10-18", "note": "今天新登记"}
SEAL_OLD = {"id": "S001", "study": "s", "purpose": "p", "range": ["20260101", "20291231"], "status": "closed",
            "max_uses": 1, "used": 1}
SEAL_NEW = {"id": "S002", "study": "s", "purpose": "p", "range": ["20260101", "20291231"], "status": "open",
            "max_uses": 3, "used": 0}
OTHER = {"id": "X001", "study": "unrelated", "purpose": "holdout_2425", "status": "open", "max_uses": 1, "used": 0}


@pytest.fixture
def regfile(tmp_path, monkeypatch):
    p = tmp_path / "unseal_registry.json"
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(p))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal_log.jsonl"))
    monkeypatch.setattr(P, "REGISTRY_CHAIN_P", str(tmp_path / "registry_changes.jsonl"))
    monkeypatch.setattr(P, "_detect_caller", lambda: CALLER)
    return p


def _write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _entries(p):
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else raw["entries"]


def _log(p):
    f = p.parent / "unseal_log.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


# ---------------- 复现（修复前失败） ----------------

@pytest.mark.parametrize("shape", ["list", "dict"])
def test_closed_duplicate_is_never_touched_holdout(regfile, shape):
    """两条相同 study + purpose：一条 closed（在前）、一条 open。两次守卫调用之后，只有 open 那条 used + 2，closed 那条完全不变。"""
    ents = [dict(OLD), dict(OTHER), dict(NEW)]
    _write(regfile, ents if shape == "list" else {"entries": ents})
    assert P.check_holdout_access("combo_holdout_2425") is True
    assert P.check_holdout_access("combo_holdout_2425") is True
    after = _entries(regfile)
    assert after[0] == OLD                                       # 旧条目一个字段都没变
    assert after[1] == OTHER
    assert after[2] == dict(NEW, used=2)


def test_closed_duplicate_is_never_touched_guard_range(regfile):
    _write(regfile, [dict(SEAL_OLD), dict(SEAL_NEW)])
    for _ in range(2):
        P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    after = _entries(regfile)
    assert after[0] == SEAL_OLD and after[1] == dict(SEAL_NEW, used=2)


# ---------------- 修复后的规则 ----------------

def test_two_open_entries_same_key_denied(regfile):
    _write(regfile, [dict(NEW), dict(NEW, id="R034")])
    before = regfile.read_text(encoding="utf-8")
    with pytest.raises(P.ResearchSealedError, match="不止一条"):
        P.check_holdout_access("combo_holdout_2425")
    _write(regfile, [dict(SEAL_NEW), dict(SEAL_NEW, id="S003", range=["20270101", "20271231"])])
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    assert [e["used"] for e in _entries(regfile)] == [0, 0]
    _write(regfile, [dict(NEW), dict(NEW, id="R034")])
    assert regfile.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("bad", [{"id": None}, {"id": ""}, {"id": 7}, "missing"])
def test_counted_entry_needs_an_id(regfile, bad):
    e = dict(NEW)
    if bad == "missing":
        e.pop("id")
    else:
        e.update(bad)
    _write(regfile, [e])
    with pytest.raises(P.ResearchSealedError, match="id"):
        P.check_holdout_access("combo_holdout_2425")
    assert _entries(regfile)[0].get("used") == 0


def test_duplicate_ids_denied(regfile):
    _write(regfile, [dict(OTHER, id="R033"), dict(NEW)])
    with pytest.raises(P.ResearchSealedError, match="id"):
        P.check_holdout_access("combo_holdout_2425")
    assert [e["used"] for e in _entries(regfile)] == [0, 0]


def test_backup_and_log_per_writeback(regfile):
    _write(regfile, [dict(OLD), dict(NEW)])
    original = regfile.read_text(encoding="utf-8")
    P.check_holdout_access("combo_holdout_2425")
    P.check_holdout_access("combo_holdout_2425")
    baks = sorted(glob.glob(str(regfile) + ".bak.*"))
    assert len(baks) == 2
    with open(baks[0], encoding="utf-8") as fh:
        assert fh.read() == original                              # 第一次写回之前的原文件
    recs = [r for r in _log(regfile) if r.get("event") == "registry_writeback"]
    assert [(r["id"], r["used_from"], r["used_to"]) for r in recs] == [("R033", 0, 1), ("R033", 1, 2)]
    assert all(r["study"] == "combo_holdout_2425" and r["backup"] in baks for r in recs)
    assert all(r["guard"] == "check_holdout_access" and r["caller"] == CALLER for r in recs)   # 补充十五第 3 条
    chain = P.read_chain()
    assert len(chain) == 2 and P.verify_chain(chain) == [] and chain[0]["prev_hash"] == "genesis"
    assert chain[-1]["after_sha256"] == P._file_sha256(str(regfile))
    assert chain[0]["after_sha256"] == chain[1]["before_sha256"]


def test_chain_tamper_detected_and_blocks_writes(regfile):
    _write(regfile, [dict(NEW)])
    P.check_holdout_access("combo_holdout_2425")
    chain_p = regfile.parent / "registry_changes.jsonl"
    rec = json.loads(chain_p.read_text(encoding="utf-8"))
    rec["used_to"] = 5
    chain_p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    assert P.verify_chain(P.read_chain())
    with pytest.raises(P.ResearchSealedError, match="哈希链"):
        P.check_holdout_access("combo_holdout_2425")


def test_entry_changed_on_disk_since_read_denied(regfile, monkeypatch):
    """守卫读到条目之后、写回之前文件被别的进程改了（目标条目的 used 不再是读到的值）：拒绝，不覆盖别人的改动。"""
    _write(regfile, [dict(NEW)])
    real = P._load_registry
    calls = []

    def racing():
        calls.append(1)
        if len(calls) == 2:                                       # 写回前重读文件时：别的进程刚刚用掉一次
            _write(regfile, [dict(NEW, used=1)])
        return real()
    monkeypatch.setattr(P, "_load_registry", racing)
    with pytest.raises(P.ResearchSealedError, match="改动"):
        P.check_holdout_access("combo_holdout_2425")
    assert _entries(regfile)[0]["used"] == 1


def test_readback_other_entry_changed_denied(regfile, monkeypatch):
    """写回之后重读：除目标条目外有别的条目变了（或条目数变了）→ 拒绝，并恢复备份。"""
    _write(regfile, [dict(OLD), dict(NEW)])
    original = regfile.read_text(encoding="utf-8")
    real = P._write_registry_file

    def corrupt(out):
        ents = out if isinstance(out, list) else out["entries"]
        ents[0] = dict(ents[0], status="open")                    # 模拟写错了位置
        return real(out)
    monkeypatch.setattr(P, "_write_registry_file", corrupt)
    with pytest.raises(P.ResearchSealedError, match="只能改动"):
        P.check_holdout_access("combo_holdout_2425")
    assert regfile.read_text(encoding="utf-8") == original        # 已恢复成写回之前的样子


def test_backup_failure_denies(regfile, monkeypatch):
    _write(regfile, [dict(NEW)])

    def boom(*a, **k):
        raise OSError("不能备份")
    monkeypatch.setattr(P.shutil, "copy2", boom)
    with pytest.raises(P.ResearchSealedError, match="备份"):
        P.check_holdout_access("combo_holdout_2425")
    assert _entries(regfile)[0]["used"] == 0


def test_uncounted_entries_need_no_id(regfile):
    """max_uses = -1（不限次，例如生产读取）不写回，不要求 id；但同一 (study, purpose) 有两条 open 仍然拒绝。"""
    e = {"study": "prod", "purpose": "pp", "range": ["20260101", "20991231"], "status": "open", "max_uses": -1}
    _write(regfile, [e])
    P.guard_range("20260101", "20260131", unseal=True, study="prod", purpose="pp")
    assert _entries(regfile) == [e] and not glob.glob(str(regfile) + ".bak.*")
    _write(regfile, [e, dict(e)])
    with pytest.raises(P.ResearchSealedError, match="不止一条"):
        P.guard_range("20260101", "20260131", unseal=True, study="prod", purpose="pp")


def test_audit_script_is_read_only(regfile, capsys):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import registry_audit as A
    ents = [dict(OLD), dict(NEW), dict(NEW, id="R034"), dict(OTHER, id="R008"),
            {"study": "q", "purpose": "p", "status": "open", "max_uses": 1, "used": 0}]
    _write(regfile, ents)
    before = regfile.read_text(encoding="utf-8")
    out = A.main(["--registry", str(regfile)])
    assert regfile.read_text(encoding="utf-8") == before and not glob.glob(str(regfile) + ".bak.*")
    assert out["counted_without_id"] == [4] and out["duplicate_ids"] == ["R008"]
    assert list(out["multiple_open"]) == ["combo_holdout_2425 / holdout_2425"]
    assert [x["index"] for x in out["same_key_entries"]["combo_holdout_2425 / holdout_2425"]] == [0, 1, 2]
    assert "需要先整理" in capsys.readouterr().out
