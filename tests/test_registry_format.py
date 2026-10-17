# -*- coding: utf-8 -*-
"""unseal_registry.json 的两种顶层格式（SO-20261018-01 补充二，审查方 10-18 07:15）：本机文件是顶层列表，守卫按
{"entries": [...]} 读。_load_registry 统一规范化；写回时保持文件原来的格式；格式认不出时失败即关闭、不覆盖文件。
不需要本机数据库（临时注册表文件）。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.research import protocol as P  # noqa: E402

CALLER = os.path.abspath(__file__).replace("\\", "/")
HOLD = {"study": "fam_h", "purpose": "holdout_2425", "status": "open", "max_uses": 2, "used": 0}
SEAL = {"study": "s", "purpose": "p", "range": ["20260101", "20291231"], "status": "open", "max_uses": 1, "used": 0}


@pytest.fixture
def regfile(tmp_path, monkeypatch):
    p = tmp_path / "unseal_registry.json"
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(p))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal_log.jsonl"))
    monkeypatch.setattr(P, "_detect_caller", lambda: CALLER)
    return p


def _write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_normalize_both_shapes():
    d = P.normalize_registry({"entries": [dict(HOLD)], "note": "x"})
    assert d["entries"] == [HOLD] and d["note"] == "x"
    lst = P.normalize_registry([dict(HOLD), "garbage", 3])
    assert lst["entries"] == [HOLD]                                  # 不是 dict 的元素不授予任何权限
    assert P.registry_for_file(lst) == [HOLD, "garbage", 3]          # 写回时原样保留
    assert P.registry_for_file(d) == {"note": "x", "entries": [HOLD]}  # 内部标记不写回
    for bad in (5, "x", {"entries": "nope"}, None):
        r = P.normalize_registry(bad)
        assert r["entries"] == [] and P.registry_for_file(r) is None
    assert P.normalize_registry({})["entries"] == []                 # 没有 entries 的字典：没有条目


@pytest.mark.parametrize("shape", ["list", "dict"])
def test_holdout_access_reads_and_keeps_shape(regfile, shape):
    _write(regfile, [dict(HOLD)] if shape == "list" else {"entries": [dict(HOLD)]})
    assert P.check_holdout_access("fam_h") is True
    on_disk = _read(regfile)
    assert isinstance(on_disk, list if shape == "list" else dict)    # 格式不变
    ent = on_disk[0] if shape == "list" else on_disk["entries"][0]
    assert ent["used"] == 1
    assert P.check_holdout_access("fam_h") is True                    # max_uses = 2：第 2 次也通过
    with pytest.raises(P.ResearchSealedError, match="用尽"):
        P.check_holdout_access("fam_h")
    with pytest.raises(P.ResearchSealedError, match="登记"):
        P.check_holdout_access("other_family")


def test_guard_range_with_list_registry(regfile):
    _write(regfile, [dict(SEAL), "garbage"])
    P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    on_disk = _read(regfile)
    assert isinstance(on_disk, list) and on_disk[0]["used"] == 1 and on_disk[1] == "garbage"
    with pytest.raises(P.ResearchSealedError):
        P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
    assert _read(regfile)[0]["status"] == "closed"


def test_unreadable_registry_fails_closed_and_is_not_overwritten(regfile):
    for content in ("5", '"text"', '{"entries": "nope"}', "not json"):
        regfile.write_text(content, encoding="utf-8")
        with pytest.raises(P.ResearchSealedError):
            P.check_holdout_access("fam_h")
        with pytest.raises(P.ResearchSealedError):
            P.guard_range("20260101", "20260131", unseal=True, study="s", purpose="p")
        assert regfile.read_text(encoding="utf-8") == content


def test_missing_registry_fails_closed(regfile):
    assert not regfile.exists()
    with pytest.raises(P.ResearchSealedError):
        P.check_holdout_access("fam_h")
    assert P._load_registry() == {"entries": []}


def test_unparseable_file_is_never_written(regfile, monkeypatch):
    regfile.write_text("not json", encoding="utf-8")
    reg = P._load_registry()
    assert reg["entries"] == [] and P.registry_for_file(reg) is None
    P._save_registry_entry(reg, dict(HOLD))                           # 即使有人试图保存也不覆盖
    assert regfile.read_text(encoding="utf-8") == "not json"
