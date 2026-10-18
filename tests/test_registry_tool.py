# -*- coding: utf-8 -*-
"""scripts/registry_tool.py（补充十五第 2 条）：注册表只能经由它修改；add / close / migrate-ids 都备份、读回核对、
记哈希链；migrate-ids 先 dry-run；verify 发现绕过工具的改动。临时注册表，不需要本机数据库。"""
import glob
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from vinf.research import protocol as P  # noqa: E402
import registry_tool as RT  # noqa: E402

CALLER = os.path.abspath(__file__).replace("\\", "/")
# 本机现状的样子（补充十四）：旧条目被新条目的内容覆盖，两条都没有 id、都是 open
CLONE = {"study": "combo_holdout_2425", "purpose": "holdout_2425", "status": "open", "max_uses": 3, "used": 2,
         "approved_by": "user 10-18"}
NEW = dict(CLONE, used=1)
PROD = {"study": "A1016", "purpose": "production_planfill", "status": "open", "max_uses": -1,
        "range": ["20260101", "20991231"]}


@pytest.fixture
def regfile(tmp_path, monkeypatch):
    p = tmp_path / "unseal_registry.json"
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(p))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal_log.jsonl"))
    monkeypatch.setattr(P, "REGISTRY_CHAIN_P", None)                      # 跟着注册表走
    monkeypatch.setattr(P, "_detect_caller", lambda: CALLER)
    p.write_text(json.dumps([dict(CLONE), dict(PROD), dict(NEW)], ensure_ascii=False), encoding="utf-8")
    return p


def _ents(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_repair_flow_like_the_local_registry(regfile, capsys):
    assert RT.main(["verify"]) == 1                                         # 没有 id、两条 open
    out = capsys.readouterr().out
    assert "计次条目没有 id" in out and "不止一条 open" in out
    before = regfile.read_text(encoding="utf-8")
    assert RT.main(["migrate-ids"]) == 0                                    # dry-run：只输出差异
    out = capsys.readouterr().out
    assert "dry-run" in out and '"new_id": "R001"' in out and '"new_id": "R003"' in out
    assert regfile.read_text(encoding="utf-8") == before and not glob.glob(str(regfile) + ".bak.*")
    assert RT.main(["migrate-ids", "--apply"]) == 0
    ents = _ents(regfile)
    assert [e["id"] for e in ents] == ["R001", "R002", "R003"]
    assert [{k: v for k, v in e.items() if k != "id"} for e in ents] == [CLONE, PROD, NEW]   # 其他字段不动
    assert RT.main(["close", "--id", "R001", "--reason", "补充十四：被新条目内容覆盖的旧条目"]) == 0
    assert RT.main(["close", "--id", "R003", "--reason", "封存段检验已完成"]) == 0
    capsys.readouterr()
    assert RT.main(["verify"]) == 0, capsys.readouterr().out
    chain = P.read_chain()
    assert [r["op"] for r in chain] == ["migrate-ids", "close", "close"] and P.verify_chain(chain) == []
    assert len(glob.glob(str(regfile) + ".bak.*")) == 3
    assert chain[-1]["after_sha256"] == P._file_sha256(str(regfile))


def test_add_and_guard_share_the_chain(regfile, capsys):
    RT.main(["migrate-ids", "--apply"])
    RT.main(["close", "--id", "R001", "--reason", "x"])
    RT.main(["close", "--id", "R003", "--reason", "x"])
    assert RT.main(["add", "--id", "Y2026-01", "--study", "fam", "--purpose", "holdout_2425", "--max-uses", "2",
                    "--approved-by", "user AUTH:TEST"]) == 0
    assert P.check_holdout_access("fam") is True                            # 守卫的写回记在同一条链上
    capsys.readouterr()
    assert RT.main(["verify"]) == 0, capsys.readouterr().out
    assert [r["op"] for r in P.read_chain()][-2:] == ["add", "guard_writeback"]
    # 已有 open 条目、重复 id、缺授权 → 拒绝
    for args in (["--id", "Y2026-02", "--study", "fam", "--purpose", "holdout_2425"],
                 ["--id", "Y2026-01", "--study", "fam2", "--purpose", "holdout_2425"]):
        assert RT.main(["add", *args, "--max-uses", "1", "--approved-by", "u"]) == 2
    assert RT.main(["add", "--id", "Z", "--study", "z", "--purpose", "p", "--max-uses", "1", "--approved-by", " "]) == 2
    assert RT.main(["add", "--id", "Z", "--study", "z", "--purpose", "p", "--max-uses", "0", "--approved-by", "u"]) == 2
    assert RT.main(["close", "--id", "R001", "--reason", "x"]) == 2         # 已经 closed
    assert RT.main(["close", "--id", "nope", "--reason", "x"]) == 2


def test_edit_outside_the_tool_is_detected_and_blocks_writes(regfile, capsys):
    RT.main(["migrate-ids", "--apply"])
    ents = _ents(regfile)
    ents[0]["used"] = 0                                                     # 有人直接改了文件
    regfile.write_text(json.dumps(ents, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()
    assert RT.main(["verify"]) == 1
    assert "绕过 registry_tool.py" in capsys.readouterr().out
    assert RT.main(["close", "--id", "R001", "--reason", "x"]) == 2
    assert _ents(regfile)[0]["status"] == "open"


def test_tampered_chain_blocks_writes(regfile, capsys):
    RT.main(["migrate-ids", "--apply"])
    cp = P.chain_path()
    with open(cp, encoding="utf-8") as fh:
        rec = json.loads(fh.read())
    rec["changes"][0]["new_id"] = "X"
    with open(cp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    assert RT.main(["close", "--id", "R001", "--reason", "x"]) == 2
    capsys.readouterr()
    assert RT.main(["verify"]) == 1 and "hash" in capsys.readouterr().out


def test_failed_readback_restores_and_refuses(regfile, monkeypatch):
    RT.main(["migrate-ids", "--apply"])
    before = regfile.read_text(encoding="utf-8")
    real = P._write_registry_file

    def corrupt(out):
        out[1] = dict(out[1], status="closed")                              # 写错了别的条目
        return real(out)
    monkeypatch.setattr(P, "_write_registry_file", corrupt)
    assert RT.main(["close", "--id", "R001", "--reason", "x"]) == 2
    assert regfile.read_text(encoding="utf-8") == before
    assert [r["op"] for r in P.read_chain()] == ["migrate-ids"]            # 没有记成功


# ---------------- annotate（补充十六第 2 条） ----------------

def test_annotate_writes_only_note_fields(regfile, capsys):
    RT.main(["migrate-ids", "--apply"])
    RT.main(["close", "--id", "R001", "--reason", "补充十四：被覆盖的旧条目"])
    before = _ents(regfile)
    orig = {"status": "closed", "used": 2, "max_uses": 2, "approved_by": "user 10-13"}
    assert RT.main(["annotate", "--id", "R001", "--note", "10-18 事故中被覆盖，原内容已重建",
                    "--incident-ref", "SO-20261018-01 补充十四", "--reconstructed", json.dumps(orig, ensure_ascii=False)]) == 0
    after = _ents(regfile)
    assert after[1:] == before[1:]                                          # 别的条目不动
    a, b0 = after[0], before[0]
    assert {k: v for k, v in a.items() if k not in RT.ANNOTATE_FIELDS} == b0  # 守卫读的字段都不动
    assert a["reconstructed"] == orig and a["incident_ref"] == "SO-20261018-01 补充十四"
    assert a["status"] == "closed" and a["used"] == 2                       # 说明字段里的 used 不影响守卫看的 used
    chain = P.read_chain()
    assert chain[-1]["op"] == "annotate" and chain[-1]["fields"] == ["incident_ref", "note", "reconstructed"]
    capsys.readouterr()
    assert RT.main(["verify"]) == 0, capsys.readouterr().out                # annotate 记在链上，文件与链一致


def test_annotate_refuses_guard_fields(regfile):
    RT.main(["migrate-ids", "--apply"])
    before = regfile.read_text(encoding="utf-8")
    for f in ("status", "used", "max_uses", "range", "id", "study", "purpose", "approved_by", "allowed_modules"):
        with pytest.raises(RT.ToolError, match="只能写"):
            RT.annotate(id="R001", fields={f: "x"})
    with pytest.raises(RT.ToolError, match="只能写"):
        RT.annotate(id="R001", fields={"note": "ok", "status": "closed"})   # 混在一起也拒绝
    with pytest.raises(RT.ToolError):
        RT.annotate(id="R001", fields={})
    with pytest.raises(RT.ToolError, match="不能为空"):
        RT.annotate(id="R001", fields={"note": "  "})
    with pytest.raises(RT.ToolError):
        RT.annotate(id="nope", fields={"note": "x"})
    with pytest.raises(SystemExit):                                         # 命令行没有改守卫字段的选项
        RT.main(["annotate", "--id", "R001", "--status", "open"])
    assert regfile.read_text(encoding="utf-8") == before


def test_annotate_does_not_change_guard_behaviour(regfile):
    RT.main(["migrate-ids", "--apply"])
    RT.main(["close", "--id", "R001", "--reason", "x"])
    RT.annotate(id="R001", fields={"reconstructed": {"status": "open", "used": 0, "max_uses": 9}})
    assert P.check_holdout_access("combo_holdout_2425") is True             # 只有 R003 是 open：说明字段里写 open 不算
    ents = _ents(regfile)
    assert ents[0]["status"] == "closed" and ents[0]["used"] == 2 and ents[2]["used"] == 2
