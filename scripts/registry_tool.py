# -*- coding: utf-8 -*-
"""unseal_registry.json 的唯一修改入口（SO-20261018-01 补充十五第 2 条）。**需要 Zcode 在本机运行，每次写操作要有用户授权。**

    python scripts/registry_tool.py verify
    python scripts/registry_tool.py migrate-ids            # 只输出差异（dry-run），不写
    python scripts/registry_tool.py migrate-ids --apply    # 执行
    python scripts/registry_tool.py add --id Y2026-01 --study y2026_oneshot --purpose oneshot_2026 \
        --max-uses 2 --approved-by "user AUTH:Y2026-ONESHOT; prereg <提交号>" [--range 20260102 20261016] [--note ...]
    python scripts/registry_tool.py close --id R008 --reason "..."
    python scripts/registry_tool.py annotate --id R008 --note "10-18 事故中被覆盖，原内容已重建" \
        --incident-ref "补充十四" --reconstructed '{"status": "closed", "used": 2, ...}'
    （都可加 --registry <路径>，默认 protocol.UNSEAL_REGISTRY）

写操作只有 add、close、migrate-ids、annotate 四个（annotate 只写说明字段 ANNOTATE_FIELDS，补充十六第 2 条），都经过 protocol.commit_registry：写之前备份，写之后整文件读回核对，
在 registry_changes.jsonl 追加一条带哈希链的记录（改动前后文件的 sha256）。守卫的计次写回走同一个函数、记在同一条链上。
写之前先核对：改动记录的哈希链完整，并且注册表文件的 sha256 等于链上最后一条记录的改动后 sha256（不相等说明有人
绕过本工具改过文件）→ 否则拒绝写。

verify：只读。报告注册表能否被新守卫使用（计次条目都有唯一 id、同一 (study, purpose) 至多一条 open），哈希链是否完整，
文件是否与链上最后一条记录一致。有问题时退出码 1。"""
import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from vinf.research import protocol as P  # noqa: E402


class ToolError(Exception):
    pass


# annotate 只能写这些说明字段；守卫读的字段（status、used、max_uses、range、id、study、purpose、approved_by、
# allowed_modules）一律不能经它改（补充十六第 2 条）。
ANNOTATE_FIELDS = ("note", "reconstructed", "incident_ref")


def _valid_id(x):
    return isinstance(x, str) and bool(x.strip())


def _load():
    if not os.path.isfile(P.UNSEAL_REGISTRY):
        raise ToolError(f"注册表不存在：{P.UNSEAL_REGISTRY}")
    cur = P._load_registry()
    if P.registry_for_file(cur) is None:
        raise ToolError("注册表格式认不出：不改")
    return cur


def chain_status():
    """(问题列表, 说明)：哈希链完整性 + 文件与最后一条记录的 sha256 是否一致。"""
    recs = P.read_chain()
    bad = P.verify_chain(recs)
    if not recs:
        return bad, "还没有改动记录（第一次经本工具或守卫改动后开始核对文件的 sha256）"
    now = P._file_sha256(P.UNSEAL_REGISTRY) if os.path.isfile(P.UNSEAL_REGISTRY) else None
    if now != recs[-1].get("after_sha256"):
        bad.append(f"注册表文件的 sha256（{now}）与改动记录最后一条的改动后 sha256（{recs[-1].get('after_sha256')}）"
                   f"不一致：有人绕过 registry_tool.py 改过注册表")
    return bad, f"改动记录 {len(recs)} 条"


def verify():
    import registry_audit as A
    out = {"registry": P.UNSEAL_REGISTRY, "chain": P.chain_path()}
    with open(P.UNSEAL_REGISTRY, encoding="utf-8") as fh:
        a = A.audit(json.load(fh))
    out["audit"] = a
    problems = []
    if not a["readable"]:
        problems.append("注册表格式认不出")
    else:
        if a["counted_without_id"]:
            problems.append(f"计次条目没有 id：下标 {a['counted_without_id']}")
        if a["duplicate_ids"]:
            problems.append(f"重复的 id：{a['duplicate_ids']}")
        if a["multiple_open"]:
            problems.append(f"同一 (study, purpose) 不止一条 open：{a['multiple_open']}")
    chain_bad, note = chain_status()
    out["chain_note"] = note
    out["problems"] = problems + chain_bad
    return out


def _guard_before_write():
    bad, _ = chain_status()
    if bad:
        raise ToolError("拒绝写：" + "；".join(bad))


def migrate_ids(apply=False):
    """给没有 id 的条目补 id（R + 下标从 1 起的三位数；与已有 id 重复时加 -m 后缀），其他字段不动。"""
    cur = _load()
    ents = cur["entries"]
    have = {e["id"] for e in ents if _valid_id(e.get("id"))}
    changes = []
    for i, e in enumerate(ents):
        if _valid_id(e.get("id")):
            continue
        nid = f"R{i + 1:03d}"
        while nid in have:
            nid += "-m"
        have.add(nid)
        changes.append({"index": i, "study": e.get("study"), "purpose": e.get("purpose"), "status": e.get("status"),
                        "used": e.get("used"), "old_id": e.get("id"), "new_id": nid})
    out = {"apply": bool(apply), "changes": changes}
    if not apply or not changes:
        return out
    _guard_before_write()
    new = copy.deepcopy(cur)
    for c in changes:
        new["entries"][c["index"]]["id"] = c["new_id"]
    out["record"] = P.commit_registry(cur, new, {"op": "migrate-ids", "changes": changes,
                                                 "target": f"{len(changes)} 条条目的 id 字段"})
    return out


def add(*, id, study, purpose, max_uses, approved_by, range_=None, allowed_modules=None, note=None):
    if not _valid_id(id):
        raise ToolError("--id 必须是非空字符串")
    if not (isinstance(approved_by, str) and approved_by.strip()):
        raise ToolError("--approved-by 必须写明授权（用户 AUTH 和预登记提交号）")
    if not study or not purpose:
        raise ToolError("--study、--purpose 都要给")
    if purpose == "holdout_2425":
        if type(max_uses) is not int or max_uses < 0:
            raise ToolError("unsupported_unlimited_for_holdout: finite nonnegative max_uses required")
    elif not (max_uses == -1 or max_uses > 0):
        raise ToolError("--max-uses 必须是正整数或 -1（不限次）")
    cur = _load()
    if any(e.get("id") == id for e in cur["entries"]):
        raise ToolError(f"id={id} 已经存在")
    opens = [e.get("id") for e in cur["entries"]
             if e.get("study") == study and e.get("purpose") == purpose and e.get("status", "open") == "open"]
    if opens:
        raise ToolError(f"study={study} purpose={purpose} 已经有 open 条目 {opens}：先 close 再 add")
    _guard_before_write()
    ent = {"id": id, "study": study, "purpose": purpose, "status": "open", "max_uses": int(max_uses), "used": 0,
           "approved_by": approved_by}
    if range_:
        a, b = range_
        if not all(isinstance(x, str) and len(x) == 8 and x.isdigit() for x in (a, b)) or a > b:
            raise ToolError("--range 要两个 YYYYMMDD，起点不晚于终点")
        ent["range"] = [a, b]
    if allowed_modules:
        ent["allowed_modules"] = list(allowed_modules)
    if note:
        ent["note"] = note
    new = copy.deepcopy(cur)
    new["entries"].append(ent)
    return P.commit_registry(cur, new, {"op": "add", "id": id, "entry": ent, "target": f"新增条目 id={id}"})


def close(*, id, reason):
    if not (isinstance(reason, str) and reason.strip()):
        raise ToolError("--reason 必须写明关闭原因")
    cur = _load()
    idx = [i for i, e in enumerate(cur["entries"]) if e.get("id") == id]
    if len(idx) != 1:
        raise ToolError(f"id={id} 有 {len(idx)} 条（必须恰好 1 条）")
    i = idx[0]
    if cur["entries"][i].get("status") == "closed":
        raise ToolError(f"id={id} 已经是 closed")
    _guard_before_write()
    new = copy.deepcopy(cur)
    new["entries"][i]["status"] = "closed"
    return P.commit_registry(cur, new, {"op": "close", "id": id, "reason": reason,
                                        "status_from": cur["entries"][i].get("status", "open"), "status_to": "closed",
                                        "target": f"条目 id={id} 的 status"})


def annotate(*, id, fields):
    """给条目 id 写说明字段（只限 ANNOTATE_FIELDS）。值是字符串，或可以 JSON 化的对象（reconstructed 可以放重建的原条目）；
    别的字段一个都不动——commit_registry 写回后整文件核对，保证只有这几个说明字段变了。"""
    if not fields:
        raise ToolError("annotate 至少要给一个说明字段")
    bad = sorted(set(fields) - set(ANNOTATE_FIELDS))
    if bad:
        raise ToolError(f"annotate 只能写 {list(ANNOTATE_FIELDS)}，不能写 {bad}")
    for k, v in fields.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ToolError(f"{k} 不能为空")
        try:
            json.dumps(v, ensure_ascii=False)
        except (TypeError, ValueError) as ex:
            raise ToolError(f"{k} 不能 JSON 化：{ex}") from ex
    cur = _load()
    idx = [i for i, e in enumerate(cur["entries"]) if e.get("id") == id]
    if len(idx) != 1:
        raise ToolError(f"id={id} 有 {len(idx)} 条（必须恰好 1 条）")
    i = idx[0]
    _guard_before_write()
    new = copy.deepcopy(cur)
    before = {k: cur["entries"][i].get(k) for k in fields}
    new["entries"][i].update(copy.deepcopy(fields))
    rec = P.commit_registry(cur, new, {"op": "annotate", "id": id, "fields": sorted(fields), "before": before,
                                       "after": fields, "target": f"条目 id={id} 的说明字段 {sorted(fields)}"})
    guarded = ("study", "purpose", "status", "used", "max_uses", "range", "id", "approved_by", "allowed_modules")
    after = P._load_registry()["entries"][i]
    if any(after.get(k) != cur["entries"][i].get(k) for k in guarded):     # commit_registry 已整文件核对，这里再明确查一遍
        raise ToolError(f"annotate 之后守卫字段变了（不应发生），备份在 {rec['backup']}")
    return rec


def _parse_value(x):
    """命令行的值：能按 JSON 解析就用解析后的对象（例如重建的原条目），否则当字符串。"""
    try:
        v = json.loads(x)
        return v if isinstance(v, (dict, list)) else x
    except ValueError:
        return x


def main(argv=None):
    ap = argparse.ArgumentParser(description="unseal_registry.json 的唯一修改入口（补充十五）")
    ap.add_argument("--registry", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    m = sub.add_parser("migrate-ids")
    m.add_argument("--apply", action="store_true")
    a = sub.add_parser("add")
    a.add_argument("--id", required=True)
    a.add_argument("--study", required=True)
    a.add_argument("--purpose", required=True)
    a.add_argument("--max-uses", type=int, required=True)
    a.add_argument("--approved-by", required=True)
    a.add_argument("--range", nargs=2, default=None)
    a.add_argument("--allowed-module", action="append", default=None)
    a.add_argument("--note", default=None)
    c = sub.add_parser("close")
    c.add_argument("--id", required=True)
    c.add_argument("--reason", required=True)
    n = sub.add_parser("annotate", help=f"只写说明字段 {ANNOTATE_FIELDS}")
    n.add_argument("--id", required=True)
    n.add_argument("--note", default=None)
    n.add_argument("--reconstructed", default=None, help="重建的原内容：JSON 对象或文字")
    n.add_argument("--incident-ref", default=None)
    x = ap.parse_args(argv)
    if x.registry:
        P.UNSEAL_REGISTRY = x.registry
    try:
        if x.cmd == "verify":
            out = verify()
        elif x.cmd == "migrate-ids":
            out = migrate_ids(apply=x.apply)
        elif x.cmd == "add":
            out = add(id=x.id, study=x.study, purpose=x.purpose, max_uses=x.max_uses, approved_by=x.approved_by,
                      range_=x.range, allowed_modules=x.allowed_module, note=x.note)
        elif x.cmd == "annotate":
            fields = {k: (_parse_value(v) if k == "reconstructed" else v)
                      for k, v in (("note", x.note), ("reconstructed", x.reconstructed), ("incident_ref", x.incident_ref))
                      if v is not None}
            out = annotate(id=x.id, fields=fields)
        else:
            out = close(id=x.id, reason=x.reason)
    except (ToolError, P.ResearchSealedError) as ex:
        print(f"[registry_tool] 拒绝：{ex}", file=sys.stderr)
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if x.cmd == "verify":
        print("通过" if not out["problems"] else "有问题：" + "；".join(out["problems"]))
        return 1 if out["problems"] else 0
    if x.cmd == "migrate-ids" and not x.apply:
        print("（dry-run：没有写；确认差异后加 --apply）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
