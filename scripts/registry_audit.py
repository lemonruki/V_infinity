# -*- coding: utf-8 -*-
"""只读：检查 unseal_registry.json 能不能用新的守卫（补充十四：写回按 id 定位、同一 (study, purpose) 至多一条 open）。
**需要 Zcode 在本机运行**；只读文件、不写任何东西，结果打印到屏幕。修改注册表只能经由 scripts/registry_tool.py（用户授权后）。

    python scripts/registry_audit.py [--registry <路径>]   # 默认 protocol.UNSEAL_REGISTRY

列出：没有 id（或 id 不是非空字符串）的计次条目（max_uses > 0）、重复的 id、同一 (study, purpose) 不止一条 open 的、
以及同一 (study, purpose) 有多条（不论状态）的——后者是旧写回逻辑可能写错位置的地方，要对照备份核对每一条的内容。"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def audit(raw):
    from vinf.research import protocol as P
    reg = P.normalize_registry(raw)
    if P.registry_for_file(reg) is None:
        return {"readable": False}
    ents = reg["entries"]
    ids = Counter(e.get("id") for e in ents if isinstance(e.get("id"), str) and e.get("id").strip())
    groups = defaultdict(list)
    for i, e in enumerate(ents):
        groups[(e.get("study"), e.get("purpose"))].append(i)
    counted = [i for i, e in enumerate(ents) if isinstance(e.get("max_uses", -1), int) and e.get("max_uses", -1) > 0]
    return {
        "readable": True, "entries": len(ents),
        "counted_without_id": [i for i in counted
                               if not (isinstance(ents[i].get("id"), str) and ents[i]["id"].strip())],
        "duplicate_ids": sorted(k for k, n in ids.items() if n > 1),
        "multiple_open": {f"{k[0]} / {k[1]}": v for k, v in groups.items()
                          if sum(1 for i in v if ents[i].get("status", "open") == "open") > 1},
        "same_key_entries": {f"{k[0]} / {k[1]}": [{"index": i, "id": ents[i].get("id"), "status": ents[i].get("status"),
                                                   "used": ents[i].get("used"), "max_uses": ents[i].get("max_uses")}
                                                  for i in v] for k, v in groups.items() if len(v) > 1},
    }


def main(argv=None):
    from vinf.research import protocol as P
    ap = argparse.ArgumentParser(description="只读检查 unseal_registry.json（补充十四）")
    ap.add_argument("--registry", default=P.UNSEAL_REGISTRY)
    a = ap.parse_args(argv)
    with open(a.registry, encoding="utf-8") as fh:
        out = audit(json.load(fh))
    out["registry"] = a.registry
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = out["readable"] and not (out["counted_without_id"] or out["duplicate_ids"] or out["multiple_open"])
    print("可以使用新守卫" if ok else "需要先整理注册表（用户授权后）：见上面的列表")
    return out


if __name__ == "__main__":
    main()
