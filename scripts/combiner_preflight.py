# -*- coding: utf-8 -*-
"""合成器输入预检：不读行情数据、不连数据库、不做计算。

把合成器配置里的全部选股因子（EXCESS_FLOORS 主表 ∪ SURVIVORS_SPEC 第一节）、排雷器（MINE_ROSTER v2 主列）和 L1
（SURVIVORS_SPEC 五 R1），逐个按合成器的查找顺序（combiner.feature：因子库 → zscan_strata → zscan_batch3 →
zscan_technical → 主登记表）
找特征，并核对声明的输入网格都在 registry.ALLOWED_INPUTS 里。一次列出全部缺失项和对应的因子族，不在第一个缺失处停下。

    python scripts/combiner_preflight.py [--json <输出路径>]

退出码：0 = 全部找到且输入都在白名单里；1 = 有缺失项。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 名字前缀 → 因子族（ZSCAN 源文件）。SURVIVORS_SPEC 方向说明与第六节
FAMILY_PREFIX = (("a101_", "alpha101"), ("a191_", "alpha191"), ("a158_", "alpha158"),
                 ("s1_", "zscan_strata"), ("s2_", "zscan_strata"), ("s3_", "zscan_strata"), ("s4_", "zscan_strata"),
                 ("mf_", "zscan_batch3"), ("bb_", "zscan_batch3"), ("tech_", "zscan_technical"),
                 ("meta_", "zscan_meta"))


def family_of(name):
    for p, fam in FAMILY_PREFIX:
        if name.startswith(p):
            return fam
    return "unknown"


def roster():
    """[(因子, 角色)]：角色 = selector / mine / L1；同一因子可有多个角色。"""
    from vinf.alpha import combiner as C
    out = []
    sel = [n for n, _ in C.parse_selectors()]
    for n in sel + [n for n in C.survivor_selectors() if n not in sel]:
        out.append((n, "selector"))
    out += [(n, "mine") for n, *_ in C.parse_mines()]
    out += [(n, "L1") for n in C.parse_l1()]
    return out


def other_registries():
    """仓库里合成器不查的 ZSCAN 登记表（只用来提示“仓库里有、但合成器找不到”）。"""
    regs = {}
    try:
        from vinf.alpha.zscan_technical import TECH_REGISTRY
        regs["zscan_technical.TECH_REGISTRY"] = TECH_REGISTRY
    except ImportError:
        pass
    return regs


def check(entries=None):
    from vinf.alpha import combiner as C
    from vinf.alpha import registry as R
    entries = roster() if entries is None else entries
    roles = {}
    for n, r in entries:
        roles.setdefault(n, [])
        if r not in roles[n]:
            roles[n].append(r)
    others = other_registries()
    rows, missing, bad_inputs = [], [], []
    for n, rs in roles.items():
        row = {"name": n, "roles": rs, "family": family_of(n)}
        try:
            f = C.feature(n)
        except KeyError:
            row["status"] = "missing"
            row["in_repo_elsewhere"] = [k for k, reg in others.items() if n in reg]
            missing.append(row)
            rows.append(row)
            continue
        row["sources"] = list(f.sources)
        bad = sorted(set(f.sources) - R.ALLOWED_INPUTS)
        if bad:
            row["status"] = "inputs_not_allowed"
            row["bad_inputs"] = bad
            bad_inputs.append(row)
        else:
            row["status"] = "ok"
        rows.append(row)
    fams = {}
    for row in missing + bad_inputs:
        fams.setdefault(row["family"], []).append(row["name"])
    return {"n_names": len(roles), "n_ok": sum(r["status"] == "ok" for r in rows),
            "missing": missing, "inputs_not_allowed": bad_inputs, "families_to_fix": fams, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description="合成器输入预检（不读数据）")
    ap.add_argument("--json", default=None, help="把完整结果写成 JSON")
    a = ap.parse_args(argv)
    res = check()
    print(f"[preflight] 名字 {res['n_names']} 个，找到且输入在白名单 {res['n_ok']} 个，"
          f"缺失 {len(res['missing'])} 个，输入不在白名单 {len(res['inputs_not_allowed'])} 个")
    for row in res["missing"]:
        extra = f"；仓库里另有 {row['in_repo_elsewhere']}（合成器不查）" if row["in_repo_elsewhere"] else ""
        print(f"  MISSING  {row['name']}  族={row['family']}  角色={','.join(row['roles'])}{extra}")
    for row in res["inputs_not_allowed"]:
        print(f"  INPUTS   {row['name']}  族={row['family']}  不在白名单={row['bad_inputs']}")
    for fam, ns in res["families_to_fix"].items():
        print(f"  FAMILY   {fam}: {len(ns)} 个 {ns}")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        tmp = a.json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, a.json)
    return 1 if (res["missing"] or res["inputs_not_allowed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
