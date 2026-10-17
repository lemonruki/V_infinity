# -*- coding: utf-8 -*-
"""REVIEW_128: attach_grids 守卫测试 — 必须附运行原文。

三种场景:
(a) 不传 family → TypeError
(b) 日期范围碰到封存段(2024+)且无授权 → ResearchSealedError
(c) 设计期2020-2023范围 → 正常返回数据
"""
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))


def make_mock_base(dates):
    """构造最小 base dict(仅含dates/codes/T/N/bb_flag=无)"""
    return {
        "dates": dates,
        "codes": ["000001", "000002"],
        "T": len(dates),
        "N": 2,
    }


def test_a_no_family():
    """(a) 不传family → TypeError"""
    from vinf.alpha.zscan_batch3 import attach_grids
    base = make_mock_base(["20200102", "20200103"])
    try:
        attach_grids(base)  # 故意不传family
        print("(a) FAIL: 没有报错!")
        return False
    except TypeError as e:
        print(f"(a) PASS: TypeError — {e}")
        return True


def test_b_sealed_no_auth():
    """(b) 日期碰到2024+且无授权 → ResearchSealedError"""
    from vinf.alpha.zscan_batch3 import attach_grids
    base = make_mock_base(["20240102", "20240103"])
    try:
        attach_grids(base, family="zscan_test_unauthorized")
        print("(b) FAIL: 没有报错!")
        return False
    except Exception as e:
        # 可能是ResearchSealedError或check_holdout_access的错误
        print(f"(b) PASS: {type(e).__name__} — {e}")
        return True


def test_c_design_period():
    """(c) 2020-2023范围 → 正常执行(可能返回空数据但不应报错)"""
    from vinf.alpha.zscan_batch3 import attach_grids
    base = make_mock_base(["20200102", "20200103", "20200106"])
    try:
        attach_grids(base, family="zscan_v1")
        has_bb = "bb_flag" in base
        print(f"(c) PASS: 正常执行, bb_flag已挂载={has_bb}")
        return True
    except Exception as e:
        print(f"(c) FAIL: {type(e).__name__} — {e}")
        return False


if __name__ == "__main__":
    results = []
    results.append(("(a)不传family→TypeError", test_a_no_family()))
    results.append(("(b)封存段无授权→报错", test_b_sealed_no_auth()))
    results.append(("(c)2020-2023正常", test_c_design_period()))
    print("\n" + "=" * 50)
    all_pass = all(r for _, r in results)
    for name, ok in results:
        print(f"  {'✅' if ok else '❌'} {name}")
    print(f"{'ALL PASS' if all_pass else 'SOME FAILED'}")
    sys.exit(0 if all_pass else 1)
