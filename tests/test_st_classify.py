# -*- coding: utf-8 -*-
"""统一 ST 分类函数测试（REVIEW_071 四.2）。
覆盖：ST、*ST、SST、S*ST、S（股改前）、带空格、退市整理期、正常名。"""
import pytest

from vinf.data.st import classify, is_st, is_star


@pytest.mark.parametrize("name,expected", [
    # 正常（tier 0）
    ("平安银行", 0),
    ("莲花健康", 0),
    ("S佳通", 0),          # 股改前但无 ST → 正常
    ("S莲花味", 0),         # 同上
    ("", 0),                # 空名
    ("   ", 0),             # 空白
    # ST（tier 1）
    ("ST新梅", 1),
    ("ST桦林", 1),
    ("SST佳通", 1),         # 股改前 ST
    ("S ST某某", 1),         # 带空格变体
    (" ST某某", 1),          # 前导空格
    # *ST/PT/退市整理期（tier 2）
    ("*ST大药", 2),
    ("*ST莲花", 2),
    ("S*ST佳通", 2),         # 股改前 *ST
    ("PT水仙", 2),
    ("S PT某某", 2),         # 带空格 PT
    ("退市XX", 2),           # 退市整理期
    ("退中新", 2),
    ("退泽达", 2),
    ("退紫晶", 2),
    # 边界：名字含 ST 但不在开头（不应匹配）
    ("长ST存储", 0),         # ST 不在开头
    ("东方ST", 0),           # 同上
])
def test_classify(name, expected):
    assert classify(name) == expected, f"「{name}」应为 tier {expected}"


def test_is_st_and_is_star():
    assert is_st("ST新梅") and is_st("*ST大药") and not is_st("平安银行")
    assert is_star("*ST大药") and not is_star("ST新梅") and not is_star("平安银行")
    assert is_star("S*ST佳通") and is_star("PT水仙") and is_star("退市XX")


def test_no_false_positive_normal_names():
    """常见正常名不应误判。"""
    normals = ["贵州茅台", "五粮液", "宁德时代", "比亚迪", "中国平安",
               "招商银行", "海天味业", "恒瑞医药", "伊利股份", "S佳通"]
    for nm in normals:
        assert classify(nm) == 0, f"「{nm}」不应被判为 ST"


def test_st_kind_grid_carry_in_and_s_prefix(tmp_path):
    """ST 网格：携带态 + S 前缀变体。"""
    import sqlite3
    import numpy as np
    db = str(tmp_path / "nc.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE namechange(ts_code TEXT, name TEXT, "
                "start_date TEXT, end_date TEXT, ann_date TEXT, change_reason TEXT)")
    con.executemany("INSERT INTO namechange VALUES(?,?,?,?,?,?)", [
        # 600182: 正常→SST→S*ST→恢复（真实时间线简化）
        ("600182.SH", "S佳通",   "20100101", "20210425", None, "其他"),
        ("600182.SH", "SST佳通", "20210426", "20220504", None, "ST"),
        ("600182.SH", "S*ST佳通","20220505", "20230516", None, "从ST变为*ST"),
        ("600182.SH", "S佳通",   "20230517", "",          None, "撤销*ST"),
    ])
    con.commit()
    from vinf.data.st import st_kind_grid
    dates = [f"{y}{m:02d}{d:02d}" for y in (2021, 2022, 2023)
             for m in range(1, 13) for d in range(1, 29)][:700]
    g = st_kind_grid(con, dates, ["600182"], {"600182": 0})
    con.close()
    # 2021-01~04（S佳通，无 ST）→ 0
    assert g[0, 0] == 0
    # 2021-04-26 起（SST佳通）→ 1
    idx_st = next(i for i, d in enumerate(dates) if d >= "20210426")
    assert g[idx_st, 0] == 1
    # 2022-05-05 起（S*ST佳通）→ 2
    idx_star = next(i for i, d in enumerate(dates) if d >= "20220505" and i < len(dates))
    if idx_star < len(dates):
        assert g[idx_star, 0] == 2
    # 2023-05-17 起（S佳通，恢复）→ 0（如日期范围内有）
    idx_rec = next((i for i, d in enumerate(dates) if d >= "20230517"), None)
    if idx_rec is not None and idx_rec < len(dates):
        assert g[idx_rec, 0] == 0


@pytest.mark.parametrize("name,expected", [
    ("某某退", 2),           # 后缀"退"（2020 新写法）
    ("退中新", 2),           # 前缀"退"（老写法）
    ("＊ST某某", 2),         # 全角＊ST
    ("S＊ST某某", 2),        # 全角 S＊ST
    ("某某T", 0),            # 后缀 T 不是退
    ("某某退出", 0),         # 含退字但不是后缀
])
def test_suffix_and_fullwidth(name, expected):
    """REVIEW_072 二.3：后缀'退'（2020 新写法）和全角＊ST。"""
    assert classify(name) == expected
