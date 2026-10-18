# -*- coding: utf-8 -*-
"""[守卫] 2026 年一次性检验的独立用途 oneshot_2026（审查方 10-18 12:55 裁定方向；用户 10-18 13:00 签发 AUTH:Y2026-ONESHOT）。

机制与 holdout_2425 相同：要注册表条目、有 max_uses、用一次计一次、写回失败就拒绝；只能读 20260102..20261016，
不读窗口前（2024–2025 是封存段）；不影响 A1016 现有的生产读取路径，也不改其他用途的守卫。不需要本机数据库（临时注册表）。"""
import json
import os
import sqlite3
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from vinf.research import protocol as P  # noqa: E402

CALLER = os.path.abspath(__file__).replace("\\", "/")
FAM = "y2026_oneshot"
DATES = ["20260105", "20260106", "20260107"]


def _entry(**kw):
    e = {"id": "Y2026-01", "study": FAM, "purpose": "oneshot_2026", "status": "open", "max_uses": 2, "used": 0,
         "approved_by": "user AUTH:Y2026-ONESHOT; prereg abc1234"}
    e.update(kw)
    return e


@pytest.fixture
def reg(tmp_path, monkeypatch):
    p = tmp_path / "unseal_registry.json"
    monkeypatch.setattr(P, "UNSEAL_REGISTRY", str(p))
    monkeypatch.setattr(P, "UNSEAL_LOG_P", str(tmp_path / "unseal_log.jsonl"))
    monkeypatch.setattr(P, "_detect_caller", lambda: CALLER)

    def write(*entries):
        p.write_text(json.dumps({"entries": list(entries)}, ensure_ascii=False), encoding="utf-8")

    def used():
        return [e.get("used") for e in json.loads(p.read_text(encoding="utf-8"))["entries"]]
    write.used = used
    return write


def test_access_counts_each_use_and_closes(reg):
    reg(_entry())
    assert P.check_oneshot_2026_access(FAM, "20260102", "20261016") is True
    assert reg.used() == [1]
    assert P.check_oneshot_2026_access(FAM, "20260105", "20260930") is True
    assert reg.used() == [2]
    with pytest.raises(P.ResearchSealedError, match="用尽"):
        P.check_oneshot_2026_access(FAM, "20260102", "20261016")


@pytest.mark.parametrize("start,end", [("20251231", "20261016"), ("20260102", "20261019"), ("20240102", "20261016"),
                                        ("20261016", "20260102"), ("", "20261016"), ("2026010", "20261016")])
def test_window_is_fixed(reg, start, end):
    reg(_entry())
    with pytest.raises(P.ResearchSealedError):
        P.check_oneshot_2026_access(FAM, start, end)
    assert reg.used() == [0]                                                   # 越界不计次


def test_entry_requirements(reg):
    for bad in (dict(purpose="holdout_2425"), dict(study="other"), dict(status="closed"), dict(approved_by="  "),
                dict(approved_by=None)):
        reg(_entry(**bad))
        with pytest.raises(P.ResearchSealedError):
            P.check_oneshot_2026_access(FAM, "20260102", "20261016")
    reg(_entry())
    with pytest.raises(P.ResearchSealedError, match="family"):
        P.check_oneshot_2026_access("", "20260102", "20261016")
    # holdout_2425 的条目不能拿来读 2026，oneshot_2026 的条目也不能拿来读 2024–2025
    reg(_entry())
    with pytest.raises(P.ResearchSealedError):
        P.check_holdout_access(FAM)
    # 补充十四：两条 open → 拒绝；旧的 closed 条目排在前面也不被碰
    reg(_entry(), _entry(id="Y2026-02"))
    with pytest.raises(P.ResearchSealedError, match="不止一条"):
        P.check_oneshot_2026_access(FAM, "20260102", "20261016")
    reg(_entry(id="OLD", status="closed", used=2), _entry())
    assert P.check_oneshot_2026_access(FAM, "20260102", "20261016") is True
    assert reg.used() == [2, 1]


def test_write_back_failure_denies(reg, monkeypatch):
    reg(_entry())

    def boom(*a, **k):
        raise PermissionError("文件被占用")
    monkeypatch.setattr(P.os, "replace", boom)
    with pytest.raises(P.ResearchSealedError, match="写回失败"):
        P.check_oneshot_2026_access(FAM, "20260102", "20261016")
    monkeypatch.undo()


# ---------------- PITGrids.s10_guard ----------------

def _con():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE top10_holders (ts_code TEXT, ann_date TEXT, end_date TEXT, hold_ratio TEXT)")
    return con


def test_pitgrids_oneshot(reg):
    from vinf.data.pit_grids import PITGrids
    reg(_entry(max_uses=3))
    con = _con()
    g = PITGrids(con, DATES, ["600000"], family=FAM, seal_purpose="oneshot_2026")
    assert reg.used() == [1]
    assert g._prior_keys("top10_holders", False, ("end_date",)) == set()            # 窗口前连键也不读
    assert g.pre_window_reads == [("top10_holders", "skipped:oneshot_2026")]
    with pytest.raises(P.ResearchSealedError, match="窗口前"):
        PITGrids(con, DATES, ["600000"], family=FAM, seal_purpose="oneshot_2026", history_start="20251201")
    with pytest.raises(P.ResearchSealedError, match="财报历史"):
        PITGrids(con, DATES, ["600000"], family=FAM, seal_purpose="oneshot_2026", fin_history_start="20230101")
    with pytest.raises(P.ResearchSealedError, match="不认"):
        PITGrids(con, DATES, ["600000"], family=FAM, seal_purpose="holdout_2425")
    with pytest.raises(P.ResearchSealedError):
        PITGrids(con, ["20251230", "20260105"], ["600000"], family=FAM, seal_purpose="oneshot_2026")
    assert reg.used() == [1]                                                   # 被拒的构造都不计次
    con.close()


def test_pitgrids_without_purpose_unchanged(reg):
    """不传 purpose：与以前完全相同——2026 年的窗口照样被 guard_range 拦下（没有解封参数）。"""
    from vinf.data.pit_grids import PITGrids
    reg(_entry())
    con = _con()
    with pytest.raises(P.ResearchSealedError):
        PITGrids(con, DATES, ["600000"], family=FAM)
    assert reg.used() == [0]
    con.close()


# ---------------- research_engine.load_base ----------------

class _Stop(Exception):
    pass


@pytest.fixture
def no_db(monkeypatch):
    """守卫之后的第一步（读股票列表）直接停下：只测守卫，不需要数据库。
    research_engine 按文件路径从本检出加载、用独立的模块名（不取 sys.modules 里可能来自别的目录的同名模块：
    本机全量运行时，需要数据库的测试可能先从另一份检出导入了旧版 research_engine）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_research_engine_oneshot_test",
                                                  os.path.join(ROOT, "scripts", "research_engine.py"))
    RE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RE)
    assert "seal_purpose" in RE.load_base.__code__.co_varnames

    def stop(con):
        raise _Stop()
    monkeypatch.setattr(RE, "stock_list", stop)
    return RE


def test_load_base_oneshot(reg, no_db):
    reg(_entry())
    with pytest.raises(_Stop):                                                 # 过了守卫，开始读数据
        no_db.load_base(None, start="20260102", end="20261016", family=FAM, seal_purpose="oneshot_2026")
    assert reg.used() == [1]
    with pytest.raises(P.ResearchSealedError):
        no_db.load_base(None, start="20240102", end="20261016", family=FAM, seal_purpose="oneshot_2026")
    with pytest.raises(P.ResearchSealedError):
        no_db.load_base(None, start="20260102", family=FAM, seal_purpose="oneshot_2026")   # 没给终点
    assert reg.used() == [1]


def test_load_base_other_paths_unchanged(reg, no_db):
    reg(_entry())
    with pytest.raises(P.ResearchSealedError):                                 # 不传 purpose：仍要 holdout_2425 条目
        no_db.load_base(None, start="20260102", end="20261016", family=FAM)
    with pytest.raises(P.ResearchSealedError):                                 # 其他 purpose：仍走 guard_range
        no_db.load_base(None, start="20260102", end="20261016", family=FAM, seal_purpose="sealed_2026_read")
    with pytest.raises(_Stop):                                                 # A1016 读到 20251231：不经过新守卫
        no_db.load_base(None, start="20200102", end="20251231", family="A1016")
    with pytest.raises(_Stop):                                                 # 设计期：不经过新守卫
        no_db.load_base(None, start="20200102", end="20231229", family="research_x")
    assert reg.used() == [0]
