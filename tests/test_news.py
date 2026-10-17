# -*- coding: utf-8 -*-
"""TASK_405N1 + REVIEW_036 修正的单测：news.db 结构、时段/交易日规则（含午休）、
时间解析（RFC2822/时间戳/缩写拒绝/parse_error）、多标签分类（收窄+英文）、
实体防误判（代码护栏/短名语境/namechange 别名/ST 剥除）、去重（全局组号+24h+分桶）、
采集编排。全部临时库/内存库，不触网。"""
import sys, os, json, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime

import pytest

from vinf.news import (connect_db, to_beijing_detail,
                       session_and_trade_date, TradeCalendar,
                       classify_item, classify_all, extract_entities,
                       normalize_title, assign_dup_groups,
                       RawItem, BaseSource, SampleFileSource, run_slot)
from vinf.news.collector import item_id
import vinf.news.classify as NCL


# ---------------- S2 结构（含 REVIEW_036 新列与旧库迁移） ----------------
def test_schema_creates_and_migrates(tmp_path):
    p = str(tmp_path / "news.db")
    con = connect_db(p)
    cols = {r[1] for r in con.execute("PRAGMA table_info(items)")}
    for c in ("time_parse_error", "cats_all", "no_publish_time", "session", "trade_date"):
        assert c in cols, c
    con.close()
    # 旧库迁移：手工造旧 schema 再开
    p2 = str(tmp_path / "old.db")
    c2 = sqlite3.connect(p2)
    c2.executescript("""
    CREATE TABLE items (id TEXT PRIMARY KEY, source TEXT, channel TEXT, url TEXT,
      title TEXT, summary TEXT, content TEXT, publish_time TEXT, publish_tz TEXT,
      publish_time_bj TEXT, no_publish_time INTEGER, collect_time TEXT, lang TEXT,
      region TEXT, cat_l1 TEXT, cat_l2 TEXT, entities TEXT, importance INTEGER,
      dup_group TEXT, session TEXT, trade_date TEXT, raw TEXT);
    CREATE TABLE runs (run_id TEXT PRIMARY KEY, slot TEXT, started_at TEXT, ended_at TEXT,
      window_from TEXT, window_to TEXT, n_by_source TEXT, errors TEXT);""")
    c2.commit(); c2.close()
    con3 = connect_db(p2)
    cols3 = {r[1] for r in con3.execute("PRAGMA table_info(items)")}
    assert "time_parse_error" in cols3 and "cats_all" in cols3
    con3.close()


# ---------------- 时段/交易日规则（含午休 REVIEW_036 三.4） ----------------
_OPEN_CONS = []   # 本模块辅助函数建的内存库，每个测试结束统一关闭


@pytest.fixture(autouse=True)
def _close_helper_cons():
    yield
    while _OPEN_CONS:
        _OPEN_CONS.pop().close()


def _cal():
    con = sqlite3.connect(":memory:")
    _OPEN_CONS.append(con)
    con.execute("CREATE TABLE trade_cal (exchange TEXT, cal_date TEXT, is_open INTEGER)")
    for d, o in [("20261007", 0), ("20261008", 1), ("20261009", 1),
                 ("20261010", 0), ("20261011", 0), ("20261012", 1)]:
        con.execute("INSERT INTO trade_cal VALUES ('SSE', ?, ?)", (d, o))
    con.commit()
    return TradeCalendar(con)


def _cal_con():
    con = sqlite3.connect(":memory:")
    _OPEN_CONS.append(con)
    con.execute("CREATE TABLE trade_cal (exchange TEXT, cal_date TEXT, is_open INTEGER)")
    for d, o in [("20261007", 0), ("20261008", 1), ("20261009", 1),
                 ("20261010", 0), ("20261011", 0), ("20261012", 1)]:
        con.execute("INSERT INTO trade_cal VALUES ('SSE', ?, ?)", (d, o))
    con.commit()
    return con


def test_session_with_lunch():
    cal = _cal()
    f = lambda s: session_and_trade_date(datetime.fromisoformat(s), cal)
    assert f("2026-10-08 09:00:00") == ("盘前", "20261008")
    assert f("2026-10-08 11:29:00") == ("盘中", "20261008")
    assert f("2026-10-08 11:30:00") == ("午休", "20261008")
    assert f("2026-10-08 12:59:00") == ("午休", "20261008")
    assert f("2026-10-08 13:00:00") == ("盘中", "20261008")
    assert f("2026-10-08 15:00:00") == ("盘后", "20261009")
    assert f("2026-10-09 22:00:00") == ("盘后", "20261012")      # 周五盘后→下周一
    assert f("2026-10-10 10:00:00") == ("非交易日", "20261012")
    assert session_and_trade_date(None, cal) == (None, None)


# ---------------- 时间解析（REVIEW_036 二.2） ----------------
def test_to_beijing_formats():
    ok = lambda t, tz=None: to_beijing_detail(t, tz)
    assert ok("2026-07-01 09:30:00", "America/New_York")[0] == datetime(2026, 7, 1, 21, 30)
    assert ok("2026-12-01 09:30:00", "America/New_York")[0] == datetime(2026, 12, 1, 22, 30)
    assert ok("2026-10-08 01:00:00", "UTC")[0] == datetime(2026, 10, 8, 9, 0)
    bj, st = ok("Mon, 05 Oct 2026 09:30:00 -0400")               # RFC 2822
    assert st is None and bj == datetime(2026, 10, 5, 21, 30)
    assert ok("Tue, 06 Oct 2026 01:00:00 GMT")[0] == datetime(2026, 10, 6, 9, 0)
    assert ok("1728000000000")[0] == datetime(2024, 10, 4, 8, 0)  # Unix 毫秒→北京
    assert ok("1728000000")[0] == datetime(2024, 10, 4, 8, 0)     # Unix 秒→北京


def test_to_beijing_error_states():
    ok = lambda t, tz=None: to_beijing_detail(t, tz)
    assert ok(None) == (None, "missing")
    assert ok("随便写的") == (None, "parse_error")               # 解析失败 ≠ 无时间
    assert ok("2026-10-08 09:00:00", "EST")[1] == "parse_error"   # 缩写不猜
    assert ok("2026-10-08 09:00:00", "EDT")[1] == "parse_error"
    assert ok("2026-10-08 09:00:00", "GMT")[1] is None
    assert ok("2026-10-08 09:00:00", "+05:30")[0] == datetime(2026, 10, 8, 11, 30)


# ---------------- 分类（多标签/收窄/英文） ----------------
def test_classify_main_and_narrowed():
    cases = [
        ("某公司发布2026年三季度业绩预告：预增", "A股", "公司", "业绩"),
        ("央行宣布降准0.5个百分点", "中国宏观与政策", "中国宏观政策", "货币政策"),
        ("美联储宣布降息25个基点", "美国", "美国", "美联储"),
        ("中东武装冲突升级 国际油价大涨", "全球", "全球风险", "战争与地缘"),
        ("国际油价大涨 布伦特原油突破", "全球", "全球风险", "能源"),
        ("苹果公司发布第四财季财报", "美国", "美国", "公司财报"),
        ("*ST天箭发布风险提示公告", "A股", "公司", "ST与退市"),
    ]
    for title, region, l1, l2 in cases:
        r, a, b = classify_item({"title": title})
        assert (r, a, b) == (region, l1, l2), f"{title} -> {(r, a, b)}"
    # REVIEW_036 三.2 收窄回归
    assert classify_item({"title": "统计局公布调查失业率数据"})[1:] == ("中国宏观政策", "宏观数据")
    assert classify_item({"title": "某公司获得银行授信人民币10亿元"})[1:] == ("其他", None)
    assert classify_item({"title": "苹果价格旺季上涨 果农增收"})[1:] == ("其他", None)
    assert classify_item({"title": "公司澄清：不存在利益冲突"})[1:] == ("其他", None)
    assert classify_item({"title": "美国 EIA 原油库存大降"})[1:] == ("全球风险", "能源")
    assert classify_item({"title": "STOCK MARKET DAILY REPORT"})[1:] == ("其他", None)


def test_classify_multilabel_and_english():
    r, l1, l2, hits = classify_all({"title": "美联储降息 美股大涨 纳斯达克创新高"})
    assert (l1, l2) == ("美国", "美联储")                        # 主类别=优先序首命中
    assert ("美国", "美股与中概") in hits and len(hits) >= 2     # cats_all 多标签
    r2, l12, l22, hits2 = classify_all({"title": "Federal Reserve cuts rates; US stocks rally"})
    assert (l12, l22) == ("美国", "美联储") and ("美国", "美股与中概") in hits2
    assert classify_item({"title": "OPEC+ agrees to cut oil production"})[1:] == ("全球风险", "能源")
    assert classify_item({"title": "Strong earthquake strikes Turkey"})[1:] == ("全球风险", "自然灾害")


# ---------------- 实体识别（防误判 + namechange + 三表） ----------------
@pytest.fixture()
def inj_names(monkeypatch):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE stock_basic_L (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("CREATE TABLE stock_basic_D (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("CREATE TABLE stock_basic_P (ts_code TEXT, name TEXT, list_date TEXT)")
    con.execute("CREATE TABLE namechange (ts_code TEXT, name TEXT, start_date TEXT, end_date TEXT)")
    con.execute("INSERT INTO stock_basic_L VALUES ('000001.SZ','平安银行','19910403')")
    con.execute("INSERT INTO stock_basic_L VALUES ('002977.SZ','*ST天箭','20200316')")
    con.execute("INSERT INTO stock_basic_D VALUES ('600001.SH','老八股','19901219')")
    con.execute("INSERT INTO namechange VALUES ('002977.SZ','天箭科技','20200316','20250101')")
    con.commit()
    monkeypatch.setattr(NCL, "_stock_names", lambda: NCL._stock_names_from(con))
    yield
    con.close()


@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_entities_guards(inj_names):
    e = extract_entities({"title": "编号2000001的设备"})          # 000001 前是数字 → 不认
    assert all(s["code"] != "000001" for s in e["stocks"])
    assert any(s["code"] == "000001" for s in
               extract_entities({"title": "公告：000001 平安银行"})["stocks"])
    assert not any(s["code"] == "000001" for s in
                   extract_entities({"title": "今天去银行办事"})["stocks"])
    # namechange 别名 + ST 剥除（REVIEW_036 三.5：库里 *ST天箭，新闻写 天箭科技）
    e4 = extract_entities({"title": "天箭科技发布重大合同公告"})
    assert any(s["code"] == "002977" and s["name"] == "*ST天箭" for s in e4["stocks"])
    assert any(s["code"] == "002977" for s in
               extract_entities({"title": "*ST天箭 可能被终止上市"})["stocks"])
    # 退市股（D 表）在名称表
    assert any(s["code"] == "600001" for s in
               extract_entities({"title": "老八股公司历史回顾"})["stocks"])
    assert "黄金" in extract_entities({"title": "黄金价格创新高 美国原油下跌"})["commodities"]


# ---------------- 去重（全局组号 + 跨运行一致） ----------------
def test_dedup_global_groups():
    rows = [{"id": "b002", "title": "美联储降息25个基点"},
            {"id": "a001", "title": "美联储降息 25 个基点！"},
            {"id": "c003", "title": "某公司中标十亿元大单"}]
    g = assign_dup_groups(rows)
    assert g["a001"] == g["b002"] == "a001"                     # 组号=组内最小 id
    assert g["c003"] == "c003"
    g2 = assign_dup_groups([{"id": "z999", "title": "完全无关的新闻"}])
    assert g2["z999"] == "z999"


# ---------------- S4 采集编排（24h 跨运行归组 / parse_error 落库） ----------------
class _FakeSource(BaseSource):
    def __init__(self, name, items, fail=False):
        self.name, self._items, self.fail = name, items, fail

    def fetch(self, wf, wt):
        if self.fail:
            raise RuntimeError("连接超时")
        return self._items


@pytest.mark.usefixtures("fake_relay")   # C0：relay 写死路径 → 合成临时库
def test_collector_review036(tmp_path):
    p = str(tmp_path / "news.db")
    run_slot("2100", [
        _FakeSource("cls", [RawItem(source="cls", title="央行降准0.5个百分点", orig_id="1",
                                    publish_time="2026-10-08 09:10:00"),
                            RawItem(source="cls", title="无法解析时间的快讯", orig_id="2",
                                    publish_time="某个周二", publish_tz="EST")]),
        _FakeSource("wallst", [RawItem(source="wallst", title="美联储降息25个基点", orig_id="w1",
                                       publish_time="Mon, 05 Oct 2026 09:30:00 -0400")]),
        _FakeSource("broken", [], fail=True)],
        db_path=p, cal_con=_cal_con(), now=datetime(2026, 10, 8, 21, 35))
    # 第二轮（次日 08:30）：另一来源报道同一事件 → 24h 内归同组
    run_slot("0830", [
        _FakeSource("east", [RawItem(source="east", title="美联储降息 25 个基点！", orig_id="e1",
                                     publish_time="2026-10-09 08:00:00")])],
        db_path=p, cal_con=_cal_con(), now=datetime(2026, 10, 9, 8, 30))
    con = connect_db(p)
    items = {r["title"]: r for r in con.execute("SELECT * FROM items")}
    bad = items["无法解析时间的快讯"]
    assert bad["time_parse_error"] == 1 and bad["no_publish_time"] == 0
    assert bad["publish_time"] == "某个周二"                       # 原串保留
    assert bad["session"] is None and bad["trade_date"] is None
    w = items["美联储降息25个基点"]
    assert w["publish_time_bj"] == "2026-10-05T21:30:00"           # RFC2822→北京
    assert w["session"] == "非交易日" and w["trade_date"] == "20261008"
    e = items["美联储降息 25 个基点！"]
    assert e["dup_group"] == w["dup_group"]                        # 跨运行同组
    assert e["dup_group"] in (item_id("wallst", "w1"), item_id("east", "e1"))
    cats = json.loads(w["cats_all"])
    assert ["美国", "美联储"] in cats
    r2 = con.execute("SELECT window_from, window_to FROM runs ORDER BY started_at").fetchall()
    assert r2[1]["window_from"] <= r2[0]["window_to"]              # 30min 重叠
    con.close()


def test_sample_file_source_and_ids(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"title": "测试快讯", "orig_id": "9",
                             "publish_time": "1728000000"}, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    got = SampleFileSource(str(f)).fetch(datetime(2024, 10, 1, 0, 0), datetime(2024, 10, 10, 0, 0))
    assert len(got) == 1
    assert item_id("cls", "1001") == item_id("cls", "1001")
    assert item_id("cls", "1001") != item_id("east", "1001")
