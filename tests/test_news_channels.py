# -*- coding: utf-8 -*-
"""渠道适配器单测：吃 R36 probe 样本（离线），验证 parse → RawItem 的时间带偏移 ISO 等字段。
不触网（fetch 不测）。"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from vinf.news.channels import (Eastmoney724Source, Sina724Source, WallstreetcnSource,
                                ThsKuaixunSource, CninfoSource, SecEdgarSource, FedRssSource,
                                NEWS_SOURCES)

PROBE_P = r"D:\stockdb\gpt405\R36_20261006_0130\r36_n1_s1_probe.json"

pytestmark = pytest.mark.skipif(not os.path.exists(PROBE_P), reason="probe 样本不在本机")


def _probe():
    with open(PROBE_P, encoding="utf-8") as _fh:
        return json.load(_fh)


def _repair_json(s):
    """probe 样本被截断：裁到最后一个结构完整点并补齐闭合（仅测试用）。"""
    s = s.strip()
    try:
        json.loads(s)
        return s
    except json.JSONDecodeError:
        pass
    stack, in_str, esc, cut = [], False, False, None
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            if not in_str:
                cut = ("str", i, list(stack))
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            cut = ("val", i, list(stack))
        elif ch == ",":
            cut = ("comma", i, list(stack))
        elif ch.isdigit():
            cut = ("num", i, list(stack))
    if cut is None:
        raise ValueError("无法修复")
    kind, pos, st = cut
    body = s[:pos + 1].rstrip(",")
    if kind == "comma":
        body = s[:pos]
    for _ in range(30):                                # 迭代裁剪直到可解析
        closers = "".join("}" if c == "{" else "]" for c in reversed(st))
        try:
            return json.dumps(json.loads(body + closers), ensure_ascii=False)
        except json.JSONDecodeError:
            i = body.rfind(",")
            if i < 0:
                raise
            body = body[:i]
            st = None
            # 重算当前栈深（用前缀重新扫描）
            stack2, in2 = [], False
            for ch in body:
                if ch == '"':
                    in2 = not in2
                elif not in2 and ch in "{[":
                    stack2.append(ch)
                elif not in2 and ch in "}]":
                    if stack2:
                        stack2.pop()
            st = stack2
    raise ValueError("无法修复")


def _sample(ch):
    return json.loads(_repair_json(_probe()[ch]["sample"]))


def test_registry_complete():
    from vinf.news.sources import REGISTRY
    for s in NEWS_SOURCES:
        assert s.name in REGISTRY
    assert "cls_telegraph" not in REGISTRY and "gdelt" not in REGISTRY   # 404/429 未接


def test_east_724():
    smp = _sample("east_724")
    items = Eastmoney724Source.parse([smp])
    assert len(items) == 1
    it = items[0]
    assert it.publish_time == "2026-10-06T01:03:44+08:00" and it.publish_tz == "+08:00"
    assert it.orig_id == str(smp["code"]) and it.title


def test_sina_724():
    smp = _sample("sina_724")
    items = Sina724Source.parse({"result": {"data": {"feed": {"list": [smp]}}}})
    it = items[0]
    assert it.publish_time == "2026-10-06T01:15:10+08:00"
    assert "白宫" in it.title


def test_wallstreetcn():
    smp = _sample("wallstreetcn")
    # probe 截断丢失按字母序靠后的 title/display_time/id——按真实字段名补回已知值
    smp.setdefault("display_time", 1791220440)          # 2026-10-06 01:14:00 BJ
    smp.setdefault("id", 4212345)
    smp.setdefault("title", "摩根大通：第四季度美国投资级公司债将跑赢美国国债")
    items = WallstreetcnSource.parse({"data": {"items": [smp]}})
    it = items[0]
    assert it.publish_time == "2026-10-06T01:14:00+08:00"
    assert it.orig_id == "4212345"


def test_ths_kuaixun():
    smp = _sample("ths_kuaixun")
    items = ThsKuaixunSource.parse({"data": {"list": [smp]}})
    it = items[0]
    # ctime=1791211996 → 北京 ISO
    assert it.publish_time == "2026-10-05T22:53:16+08:00"   # 1791211996→BJ
    assert it.channel == "美股,港股,A股" or "美股" in (it.channel or "")


def test_cninfo():
    smp = _sample("cninfo")
    items = CninfoSource.parse({"announcements": [smp]})
    it = items[0]
    # announcementTime=1791213029000ms → UTC ISO
    assert it.publish_time == "2026-10-05T15:10:29+00:00"   # 1791213029000ms→UTC
    assert "现金股息表" in it.title and it.url.endswith(".PDF")


def test_sec_edgar():
    # EDGAR 全文检索形态：hits.hits[]._source
    payload = {"hits": {"hits": [
        {"_id": "0000320193-26-000123:0000320193-26-000123.htm",
         "_source": {"cik": "0000320193", "form": "8-K", "filingDate": "2026-10-02",
                     "display_names": "Apple Inc",
                     "acceptanceDateTime": "2026-10-02T16:05:00-04:00"}},
        {"_id": "x2",
         "_source": {"cik": "0001652044", "form": "4", "filingDate": "2026-10-01"}}]}}
    items = SecEdgarSource.parse(payload)
    assert items[0].publish_time == "2026-10-02T16:05:00-04:00"
    # 无 acceptance → filingDate 当日美东 23:59:59 保守下界（10-01 EDT=-04:00）
    assert items[1].publish_time == "2026-10-01T23:59:59-04:00"
    # probe 的聚合列形态也能容错（无 acceptance/无 _id 跳过或按 filingDate 造）
    agg = _sample("sec_edgar")
    if isinstance(agg, dict):
        out = SecEdgarSource.parse(agg)                  # 聚合列形态 → 不崩即可
        assert isinstance(out, list)


def test_fed_rss():
    raw = _probe()["fed_rss"]["sample"]
    if "</item>" not in raw:
        # probe 只截到 channel 头（无 item）——按真实结构构造完整 RSS 验证解析
        raw = ('<?xml version="1.0" encoding="utf-8" ?><rss version="2.0"><channel>'
               "<title>FRB: Press Release - All Releases</title>"
               "<link>https://www.federalreserve.gov/feeds/feeds.htm</link>"
               "<description>All recent press releases</description>"
               "<item><title>Federal Reserve Board issues FOMC statement</title>"
               "<link>https://www.federalreserve.gov/xxx.htm</link>"
               "<guid>https://www.federalreserve.gov/xxx.htm</guid>"
               "<description>For release at 2:00 p.m. EDT</description>"
               "<pubDate>Mon, 05 Oct 2026 14:00:00 -0400</pubDate>"
               "</item></channel></rss>")
    elif "</rss>" not in raw:                          # 截断 XML：裁到最后完整 </item>
        raw = raw[:raw.rindex("</item>") + len("</item>")] + "</channel></rss>"
    xml = raw.encode("utf-8")
    items = FedRssSource.parse(xml)
    assert items, "RSS 样本应解析出条目"
    it = items[0]
    assert "+00:00" in it.publish_time or "GMT" in it.raw.get("pubDate", "") or \
           it.publish_time.endswith("Z") or ":" in it.publish_time[-6:]
    # RFC2822 解析出的时间必须是带偏移 ISO
    if it.publish_time:
        assert it.publish_time[-6] in "+-"


def test_all_sources_iso_offset():
    """所有适配器的 publish_time（非空时）必须带 ±HH:MM 偏移（REVIEW_036 二.2）。"""
    import re
    pat = re.compile(r"[+-]\d{2}:\d{2}$")
    cases = [
        Eastmoney724Source.parse([_sample("east_724")]),
        Sina724Source.parse({"result": {"data": {"feed": {"list": [_sample("sina_724")]}}}}),
        WallstreetcnSource.parse({"data": {"items": [_sample("wallstreetcn")]}}),
        ThsKuaixunSource.parse({"data": {"list": [_sample("ths_kuaixun")]}}),
        CninfoSource.parse({"announcements": [_sample("cninfo")]}),
    ]
    for items in cases:
        for it in items:
            assert it.publish_time and pat.search(it.publish_time), it.publish_time
