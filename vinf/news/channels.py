# -*- coding: utf-8 -*-
"""新闻/公告渠道适配器 v2（审查方 7 项修正版）。

修正清单：
1. 向前翻页直到覆盖窗口起点（每源页数上限 5，记录覆盖状态）
2. sec_edgar 改用 full-text search 正确 API
3. cninfo 重试+退避
4. east_724 兼容字符串响应
5. items 表加 run_id（collector.py 侧）
6. 分类规则补充（降"其他"）
7. 未接入源清单见模块尾
"""
import json
import re
import time
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from .sources import RawItem, BaseSource, register

BJ = ZoneInfo("Asia/Shanghai")
ET_ = ZoneInfo("America/New_York")
_UA = {"User-Agent": "vinf.research@example.com"}  # SEC 要求标识
_UA_CN = {"User-Agent": "Mozilla/5.0 (research; vinf_factors)"}
MAX_PAGES = 30  # 审查方补充：30页上限（sina每50条约40分钟）


def _http_get(url, timeout=10, headers=None):
    # 全局按域限速/退避（vinf.netthrottle，2026-10-07 用户要求）：东财系 ≤1req/s、
    # 拒连退避 3 小时；退避期抛 DomainBlocked → 渠道层按单源失败隔离记录
    from vinf.netthrottle import get as _nt_get
    return _nt_get(url, timeout=timeout, headers=headers or _UA_CN)


def _http_post(url, data, timeout=15, headers=None):
    from vinf.netthrottle import post as _nt_post
    return _nt_post(url, data=data, timeout=timeout, headers=headers or _UA_CN)


def _bj_iso(dt_str):
    return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=BJ).isoformat()


# ===== 1. 向前翻页辅助 =====
def _covers_window(items, window_from):
    """检查最新获取的条目是否已覆盖窗口起点。
    publish_time 可能带时区后缀（+08:00/+00:00），window_* 为北京时间 naive——
    统一换算到北京时间再比较；否则 TypeError 被吞成 False，会导致每渠道每次
    都翻满 MAX_PAGES（2026-10-07 实测 4520 条致去重 721s、看门狗触发）。"""
    if not items:
        return False
    oldest = items[-1].publish_time
    try:
        oldest_dt = datetime.fromisoformat(oldest)
        if oldest_dt.tzinfo is not None:
            oldest_dt = oldest_dt.astimezone(BJ).replace(tzinfo=None)
        return oldest_dt <= window_from
    except (ValueError, TypeError):
        return False


# ===== 4. east_724 兼容字符串 =====
@register
class Eastmoney724Source(BaseSource):
    name = "east_724"
    region = "中国宏观与政策"
    url_tpl = ("https://np-listapi.eastmoney.com/comm/web/getFastNewsList?"
               "client=web&biz=web_724&fastColumn=102&sortEnd={cursor}&pageSize=50")

    @staticmethod
    def parse(payload):
        # 兼容：payload 可能是 dict / str / list
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return []
        if isinstance(payload, dict):
            items = (payload.get("data", {}) or {}).get("fastNewsList") or payload.get("fastNewsList") or []
        else:
            items = payload if isinstance(payload, list) else []
        out = []
        for it in items:
            if isinstance(it, str):
                continue
            if not it.get("title"):
                continue
            out.append(RawItem(
                source="east_724", title=it["title"], summary=it.get("summary") or "",
                url=f"https://finance.eastmoney.com/a/{it.get('code')}.html",
                publish_time=_bj_iso(it["showTime"]), publish_tz="+08:00",
                orig_id=str(it.get("code") or ""), raw=it))
        return out

    def fetch(self, window_from, window_to):
        all_items = []
        cursor = ""
        self._pages_fetched = 0
        for page in range(MAX_PAGES):
            # 2026-10-07 起接口要求 req_trace（缺省返回 "Required String parameter
            # 'req_trace' is not present"），值用毫秒时间戳；另带 Referer
            req_trace = str(int(time.time() * 1000))
            url = self.url_tpl.format(cursor=cursor) + f"&req_trace={req_trace}"
            self._pages_fetched = page + 1
            try:
                raw = _http_get(url, headers={**_UA_CN,
                                              "Referer": "https://kuaixun.eastmoney.com/"})
                data = json.loads(raw)
            except Exception:
                if not all_items:
                    raise                               # 首页失败=整源失败，上抛记录
                break                                   # 续页失败=用已取数据
            items = self.parse(data)
            if not items:
                break
            all_items.extend(items)
            if _covers_window(items, window_from):
                break
            # 翻页：用最后一条的 realSort 作为 sortEnd cursor
            last = items[-1].raw if hasattr(items[-1], "raw") else {}
            cursor = str(last.get("realSort", ""))
            if not cursor:
                break
        return all_items


@register
class Sina724Source(BaseSource):
    name = "sina_724"
    region = "中国宏观与政策"

    @staticmethod
    def parse(payload, page=1):
        items = payload.get("result", {}).get("data", {}).get("feed", {}).get("list", [])
        out = []
        for it in items:
            txt = re.sub(r"<[^>]+>", "", it.get("rich_text") or "").strip()
            if not txt:
                continue
            out.append(RawItem(
                source="sina_724", title=txt[:80], summary=txt,
                publish_time=_bj_iso(it["create_time"]), publish_tz="+08:00",
                orig_id=str(it.get("id") or ""), raw={"page": page, "id": it.get("id")}))
        return out

    def fetch(self, window_from, window_to):
        all_items = []
        self._pages_fetched = 0
        for page in range(1, MAX_PAGES + 1):
            self._pages_fetched = page
            url = (f"https://zhibo.sina.com.cn/api/zhibo/feed?callback=&page={page}"
                   f"&page_size=50&zhibo_id=152&tag_id=0&dire=f&dpc=1")
            try:
                data = json.loads(_http_get(url))
            except Exception:
                if not all_items:
                    raise                               # 首页失败=整源失败，上抛记录
                break                                   # 续页失败=用已取数据
            items = self.parse(data, page)
            if not items:
                break
            all_items.extend(items)
            if _covers_window(items, window_from):
                break
        return all_items


@register
class WallstreetcnSource(BaseSource):
    name = "wallstreetcn"
    region = "全球"

    @staticmethod
    def parse(payload):
        items = payload.get("data", {}).get("items", [])
        out = []
        for it in items:
            title = it.get("title") or re.sub(r"<[^>]+>", "", it.get("content_text") or "")[:80]
            if not title:
                continue
            ts = it.get("display_time")
            pt = datetime.fromtimestamp(int(ts), tz=BJ).isoformat() if ts else ""
            out.append(RawItem(
                source="wallstreetcn", title=title,
                summary=(it.get("content_text") or "")[:500],
                url=it.get("uri") or "",
                publish_time=pt, publish_tz="+08:00",
                orig_id=str(it.get("id") or ""), raw=it))
        return out

    def fetch(self, window_from, window_to):
        all_items = []
        cursor = ""
        self._pages_fetched = 0
        for page in range(MAX_PAGES):
            self._pages_fetched = page + 1
            url = ("https://api-one-wscn.awtmt.com/apiv1/content/lives?channel="
                   f"global-channel&limit=50&cursor={cursor}")
            try:
                data = json.loads(_http_get(url))
            except Exception:
                if not all_items:
                    raise                               # 首页失败=整源失败，上抛记录
                break                                   # 续页失败=用已取数据
            items = self.parse(data)
            if not items:
                break
            all_items.extend(items)
            if _covers_window(items, window_from):
                break
            next_cur = (data.get("data", {}).get("next_cursor") or "")
            if not next_cur:
                break
            cursor = next_cur
        return all_items


@register
class ThsKuaixunSource(BaseSource):
    name = "ths_kuaixun"
    region = "A股"

    @staticmethod
    def parse(payload):
        items = payload.get("data", {}).get("list", [])
        out = []
        for it in items:
            if not it.get("title"):
                continue
            ts = it.get("ctime")
            pt = datetime.fromtimestamp(int(ts), tz=BJ).isoformat() if ts else ""
            out.append(RawItem(
                source="ths_kuaixun", title=it["title"], summary=it.get("digest") or "",
                url=it.get("url") or "", channel=it.get("tag") or "",
                publish_time=pt, publish_tz="+08:00",
                orig_id=str(it.get("id") or ""), raw=it))
        return out

    def fetch(self, window_from, window_to):
        all_items = []
        self._pages_fetched = 0
        for page in range(1, MAX_PAGES + 1):
            self._pages_fetched = page
            url = (f"https://news.10jqka.com.cn/tapp/news/push/stock/?page={page}"
                   f"&tag=&track=website&pagesize=50")
            try:
                data = json.loads(_http_get(url))
            except Exception:
                if not all_items:
                    raise                               # 首页失败=整源失败，上抛记录
                break                                   # 续页失败=用已取数据
            items = self.parse(data)
            if not items:
                break
            all_items.extend(items)
            if _covers_window(items, window_from):
                break
        return all_items


# ===== 3. cninfo 重试+退避（REVIEW_059：窗口日期区间 + 请求参数留痕 + 失败上抛） =====
@register
class CninfoSource(BaseSource):
    name = "cninfo"
    region = "A股"
    source_weight = 3
    MAX_PAGES_CNINFO = 5

    @staticmethod
    def parse(payload):
        items = payload.get("announcements") or []
        out = []
        for it in items:
            if not it.get("announcementTitle"):
                continue
            ts = it.get("announcementTime")
            pt = datetime.fromtimestamp(int(ts) / 1000.0, tz=timezone.utc).isoformat(
                timespec="seconds") if ts else ""
            out.append(RawItem(
                source="cninfo",
                title=f"{it.get('secName', '')}{it['announcementTitle']}",
                summary=f"公告：{it.get('secCode', '')} {it['announcementTitle']}",
                url="http://static.cninfo.com.cn/" + (it.get("adjunctUrl") or ""),
                publish_time=pt, publish_tz="+00:00",
                orig_id=str(it.get("announcementId") or ""), raw=it))
        return out

    @staticmethod
    def _query(page_num, se_date, column="szse"):
        """单次查询（column=szse 深市/创业板，sse 沪市——REVIEW_062 替代旧"公告时间戳"
        采集需覆盖两市）。失败时打印请求参数便于定位（cninfo 曾间歇 500，2026-10-07
        用原参数复测 200，定性为服务端瞬时故障；参数留痕保留）。"""
        body = urllib.parse.urlencode({
            "pageNum": str(page_num), "pageSize": "30", "column": column,
            "tabName": "fulltext", "stock": "", "searchkey": "",
            "secid": "", "plate": "", "category": "", "trade": "",
            "seDate": se_date}).encode("utf-8")
        headers = {**_UA_CN, "Content-Type": "application/x-www-form-urlencoded",
                   "Referer": ("http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?"
                               "url=disclosure/list/search")}
        try:
            resp = _http_post("https://www.cninfo.com.cn/new/hisAnnouncement/query",
                              body, timeout=15, headers=headers)
            return json.loads(resp)
        except Exception as e:
            print(f"[cninfo] FAIL {e!r} url=https://www.cninfo.com.cn/new/"
                  f"hisAnnouncement/query body={urllib.parse.unquote_plus(body.decode())}",
                  file=__import__('sys').stderr, flush=True)
            raise

    def fetch(self, window_from, window_to):
        # seDate 覆盖整个窗口（旧实现只查 window_to 单日，多日窗口漏公告）
        se = f"{window_from.strftime('%Y-%m-%d')}~{window_to.strftime('%Y-%m-%d')}"
        self._pages_fetched = 0
        all_items = []
        last_err = None
        for column in ("szse", "sse"):                  # 深市(含创业板) + 沪市
            for page_num in range(1, self.MAX_PAGES_CNINFO + 1):
                data = None
                for attempt in range(3):                # 重试+退避：1s → 2s
                    try:
                        data = self._query(page_num, se, column)
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        if attempt < 2:
                            time.sleep(2 ** attempt)
                if data is None:
                    if last_err is not None and not all_items:
                        raise last_err                  # 两市皆空且失败才上抛
                    break
                self._pages_fetched += 1
                items = self.parse(data)
                if not items:
                    break
                all_items.extend(items)
                if len(items) < 30 or _covers_window(items, window_from):
                    break
        return all_items


# ===== 2. sec_edgar（2026-10-07 REVIEW_059 配置停用：接口不稳，启用需重新验证） =====
@register
class SecEdgarSource(BaseSource):
    name = "sec_edgar"
    region = "美国"
    source_weight = 3
    enabled = False                                     # 配置停用；采集器跳过并记 disabled

    @staticmethod
    def parse(payload):
        rows = payload if isinstance(payload, list) else payload.get("hits", {}).get("hits", [])
        out = []
        for h in rows:
            s = h.get("_source", h)
            acc = s.get("acceptanceDateTime")
            if acc:
                pt, tz = acc, None
            else:
                fd = s.get("filingDate")
                if not fd:
                    continue
                d = datetime.strptime(fd, "%Y-%m-%d").replace(
                    hour=23, minute=59, second=59, tzinfo=ET_)
                pt, tz = d.isoformat(), None
            ad = h.get("_id", "")
            cik = s.get("cik", "")
            out.append(RawItem(
                source="sec_edgar",
                title=f"SEC {s.get('form', '?')} filing: {s.get('display_names', cik)}",
                summary=f"CIK={cik} form={s.get('form')} filed={s.get('filingDate')}",
                url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}",
                publish_time=pt, publish_tz=tz,
                orig_id=str(ad or f"{cik}{s.get('filingDate')}"), raw=s))
        return out

    def fetch(self, window_from, window_to):
        self._pages_fetched = 1
        start = window_from.strftime("%Y-%m-%d")
        end = window_to.strftime("%Y-%m-%d")
        all_items = []
        # EDGAR full-text search API
        for start_idx in range(0, 200, 100):  # 最多 200 条
            url = (f"https://efts.sec.gov/LATEST/search-index?q=*&dateRange=custom"
                   f"&startdt={start}&enddt={end}&forms=8-K&start={start_idx}")
            try:
                raw = _http_get(url, timeout=15, headers=_UA)
                data = json.loads(raw)
            except Exception:
                # 备用：browse-edgar atom feed
                try:
                    url2 = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                            f"&CIK=0000320193&type=8-K&dateb=&owner=include&count=40"
                            f"&output=atom")
                    raw2 = _http_get(url2, timeout=15, headers=_UA)
                    root = ElementTree.fromstring(raw2)
                    for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
                        title = (entry.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
                        updated = (entry.findtext("{http://www.w3.org/2005/Atom}updated") or "").strip()
                        if title and updated:
                            all_items.append(RawItem(
                                source="sec_edgar", title=title,
                                summary=updated, url="",
                                publish_time=updated, publish_tz=None,
                                orig_id=title, raw={"title": title, "updated": updated}))
                except Exception:
                    pass
                break
            items = self.parse(data)
            if not items:
                break
            all_items.extend(items)
            if len(items) < 100:
                break
        return all_items


@register
class FedRssSource(BaseSource):
    name = "fed_rss"
    region = "美国"
    source_weight = 3

    @staticmethod
    def parse(xml_bytes):
        root = ElementTree.fromstring(xml_bytes)
        out = []
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            if not title:
                continue
            pd_ = (it.findtext("pubDate") or "").strip()
            try:
                pt = parsedate_to_datetime(pd_).isoformat()
            except (TypeError, ValueError):
                pt = ""
            out.append(RawItem(
                source="fed_rss", title=title,
                summary=(it.findtext("description") or "")[:500],
                url=(it.findtext("link") or "").strip(),
                publish_time=pt, publish_tz=None,
                orig_id=(it.findtext("guid") or it.findtext("link") or title),
                raw={"title": title, "pubDate": pd_}))
        return out

    def fetch(self, window_from, window_to):
        self._pages_fetched = 1
        return self.parse(_http_get(
            "https://www.federalreserve.gov/feeds/press_all.xml",
            headers=_UA_CN))


NEWS_SOURCES = [Eastmoney724Source, Sina724Source, WallstreetcnSource, ThsKuaixunSource,
                CninfoSource, SecEdgarSource, FedRssSource]
