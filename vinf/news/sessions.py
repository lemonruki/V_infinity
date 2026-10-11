# -*- coding: utf-8 -*-
"""发布时间与交易时段规则（TASK_405N1 S2 + REVIEW_036 二.2 修正）。

时间状态三分类（items 落库字段）：
- 原文无时间 → no_publish_time=1（不得用采集时间冒充）；
- 原文有时间但解析失败/时区未知 → **time_parse_error=1 并保留原串**（publish_time 原样）；
  两者 session/trade_date 均置空。
- 正常 → publish_time_bj（北京时间 naive）。

支持格式：ISO（含偏移）、'YYYY-MM-DD HH:MM[:SS]'、RFC 2822（RSS：'Mon, 05 Oct 2026
09:30:00 -0400'/'GMT'，email.utils 解析）、Unix 时间戳（纯数字 10 位=秒、13 位=毫秒）。
**时区缩写不猜**：EST/EDT/CST/CDT/MST/MDT/PST/PDT 等北美缩写一律判 time_parse_error
（EST 是固定 UTC−5，夏令时期间差 1 小时且落在 21:30 边界附近；EDT 直接无定义）——
适配器必须输出带明确偏移的 ISO 时间（REVIEW_036 要求）。GMT/UTC/+08:00 不受影响。

session（相对 A 股，交易日历=relay trade_cal SSE 只读；REVIEW_036 三.4 增午休）：
    交易日：t < 09:30 盘前；09:30 ≤ t < 11:30 盘中；11:30 ≤ t < 13:00 午休；
            13:00 ≤ t < 15:00 盘中；t ≥ 15:00 盘后
    非交易日（周末/节假日）：非交易日
trade_date 归属：盘前/盘中/午休 → 当交易日；**盘后与非交易日 → 下一交易日**。
"""
import sqlite3
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

BJ = ZoneInfo("Asia/Shanghai")
SLOTS = {"0830": "盘前", "1135": "盘中(午间休市)", "2100": "美股开盘前",
         "0005": "凌晨", "manual": "手动"}

# 北美等歧义缩写：拒绝猜测（REVIEW_036 二.2）
_AMBIGUOUS_TZ = {"EST", "EDT", "CST", "CDT", "MST", "MDT", "PST", "PDT", "CT", "ET", "PT"}
_FIXED_OK = {"GMT", "UTC", "UTC+8", "GMT+8", "BJ", "BJT", "CST_CN"}


class TimeParseError(Exception):
    pass


def _parse_dt(s):
    """返回 naive datetime（视为原时区未定）或 aware datetime。失败 raise TimeParseError。"""
    s = str(s).strip()
    if not s:
        raise TimeParseError("empty")
    # Unix 时间戳：纯数字 10 位=秒 / 13 位=毫秒
    if s.isdigit() and len(s) in (10, 13):
        v = int(s) / (1000.0 if len(s) == 13 else 1.0)
        return datetime.fromtimestamp(v, tz=timezone.utc)
    # RFC 2822（RSS 常见：'Mon, 05 Oct 2026 09:30:00 -0400' / '+0000 (GMT)'）
    if "," in s and any(m in s[:12] for m in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
        try:
            dt = parsedate_to_datetime(s)
            if dt.tzinfo is None:                        # 无时区的 RFC2822 视为解析失败
                raise TimeParseError(f"RFC2822 无时区: {s!r}")
            return dt
        except (TypeError, ValueError) as e:
            raise TimeParseError(f"RFC2822 解析失败: {s!r} ({e})")
    for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S.%f%z", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M", "%Y%m%d %H%M%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(s.replace("T", " "), fmt)
        except ValueError:
            continue
    raise TimeParseError(f"未知格式: {s!r}")


def to_beijing_detail(publish_time, publish_tz=None):
    """→ (bj_naive_datetime | None, status)。status: None=正常 / 'missing' / 'parse_error'。"""
    if publish_time in (None, ""):
        return None, "missing"
    try:
        dt = _parse_dt(publish_time)
    except TimeParseError:
        return None, "parse_error"
    if dt.tzinfo is not None:                            # 自带偏移（ISO/RFC2822/时间戳）
        return dt.astimezone(BJ).replace(tzinfo=None), None
    tz = (publish_tz or "Asia/Shanghai").strip()
    if not tz or tz in ("BJ", "BJT", "GMT+8", "UTC+8", "+08:00", "Asia/Shanghai"):
        return dt.replace(tzinfo=None), None             # 缺省视为北京时间（中文源惯例）
    if tz.upper() in _AMBIGUOUS_TZ:
        return None, "parse_error"                       # 缩写不猜（REVIEW_036）
    try:
        if tz.startswith(("+", "-")) and ":" in tz:
            sign = 1 if tz[0] == "+" else -1
            h, m = tz[1:].split(":")
            dt = dt.replace(tzinfo=timezone(sign * timedelta(hours=int(h), minutes=int(m))))
        else:
            dt = dt.replace(tzinfo=ZoneInfo(tz))
        return dt.astimezone(BJ).replace(tzinfo=None), None
    except Exception:
        return None, "parse_error"


def to_beijing(publish_time, publish_tz=None):
    """兼容入口：只返回 bj naive（或 None）。新代码用 to_beijing_detail。"""
    bj, _ = to_beijing_detail(publish_time, publish_tz)
    return bj


class TradeCalendar:
    """relay trade_cal 只读封装（SSE 开市日集合；进程内缓存）。"""

    def __init__(self, con: sqlite3.Connection):
        self.days = frozenset(r[0] for r in con.execute(
            "SELECT cal_date FROM trade_cal WHERE exchange='SSE' AND is_open=1"))

    def is_open(self, ymd: str) -> bool:
        return ymd in self.days

    def next_open(self, ymd: str) -> str:
        d = datetime.strptime(ymd, "%Y%m%d")
        for _ in range(40):
            d += timedelta(days=1)
            if d.strftime("%Y%m%d") in self.days:
                return d.strftime("%Y%m%d")
        raise ValueError(f"{ymd} 之后 40 天内无开市日")


def session_and_trade_date(publish_time_bj, cal: TradeCalendar):
    """北京时间 naive → (session, trade_date)。无法定位（无时间/日历外）→ (None, None)。"""
    if publish_time_bj is None:
        return None, None
    dt = publish_time_bj if isinstance(publish_time_bj, datetime) else _parse_dt(str(publish_time_bj))
    ymd = dt.strftime("%Y%m%d")
    hm = dt.hour * 60 + dt.minute
    if cal.is_open(ymd):
        if hm < 9 * 60 + 30:
            return "盘前", ymd
        if hm < 11 * 60 + 30:
            return "盘中", ymd
        if hm < 13 * 60:
            return "午休", ymd                            # REVIEW_036 三.4
        if hm < 15 * 60:
            return "盘中", ymd
        return "盘后", cal.next_open(ymd)
    return "非交易日", cal.next_open(ymd)
