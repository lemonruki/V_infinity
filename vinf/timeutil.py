# -*- coding: utf-8 -*-
"""时间口径（SYSTEM_SPEC v1.7 §3.1）：所有时间一律北京时间（UTC+8）。
- 时间戳一律带 +08:00 存储与比较；禁止 aware/naive 混用；
- 外部 UTC 时间入库时转换为北京时间，同时保留原始串；
- 新代码一律用 now_cn()；禁止直接用不带时区的 datetime.now()
  （tests/test_time_cn.py 以基线白名单方式静态检查存量违规，只减不增）。
"""
from datetime import datetime
from zoneinfo import ZoneInfo

CN_TZ = ZoneInfo("Asia/Shanghai")


def now_cn() -> datetime:
    """当前北京时间（tz-aware，+08:00）。"""
    return datetime.now(tz=CN_TZ)


def to_cn(dt: datetime) -> datetime:
    """任意 aware 时间转北京时间；naive 输入按北京时间补时区。"""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CN_TZ)
    return dt.astimezone(CN_TZ)


def iso_cn(dt: datetime = None) -> str:
    """北京时间 ISO 串（带 +08:00）。缺省取当前时间。"""
    return to_cn(dt if dt is not None else now_cn()).isoformat(timespec="seconds")
