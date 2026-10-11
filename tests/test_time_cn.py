# -*- coding: utf-8 -*-
"""SYSTEM_SPEC v1.7 §3.1 时间口径：now_cn() 与"禁止裸 datetime.now()"静态检查。
存量违规以基线白名单固化（REVIEW_061 六：已有代码后续改动时顺带替换，只减不增）。"""
import re
from datetime import datetime
from pathlib import Path

from vinf.timeutil import now_cn, to_cn, iso_cn, CN_TZ

# 基线：{相对路径: 裸 datetime.now() 次数}（2026-10-07 快照；改文件时顺带清零并更新）
BASELINE = {
    "vinf/data/bars5m.py": 1,      # 存量，改动时顺带替换
    "vinf/news/collector.py": 3,   # 存量，改动时顺带替换
}
PATT = re.compile(r"datetime\.now\(\s*\)")


def test_now_cn_is_beijing_aware():
    d = now_cn()
    assert d.tzinfo is not None
    assert d.utcoffset().total_seconds() == 8 * 3600
    assert d.strftime("%z") == "+0800"
    # to_cn：naive 补 +08:00；aware 转换
    assert to_cn(datetime(2026, 10, 7, 12, 0)).utcoffset().total_seconds() == 8 * 3600
    from datetime import timezone
    utc = datetime(2026, 10, 7, 4, 0, tzinfo=timezone.utc)
    assert to_cn(utc).hour == 12
    assert iso_cn().endswith("+08:00")


def test_no_new_bare_datetime_now():
    root = Path(__file__).resolve().parent.parent / "vinf"
    counts = {}
    for p in root.rglob("*.py"):
        rel = p.relative_to(root.parent).as_posix()
        if rel == "vinf/timeutil.py":
            continue                     # 定义处文档字符串含示例文本
        n = len(PATT.findall(p.read_text(encoding="utf-8", errors="replace")))
        if n:
            counts[rel] = n
    extra = {k: v for k, v in counts.items() if v > BASELINE.get(k, 0)}
    assert not extra, f"新增裸 datetime.now()（应改用 now_cn()）: {extra}"
