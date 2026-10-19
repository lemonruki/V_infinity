# -*- coding: utf-8 -*-
"""数据源适配接口（TASK_405N1 S4）。真实渠道适配等 AutoClaw 的 S1 探测原始样本；
SampleFileSource 直接吃样本 JSONL（每行一个 RawItem 字段 dict），供单测与空跑。"""
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class RawItem:
    source: str
    title: str
    url: str = ""
    channel: str = ""
    summary: str = ""
    content: str = ""                                    # 仅条款允许时保存
    publish_time: str = ""                               # 原文时间（原样）
    publish_tz: str = ""                                 # 原文时区；空=按北京时间
    lang: str = "zh"
    orig_id: str = ""                                    # 同来源去重键（缺省用 url）
    raw: dict = field(default_factory=dict)

    def dedup_key(self):
        return self.orig_id or self.url or self.title


class BaseSource:
    """适配器基类：fetch(window_from, window_to) → list[RawItem]。
    window_* 为北京时间 naive datetime。子类自捕异常可不抛——采集器单独隔离失败。"""
    name = "base"
    region = None                                        # 来源默认地区（分类回退用）
    source_weight = 2                                    # importance v1 来源权重
    enabled = True                                       # False=配置停用（采集器跳过）

    def fetch(self, window_from: datetime, window_to: datetime):
        raise NotImplementedError


class SampleFileSource(BaseSource):
    """从 JSONL 文件读样本（AutoClaw S1 原始样本 / 测试）。文件内时间视为北京时间。
    行字段同 RawItem；支持 'publish_dt' 为 ISO 字符串。"""

    def __init__(self, path, name=None, region=None, source_weight=2):
        self.path = path
        self.name = name or os.path.splitext(os.path.basename(path))[0]
        self.region = region
        self.source_weight = source_weight

    def fetch(self, window_from, window_to):
        out = []
        if not os.path.exists(self.path):
            return out
        with open(self.path, encoding="utf-8") as _fh:
            for ln in _fh:
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                pt = d.get("publish_time") or d.get("publish_dt") or ""
                try:
                    dt = datetime.fromisoformat(str(pt).replace("T", " ").replace("Z", ""))
                except ValueError:
                    dt = None
                if dt is not None and not (window_from - timedelta(minutes=30) <= dt <= window_to + timedelta(minutes=30)):
                    continue
                out.append(RawItem(
                    source=d.get("source") or self.name, title=d.get("title") or "",
                    url=d.get("url") or "", channel=d.get("channel") or "",
                    summary=d.get("summary") or "", content=d.get("content") or "",
                    publish_time=str(pt), publish_tz=d.get("publish_tz") or "",
                    lang=d.get("lang") or "zh", orig_id=str(d.get("orig_id") or ""),
                    raw=d))
        return out


REGISTRY = {}                                            # name → BaseSource 子类/工厂


def register(cls):
    REGISTRY[cls.name] = cls
    return cls
