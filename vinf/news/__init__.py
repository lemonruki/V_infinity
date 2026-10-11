# -*- coding: utf-8 -*-
"""vinf.news — 新闻与公告采集模块（TASK_405N1 S2-S5 平台侧）。

分轨：
- 结构/分类/时段规则/去重/采集编排：本模块（已完成）；
- 真实数据源适配器：等 AutoClaw 的 S1 渠道探测原始样本（sources.py 的
  BaseSource 接口 + SampleFileSource 即为其准备——样本 JSONL 直接可灌）。

写库授权仅限 D:\\stockdb\\news\\news.db 与本仓库；不连 stockdb(7899)；不建定时任务。
"""
from .schema import connect_db, init_db, NEWS_DB_DEFAULT
from .sessions import to_beijing, to_beijing_detail, session_and_trade_date, TradeCalendar, SLOTS
from .classify import classify_item, classify_all, extract_entities, importance_v1
from .dedup import normalize_title, assign_dup_groups, title_sim
from .sources import RawItem, BaseSource, SampleFileSource, REGISTRY
from .collector import Collector, run_slot, item_id

__all__ = ["connect_db", "init_db", "NEWS_DB_DEFAULT", "to_beijing", "to_beijing_detail",
           "session_and_trade_date", "TradeCalendar", "SLOTS", "classify_item", "classify_all",
           "extract_entities", "importance_v1", "normalize_title", "assign_dup_groups",
           "title_sim", "RawItem", "BaseSource", "SampleFileSource", "REGISTRY",
           "Collector", "run_slot", "item_id"]
