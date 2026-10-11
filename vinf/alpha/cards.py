# -*- coding: utf-8 -*-
"""候选卡登记（R1）：把 docs/ALPHA_CANDIDATES.md 的卡片写成可检验的定义。

每张卡事先写定：用途、事先方向（照卡片，不调整）、经济学理由、PIT 规则、依赖的 Tushare 表和列、
参数网格（网格里的每个特征、每个事件定义各算一次试验）、状态。
- registered：特征已登记进 registry（走 scripts/research_run.py），事件定义交给 C4 event_study；
- definition_only：只写定义、不登记（5 分钟线类，等 R2 回补和质检）；
- deferred：暂缓。
卡片只定义“测什么”，不代表有效；结论由审查方裁定。
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple

STATUSES = ("registered", "definition_only", "deferred")


@dataclass(frozen=True)
class EventDef:
    name: str
    builder: str                    # vinf.alpha.events_info 里的函数名
    kwargs: Tuple[Tuple[str, object], ...]
    sign_prior: int                 # 事先方向：事件后超额收益的符号
    horizons: Tuple[int, ...]       # 报告的 CAR 周期（交易日）
    primary_h: int


@dataclass(frozen=True)
class Card:
    id: str
    title: str
    use: str                        # 独立信号 / 持仓回避 / 止盈 …
    sign_prior: int                 # 卡片层面的事先方向（各特征、事件另有自己的方向，必须一致）
    rationale: str
    pit_rule: str
    tables: Dict[str, Tuple[str, ...]]
    features: Tuple[str, ...] = ()
    events: Tuple[EventDef, ...] = ()
    status: str = "registered"
    note: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def n_trials(self):
        """参数网格大小 = 试验次数：每个特征 1 次，每个事件定义 1 次。"""
        return len(self.features) + len(self.events)


def _ev(name, builder, sign, horizons, primary, **kw):
    return EventDef(name, builder, tuple(sorted(kw.items())), sign, tuple(horizons), primary)


CARDS: Dict[str, Card] = {}


def _add(c: Card):
    if c.status not in STATUSES:
        raise ValueError(f"{c.id} 状态 {c.status} 不在 {STATUSES}")
    if c.id in CARDS:
        raise ValueError(f"卡片重复：{c.id}")
    CARDS[c.id] = c


_add(Card(
    "E6", "业绩超预期漂移", "独立信号", +1,
    "业绩预告比同期上一次预告上修、或大幅超过去年同期，是公司释放的超预期信息；"
    "投资者反应不足，公告后 20–60 天正向漂移（盈余公告漂移）",
    "forecast、express 按 ann_date 的下一个交易日生效；上修只和同一报告期更早公告的预告比较；"
    "同比超预期每个报告期只取第一次达到门槛的公告",
    {"forecast": ("ts_code", "ann_date", "end_date", "type", "p_change_min", "p_change_max"),
     "express": ("ts_code", "ann_date", "end_date", "yoy_net_profit")},
    features=("e6_fcst_upgrade_60", "e6_yoy_ann_60"),
    events=(_ev("E6_fcst_upgrade", "e6_events", +1, (5, 10, 20, 40, 60), 20, kind="fcst_upgrade"),
            _ev("E6_yoy_beat_50", "e6_events", +1, (5, 10, 20, 40, 60), 20, kind="yoy_beat_50"),
            _ev("E6_yoy_beat_100", "e6_events", +1, (5, 10, 20, 40, 60), 20, kind="yoy_beat_100")),
    note="C3c 的 SUE（sue_ni、sue_rev）已登记，作为本卡的对照，不重复计入试验"))

_add(Card(
    "E7", "重要股东增减持", "独立信号；减持计划用于回避", +1,
    "董监高和大股东比外部投资者更了解公司：增持是看好的信号（+），减持是看空的信号（−）；"
    "股权质押比例高的公司，股东有被动减持和控制权风险，作为风险过滤项",
    "stk_holdertrade 按 ann_date 的下一个交易日生效，同一股票同一公告日合并；"
    "pledge_stat 没有发布日期，截止日后第 1 个交易日再往后 5 个交易日起可用",
    {"stk_holdertrade": ("ts_code", "ann_date", "holder_type", "in_de", "change_ratio"),
     "pledge_stat": ("ts_code", "end_date", "pledge_ratio")},
    features=("e7_insider_net_60",),
    events=(_ev("E7_increase_any", "e7_events", +1, (5, 10, 20, 40, 60), 20, kind="increase_any"),
            _ev("E7_increase_exec", "e7_events", +1, (5, 10, 20, 40, 60), 20, kind="increase_exec"),
            _ev("E7_decrease_any", "e7_events", -1, (5, 10, 20, 40, 60), 20, kind="decrease_any")),
    note="质押比例只作为事件属性（pledge_ratio）附在 E7 事件上，不单独计为试验"))

_add(Card(
    "E8", "限售股解禁", "持仓回避", -1,
    "大比例解禁带来潜在抛售供给，解禁前后股价承压",
    "share_float 的解禁安排从公告日的下一个交易日起可知；特征只汇总已公告、解禁日落在 "
    "[今天 − 7 天, 今天 + 30 天] 的解禁；事件的决策日为解禁前约 20 个交易日，且晚于公告日",
    {"share_float": ("ts_code", "ann_date", "float_date", "float_share"),
     "daily_basic": ("ts_code", "trade_date", "float_share")},
    features=("e8_unlock_ahead",),
    events=(_ev("E8_unlock_5pct", "e8_events", -1, (5, 10, 20, 25), 25, min_ratio=5.0),),
    note="比例 = 解禁股数 ÷ 公告前一交易日的流通股本（占流通盘 %，审查方裁定 D-R1b-3）"))

_add(Card(
    "E9", "融资拥挤", "止盈与回避", -1,
    "融资余额占流通市值的比例短期急升或处于历史高位，说明杠杆资金拥挤；去杠杆时抛压集中，之后反转",
    "margin_detail 沪市滞后 1 个、深市滞后 2 个交易日（C3a）；circ_mv 为 close_t",
    {"margin_detail": ("ts_code", "trade_date", "rzye"),
     "daily_basic": ("ts_code", "trade_date", "circ_mv")},
    features=("e9_crowd_chg_10", "e9_crowd_pctl_250"),
    note="C3b 的 margin_crowding（拥挤度水平）已登记，作为本卡的对照，不重复计入试验"))


def check_consistency(registry):
    """登记了的卡：特征都在 registry 里、方向与卡片一致；事件方向只能是 ±1；定义了生成函数。"""
    from . import events_info
    problems = []
    for c in CARDS.values():
        if c.status != "registered":
            if c.features and any(f in registry for f in c.features):
                problems.append(f"{c.id} 状态 {c.status}，但特征已登记")
            continue
        for f in c.features:
            if f not in registry:
                problems.append(f"{c.id}：特征 {f} 未登记")
            elif registry[f].sign_prior != _feature_sign(c, f):
                problems.append(f"{c.id}：特征 {f} 方向 {registry[f].sign_prior} 与卡片不一致")
        for e in c.events:
            if e.sign_prior not in (1, -1):
                problems.append(f"{c.id}：事件 {e.name} 方向必须是 ±1")
            if not hasattr(events_info, e.builder):
                problems.append(f"{c.id}：事件 {e.name} 的生成函数 {e.builder} 不存在")
    return problems


def _feature_sign(card, name):
    return card.extra.get("feature_signs", {}).get(name, card.sign_prior)


def build_events(card_id, event_name, g, **extra):
    """按卡片定义生成事件表（g：PITGrids）。"""
    from . import events_info
    e = next(x for x in CARDS[card_id].events if x.name == event_name)
    return getattr(events_info, e.builder)(g, **dict(e.kwargs), **extra)


def export_markdown():
    rows = ["| 卡 | 名称 | 状态 | 用途 | 事先方向 | 特征 | 事件定义 | 试验次数 | 依赖的表 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    sgn = {1: "+", -1: "−", 0: "0"}
    for c in CARDS.values():
        ev = "；".join(f"{e.name}（{sgn[e.sign_prior]}，h={e.primary_h}）" for e in c.events) or "—"
        rows.append(f"| {c.id} | {c.title} | {c.status} | {c.use} | {sgn[c.sign_prior]} | "
                    f"{', '.join(c.features) or '—'} | {ev} | {c.n_trials} | {', '.join(c.tables)} |")
    return "\n".join(rows)
