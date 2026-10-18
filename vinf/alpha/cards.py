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
    module: str = "events_info"     # 生成函数所在模块（vinf.alpha.<module>）
    source: str = "pit"             # 生成函数的输入：pit = PITGrids；base = 已并入扩展网格的 base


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


def _ev(name, builder, sign, horizons, primary, module="events_info", source="pit", **kw):
    return EventDef(name, builder, tuple(sorted(kw.items())), sign, tuple(horizons), primary,
                    module, source)


CARDS: Dict[str, Card] = {}


def _add(c: Card):
    if c.status not in STATUSES:
        raise ValueError(f"{c.id} 状态 {c.status} 不在 {STATUSES}")
    if c.id in CARDS:
        raise ValueError(f"卡片重复：{c.id}")
    CARDS[c.id] = c


_add(Card(
    "E1", "冲高回落", "持仓的止盈和回避", -1,
    "短期涨幅极端、放量，同时当天出现长上影线或高开低走，说明追涨资金接力乏力、获利盘开始兑现；"
    "过度反应之后回吐，之后 5、10、20 天超额为负",
    "daily（high、low，原价）、daily_basic.volume_ratio 都是 close_t；涨幅分位只在当天截面里算；"
    "条件在 t 日收盘就能判断，决策日为 t",
    {"daily": ("ts_code", "trade_date", "open", "high", "low", "close"),
     "daily_basic": ("ts_code", "trade_date", "volume_ratio")},
    features=("e1_spike_fade",),
    events=(_ev("E1_spike_fade", "e1_events", -1, (5, 10, 20), 10,
                module="events_behavior", source="base"),),
    note="卡片列的 stk_limit 只用于涨停判定，本卡的条件没有用到；参数见 D-R1c-1"))

_add(Card(
    "E2", "低位吸筹", "提前布局", +1,
    "低波动横盘中温和放量、大单连续净流入、股东户数减少，说明有资金在不推高价格的情况下收集筹码；"
    "之后 20、60 天超额为正",
    "moneyflow 为 close_t；stk_holdernumber 从公告日的下一个交易日起可用，户数变化只和公告时已公告的上一期比；"
    "条件在 t 日收盘就能判断，决策日为 t；同一股票 20 个交易日内只算第一次",
    {"moneyflow": ("ts_code", "trade_date", "buy_lg_amount", "sell_lg_amount",
                   "buy_elg_amount", "sell_elg_amount"),
     "stk_holdernumber": ("ts_code", "ann_date", "end_date", "holder_num")},
    features=("e2_quiet_accum", "e2_holder_drop"),
    events=(_ev("E2_quiet_accum", "e2_events", +1, (5, 10, 20, 40, 60), 20,
                module="events_behavior", source="base"),),
    note="卡片提醒“大单分类噪声大”：大单条件只要求连续净流入，不用金额门槛"))

_add(Card(
    "E3", "龙虎榜席位", "独立信号", +1,
    "文献的普遍结论：机构席位净买入之后偏正（有研究支撑的需求），游资席位净买入之后偏反转（短线接力）",
    "龙虎榜在上榜日晚间才完整发布：按上榜日的下一个交易日落在事件行上；机构席位 = 营业部名称为“机构专用”",
    {"top_inst": ("ts_code", "trade_date", "exalter", "buy", "sell", "net_buy")},
    features=("e3_inst_net_5", "e3_hot_net_5"),
    events=(_ev("E3_inst_buy", "e3_events", +1, (1, 5, 10, 20), 5,
                module="events_behavior", source="base", kind="inst_buy"),
            _ev("E3_hot_buy", "e3_events", -1, (1, 5, 10, 20), 5,
                module="events_behavior", source="base", kind="hot_buy")),
    note="卡片列的 top_list（上榜汇总）没有用到：席位分类只需要 top_inst",
    extra={"feature_signs": {"e3_hot_net_5": -1}}))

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
    {"share_float": ("ts_code", "ann_date", "float_date", "float_share", "holder_name", "share_type"),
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


_add(Card(
    "E10", "涨停生态", "次日溢价；高位炸板用于回避", +1,
    "封单越强说明买盘越坚决，次日溢价越高（+）；高位板炸板说明接力资金撤退，之后风险集中释放（−）",
    "limit_list_d.fd_amount、daily.high 与 stk_limit.up_limit（touch_lu）、收盘涨停都是 close_t；"
    "条件在 t 日收盘就能判断，决策日为 t",
    {"limit_list_d": ("ts_code", "trade_date", "limit", "fd_amount"),
     "daily": ("ts_code", "trade_date", "high"), "stk_limit": ("ts_code", "trade_date", "up_limit")},
    features=("e10_seal_ratio", "e10_high_break"),
    events=(_ev("E10_high_break", "e10_events", -1, (1, 5, 10, 20), 5,
                module="events_market", source="base"),),
    note="C3d 已登记 lu_streak、lu_count_20、lu_break_20、lu_seal_5（连板高度、炸板次数、封板），作为本卡的对照，"
         "不重复计入；卡片列的 kpl_list 没有用到",
    extra={"feature_signs": {"e10_high_break": -1}}))

_add(Card(
    "E11", "机构调研", "独立信号", +1,
    "短期内调研机构突然增加，说明机构关注度上升，往往先于基本面信息被市场充分认识",
    "stk_surv 没有发布日期：按调研日的下一个交易日再往后 5 个交易日才可用（保守滞后）",
    {"stk_surv": ("ts_code", "surv_date", "rece_org")},
    features=("e11_surv_jump",),
    events=(_ev("E11_surv_spike", "e11_events", +1, (5, 10, 20, 40, 60), 20,
                module="events_market", source="base"),)))

_add(Card(
    "E12", "回购", "独立信号", +1,
    "回购预案说明管理层认为股价低估，实施时也是实际的买盘",
    "repurchase 按公告日的下一个交易日生效；只取每个回购的预案公告（proc 含“预案”）",
    {"repurchase": ("ts_code", "ann_date", "proc", "amount", "vol", "high_limit")},
    features=("e12_repurchase_60",),
    events=(_ev("E12_plan", "e12_events", +1, (5, 10, 20, 40, 60), 20, module="events_market"),)))

_add(Card(
    "E13", "大宗交易", "持仓回避", -1,
    "大幅折价、连续多笔的大宗交易多是大股东或机构折价出货，二级市场承接压力大",
    "block_trade 在交易日晚间发布：按交易日的下一个交易日生效；折价用当天收盘价（daily.close）计算",
    {"block_trade": ("ts_code", "trade_date", "price", "amount"),
     "daily": ("ts_code", "trade_date", "close")},
    features=("e13_block_deep_20",),
    events=(_ev("E13_deep_multi", "e13_events", -1, (5, 10, 20), 10,
                module="events_market", source="base"),)))

_add(Card(
    "E14", "筹码与成本线", "止盈和低吸", 0,
    "获利盘比例、价格相对平均成本的偏离、离成本密集区的距离，可能构成支撑也可能构成压力，事先不设方向",
    "cyq_perf 由 Tushare 盘后计算、次日才可得：滞后 1 个交易日；方向为 0 的特征，衰减监控用 2020–2021 淘汰窗口"
    "冻结的方向（D-C7-2）",
    {"cyq_perf": ("ts_code", "trade_date", "winner_rate", "weight_avg", "cost_15pct", "cost_50pct",
                  "cost_85pct")},
    features=("e14_winner_rate", "e14_cost_dev", "e14_dense_dist")))

_add(Card(
    "E4", "盘中资金反应", "买卖点，以及对 E1、E2 的确认", 0,
    "单位成交量的价格冲击、尾盘 30 分钟强弱、偏离 VWAP 的程度、收盘集合竞价方向，刻画日内资金的主动程度；"
    "卡片用于确认 E1、E2 的信号，没有给出独立方向，事先设为 0",
    "（预定）第 t 天的 5 分钟线在 t 日收盘后完整，t 日决策可用；只用 t 及以前的 bars",
    {"5 分钟线（R2 回补）": ("ts_code", "trade_time", "open", "high", "low", "close", "vol", "amount")},
    features=("e4_price_impact", "e4_tail_strength", "e4_vwap_dev", "e4_close_auction"),
    status="definition_only",
    note="只写定义（vinf/alpha/defs_intraday.py），不登记；等 R2 回补完成且质检通过"))

_add(Card(
    "E5", "试探性拉升", "检验“试盘”说法是否有统计意义", 0,
    "正式拉升前几天出现小幅放量的盘中拉升（日内高点比开盘高 ≥ 4%，收盘回落），之后跟着一次正式拉升；"
    "检验这种说法是否有统计意义，方向事先设为 0",
    "（预定）t 日收盘后判断（close_t）；成交量对比只用此前 5 天",
    {"5 分钟线（R2 回补）": ("ts_code", "trade_time", "open", "high", "close", "vol"),
     "daily": ("ts_code", "trade_date", "open", "high", "close", "vol")},
    features=("e5_probe_flag",),
    status="definition_only",
    note="只写定义（vinf/alpha/defs_intraday.py），不登记；检验口径（试盘之后“正式拉升”的条件概率）等登记时由审查方写定"))

_add(Card(
    "E15", "公告和新闻事件", "负面事件回避；正面事件待定", -1,
    "负面：诉讼、处罚、立案、337 调查、减持计划 → 回避；正面：中标、大额订单。按申诉、立案、裁决分阶段",
    "（待定）需要先做公告和新闻的事件分类",
    {"news.db / cninfo": ()},
    status="deferred",
    note="暂缓：要先做事件分类（审查方 2026-10-11）"))

def check_consistency(registry):
    """登记了的卡：特征都在 registry 里、方向与卡片一致；事件方向只能是 ±1；定义了生成函数。
    先 import vinf.alpha 下全部 features_* 模块（特征在 import 时登记）。"""
    import importlib
    import pkgutil
    import vinf.alpha as pkg
    for m in sorted(x.name for x in pkgutil.iter_modules(pkg.__path__) if x.name.startswith("features_")):
        importlib.import_module(f"vinf.alpha.{m}")
    problems = []
    for c in CARDS.values():
        if c.status != "registered":
            if c.features and any(f in registry for f in c.features):
                problems.append(f"{c.id} 状态 {c.status}，但特征已登记")
            if c.status == "definition_only":
                from . import defs_intraday
                for f in c.features:
                    if not hasattr(defs_intraday, f):
                        problems.append(f"{c.id}：定义 {f} 不存在")
            continue
        for f in c.features:
            if f not in registry:
                problems.append(f"{c.id}：特征 {f} 未登记")
            elif registry[f].sign_prior != _feature_sign(c, f):
                problems.append(f"{c.id}：特征 {f} 方向 {registry[f].sign_prior} 与卡片不一致")
        for e in c.events:
            if e.sign_prior not in (1, -1):
                problems.append(f"{c.id}：事件 {e.name} 方向必须是 ±1")
            if not hasattr(importlib.import_module(f"vinf.alpha.{e.module}"), e.builder):
                problems.append(f"{c.id}：事件 {e.name} 的生成函数 {e.builder} 不存在")
    return problems


def _feature_sign(card, name):
    return card.extra.get("feature_signs", {}).get(name, card.sign_prior)


def build_events(card_id, event_name, src, **extra):
    """按卡片定义生成事件表。src：事件定义的 source 为 pit 时传 PITGrids，为 base 时传 base。"""
    import importlib
    e = next(x for x in CARDS[card_id].events if x.name == event_name)
    fn = getattr(importlib.import_module(f"vinf.alpha.{e.module}"), e.builder)
    return fn(src, **dict(e.kwargs), **extra)


def export_markdown():
    rows = ["| 卡 | 名称 | 状态 | 用途 | 事先方向 | 特征 | 事件定义 | 试验次数 | 依赖的表 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    sgn = {1: "+", -1: "−", 0: "0"}
    for c in sorted(CARDS.values(), key=lambda x: int(x.id[1:])):
        ev = "；".join(f"{e.name}（{sgn[e.sign_prior]}，h={e.primary_h}）" for e in c.events) or "—"
        rows.append(f"| {c.id} | {c.title} | {c.status} | {c.use} | {sgn[c.sign_prior]} | "
                    f"{', '.join(c.features) or '—'} | {ev} | "
                    f"{c.n_trials if c.status == 'registered' else '—（未登记）'} | {', '.join(c.tables)} |")
    return "\n".join(rows)
