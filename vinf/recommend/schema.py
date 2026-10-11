# -*- coding: utf-8 -*-
"""推荐 / 持仓 / 个股诊断的输出数据结构（SYSTEM_SPEC_V1 §3.3/3.3b + REVIEW_037 #7/#13）。
全部字段由数据生成（to_dict 可直接 JSON 化入库/入账本）；语言模型只负责成文。

系统边界（R037 #13）：**只做多现货**，不融资融券；做 T 仅限底仓。
每日新推荐默认最多 **3 只**（MAX_RECOMMENDATIONS_DEFAULT，参数——回测中与 1 只、
5 只比较；R037 #7）。"""
from dataclasses import dataclass, field, asdict
from typing import Optional

MAX_RECOMMENDATIONS_DEFAULT = 3          # R037 #7：默认每日新推荐 ≤3（参数，与 1/5 比较）


@dataclass
class Reason:
    """推荐理由（SPEC 3.3：由数据生成）。"""
    factor_contribs: dict = field(default_factory=dict)   # {因子名: 得分/排名/贡献}
    announcements: list = field(default_factory=list)     # [{date, type, title}]
    news: list = field(default_factory=list)              # 新闻模块上线前为空
    theme: dict = field(default_factory=dict)             # {题材, 地位, 涨停数...}
    regime: str = ""                                      # 当前市场状态


@dataclass
class BuyPlan:
    method: str = "open"            # auction(竞价)/open(开盘)/intraday(盘中触发)
    trigger_range: Optional[list] = None   # 盘中触发价区间 [lo, hi]
    stop_loss: float = 0.0          # 止损价（绝对价；0=未设——SPEC 3.4 要求必有，诊断时给建议值）
    stop_rule: str = ""             # 止损/失效规则文字（如 "跌破突破价-3%"）
    target: Optional[float] = None  # 目标价（或用 take_profit_rule）
    take_profit_rule: str = ""
    max_hold_days: int = 10         # 计划持有期上限（时间止损）
    size_mode: str = "equal"        # equal / score_weighted / strongest_only
    size_hint: float = 0.0          # 建议仓位占比（0-1；无单股上限，仅供执行参考）


@dataclass
class Recommendation:
    code: str
    name: str
    theme: str
    regime: str
    buy: BuyPlan
    reason: Reason
    risks: list = field(default_factory=list)
    asof: str = ""                  # 数据截止日 YYYYMMDD

    def to_dict(self):
        return asdict(self)


@dataclass
class HoldingRecord:
    """用户持仓文件（一行一股）：code, cost, shares, buy_date。"""
    code: str
    cost: float
    shares: int
    buy_date: str                                   # YYYYMMDD（T+1 判定用）


@dataclass
class SellAdvice:
    code: str
    action: str                 # sell / reduce / hold
    reason: str
    t1_ok: bool                 # False=当日买入不可卖（T+1）
    trigger: Optional[float] = None
    asof: str = ""


@dataclass
class DiagnosisReport:
    """个股诊断固定格式（SPEC 3.3b）。news_* 字段在新闻模块上线前为空。"""
    code: str
    name: str
    asof: str                                        # 数据日期
    basic: dict = field(default_factory=dict)       # 行业/题材/市值/上市天数/是否ST
    price_volume: dict = field(default_factory=dict)  # 走势/相对强弱/关键价位/换手/资金流
    factors: dict = field(default_factory=dict)     # 各已验证因子得分与排名；候选池状态
    market_env: dict = field(default_factory=dict)  # 市场状态/情绪阶段/题材热度与地位
    events: dict = field(default_factory=dict)      # 近期公告
    news: dict = field(default_factory=dict)        # 近期新闻及情绪（占位）
    risks: list = field(default_factory=list)       # 风险提示
    conclusion: dict = field(default_factory=dict)  # action/买点/止损/目标/持有期/原因/等待条件

    def to_dict(self):
        return asdict(self)
