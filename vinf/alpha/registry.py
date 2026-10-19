# -*- coding: utf-8 -*-
"""W1 特征登记表。

每个特征 = 元数据 + 计算函数 fn(base) -> (T, N) float 数组。
fn 只能读取 base 里的网格；第 t 行只能用到第 t 行及以前的数据（截断一致性测试强制）。

输入白名单（C0b）：fn 能读的键只限 ALLOWED_INPUTS——point-in-time 的 (T, N) 网格，
截断测试会随 t 一起截断它们。dl_map（未来退市日）、dividends（未来除权事件）这类
不随截断变化的键里藏着未来信息，截断测试查不出来，所以：
- register 时 sources 必须 ⊆ ALLOWED_INPUTS，FORBIDDEN_INPUTS 里的键给出明确理由；
- Feature.compute 只把 sources 里声明的键（外加维度 T、N）传给 fn，
  fn 读未声明的键直接 KeyError。
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

CATEGORIES = ("price_volume", "intraday", "flow_chips", "event",
              "fundamental", "regime", "a1016")

# 特征允许读取的 base 键：point-in-time 的 (T, N) 网格（口径见 docs/SCHEMA.md 第三节）。
# 新增前先确认：第 t 行只含第 t 天收盘前可知的信息，且是首维 = T 的网格（截断测试会截断它）。
ALLOWED_INPUTS = frozenset({
    "chfq", "ohfq", "dn_h", "raw_open", "raw_close",       # 价格（后复权 / 未复权）
    "amount", "total_mv",                                  # 成交额（元）、总市值（万元）
    "traded", "delist",                                    # 当日有行情、退市状态（从退市日起置 True）
    "one_word_up", "one_word_dn", "limit_up_open", "open_le_dn",
    "close_lu", "close_ld",                                # 涨跌停状态
    "st", "s_prefix", "st_kind",                           # 当日历史名称判定的 ST / S 前缀
    # C3a：vinf/data/pit_grids.py 按 PIT 规则构造的扩展网格（口径见 docs/SCHEMA.md 第六节）
    "turnover_rate", "volume_ratio", "pe_ttm", "pb", "circ_mv",   # daily_basic，close_t
    "margin_rzye_lag",                                     # 融资余额，沪滞后 1 / 深滞后 2 个交易日
    "top10_ratio", "top10_ratio_chg",                      # 十大股东，公告日下一交易日起
    # C3b：融资买入额（滞后同 rzye）与资金流分档买卖额（close_t）
    "margin_rzmre_lag",
    "mf_buy_sm_amount", "mf_sell_sm_amount", "mf_buy_lg_amount", "mf_sell_lg_amount",
    "mf_buy_elg_amount", "mf_sell_elg_amount",
    # C3c：财报派生网格（公告日下一交易日起；更正从更正日起；只用公告时已知的历史季度）
    "fin_ni_yoy", "fin_rev_yoy", "fin_ni_sue", "fin_rev_sue",
    # C3d：盘中触及涨停（daily.high ≥ stk_limit.up_limit）、涨停封单金额（limit_list_d），close_t
    "touch_lu", "ll_fd_amount",
    # R1b（E6–E8）：信息面事件网格。只在公告日的下一个交易日（事件行）有值；解禁只汇总已公告的
    "ev_fcst_up", "ev_yoy_ann", "ev_insider_net", "unlock_ahead_ratio",
    # R1c（E1–E3）：未复权最高/最低价（close_t）；股东户数变化（公告日下一交易日起，延续）；
    # 龙虎榜机构 / 游资席位净买入（上榜日的下一个交易日落在事件行上）
    "raw_high", "raw_low", "holder_num_chg", "lhb_inst_net", "lhb_hot_net",
    # R1c2（E11–E14）：调研（滞后 5 个交易日）、回购预案与深度折价大宗交易（事件行）、筹码（滞后 1 个交易日）
    "surv_inst_n", "ev_repurchase_amt", "ev_block_deep_amt",
    "cyq_winner_rate_lag", "cyq_weight_avg_lag", "cyq_cost_15pct_lag", "cyq_cost_50pct_lag",
    "cyq_cost_85pct_lag",
    # SO-20261012-02（因子库）：daily.vol 成交量（手），close_t（与 raw_high / raw_low 同源；PITGrids.daily_vol）
    "raw_vol",
    # ZSCAN 批次3：龙虎榜 top_list 事件网格（zscan_batch3.attach_grids，family 必填、连库前过 S10 守卫；上榜日的下一个交易日落在事件行上）
    "bb_flag", "bb_net", "bb_sell_dom",
})

# 明确禁止的键及理由（报错时给出）。不在白名单里的键同样拒绝，这里只是给常见陷阱写清原因。
FORBIDDEN_INPUTS = {
    "dl_map": "{代码: 退市日}，含未来退市日，不随截断变化",
    "dividends": "除权事件列表，含未来除权，不随截断变化",
    "delist_date": "按股票的退市日，含未来信息",
    "list_date": "按股票的上市日，未上市时即可知其将上市（前视）",
    "dates": "日期序列不是特征输入；需要日历信息请另行登记 PIT 网格",
    "codes": "股票代码不是特征输入",
    "names": "股票名称不是特征输入（ST 判定用 st / st_kind）",
    "board": "按股票的一维数组，不是 (T, N) 网格（股票池过滤在 evaluate 里做）",
}

# 维度信息：总是随输入一起传给 fn（不算数据输入，不必写进 sources）
_DIM_KEYS = ("T", "N")


def check_inputs(name, sources):
    """sources 必须非空且全在 ALLOWED_INPUTS 里，否则 ValueError（列出违规键与理由）。"""
    if isinstance(sources, str):
        raise ValueError(f"特征 {name} 的 sources 应是键的序列，不是字符串 {sources!r}")
    if not sources:
        raise ValueError(f"特征 {name} 没有声明 sources")
    bad = [k for k in sources if k not in ALLOWED_INPUTS]
    if bad:
        why = "；".join(f"{k}: {FORBIDDEN_INPUTS.get(k, '不在输入白名单 ALLOWED_INPUTS 里')}"
                        for k in bad)
        raise ValueError(f"特征 {name} 的输入不允许：{why}")


@dataclass(frozen=True)
class Feature:
    name: str
    category: str
    rationale: str                 # 事先的经济学理由（一句话）
    sources: Tuple[str, ...]       # 用到的 base 键，例如 ("chfq",)
    lookback: int                  # 预热需要的交易日数
    fn: Callable = field(compare=False, repr=False)
    sign_prior: int = 0            # 事先预期方向：+1 / -1 / 0（未知）
    info_cutoff: str = "close_t"   # 信息截止点：close_t = 当天收盘
    version: str = "1"

    def compute(self, base) -> np.ndarray:
        check_inputs(self.name, self.sources)          # 绕过 register 直接构造的 Feature 也要过
        missing = [k for k in self.sources if k not in base]
        if missing:
            raise KeyError(f"特征 {self.name} 缺少网格 {missing}")
        view = {k: base[k] for k in (*_DIM_KEYS, *self.sources)}   # 只给声明过的白名单键
        out = np.array(self.fn(view), dtype=float, copy=True)
        T, N = base["T"], base["N"]
        if out.shape != (T, N):
            raise ValueError(f"特征 {self.name} 形状 {out.shape} ≠ {(T, N)}")
        out[~np.isfinite(out)] = np.nan
        return out


REGISTRY: Dict[str, Feature] = {}


def register(name, category, rationale, sources, lookback, sign_prior=0,
             version="1"):
    """装饰器：把计算函数登记成特征。重名直接报错（防止静默覆盖）。"""
    if category not in CATEGORIES:
        raise ValueError(f"未知类别 {category}")
    check_inputs(name, sources)

    def deco(fn):
        if name in REGISTRY:
            raise ValueError(f"特征重名：{name}")
        REGISTRY[name] = Feature(name, category, rationale, tuple(sources),
                                 int(lookback), fn, int(sign_prior),
                                 version=str(version))
        return fn
    return deco


def get(name) -> Feature:
    return REGISTRY[name]


def names(category=None) -> List[str]:
    return [k for k, f in REGISTRY.items()
            if category is None or f.category == category]


def export_markdown() -> str:
    """生成 FEATURE_REGISTRY.md 的表格部分。"""
    rows = ["| 名称 | 类别 | 事先理由 | 预期方向 | 数据 | 预热 | 版本 |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    from .sign_freeze import load_frozen_signs
    frozen = load_frozen_signs()
    for f in REGISTRY.values():
        sp = {1: "+", -1: "−", 0: "未知"}[f.sign_prior]
        if f.sign_prior == 0 and f.name in frozen:    # D-C7-2：淘汰窗口算一次、冻结的监控方向
            sp += "（冻结 " + ("+" if frozen[f.name]["sign"] > 0 else "−") + "）"
        rationale = f.rationale.replace("|", "\\|")      # 防止理由里的 | 拆坏表格
        rows.append(f"| {f.name} | {f.category} | {rationale} | {sp} | "
                    f"{', '.join(f.sources)} | {f.lookback} | {f.version} |")
    return "\n".join(rows)
