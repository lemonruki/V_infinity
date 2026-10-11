# -*- coding: utf-8 -*-
"""策略接口（ZCODE_BRIEF_BT §一）：一个策略 = 一个配置对象。

新策略只写"选什么、怎么买、怎么卖"，其余全部复用引擎。
A1016 是第一个接入的策略（exclude ST、E0、滚动 H=7 n=1、30 万剔科创）。
"""
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    """策略配置——参数一改就是新版本（版本号自动由内容哈希生成）。"""
    name: str
    version_params: dict = field(default_factory=dict)  # 影响版本号的参数

    # 股票池过滤
    st_policy: str = "exclude"           # include | exclude
    exclude_star: bool = False           # 30 万账户默认 True
    min_amount_yi: float = 0.0           # 最低流动性（亿元）

    # 信号函数：signal(date, data) → pd.Series[code→score]（高=好）
    signal_fn: Optional[Callable] = None

    # 买入方式
    buy_method: str = "open"             # open | auction | intraday_trigger

    # 卖出规则
    exit_rule: str = "E0"                # E0 | E1 | E2 | E3 | custom
    hold_nights: int = 7                 # E0 持有 H 晚

    # 仓位分配
    sizing: str = "equal"                # equal | score_weighted | strongest_only
    n_buy: int = 1                       # 每天买 n 只
    max_concurrent: int = 10             # 同时持股上限

    # 市场状态开关：允许开新仓的 Regime5 状态列表（None=全部允许）
    regime_filter: Optional[list] = None # e.g. ["Strong","Recovery","Range"]

    @property
    def version(self) -> str:
        """内容哈希版本号。"""
        import hashlib, json
        content = json.dumps({
            "name": self.name, **self.version_params,
            "st_policy": self.st_policy, "exclude_star": self.exclude_star,
            "exit_rule": self.exit_rule, "hold_nights": self.hold_nights,
            "sizing": self.sizing, "n_buy": self.n_buy,
            "regime_filter": self.regime_filter},
            sort_keys=True, ensure_ascii=False)
        return f"{self.name}@{hashlib.sha256(content.encode()).hexdigest()[:8]}"


# ---- 预注册策略 ----

def a1016_signal(date, data):
    """A1016 信号：从 relay 重建因子库取当日截面 → a1016_port composite 打分。
    data: dict with 'score_grid' (T,N) + 'dates' + 'codes'（由引擎提供）。"""
    dates = data["dates"]
    if date not in dates:
        return pd.Series(dtype=float)
    t = dates.index(date)
    score = data["score_grid"][t]
    codes = data["codes"]
    ok = np.isfinite(score)
    return pd.Series(score[ok], index=[str(codes[i]) for i in np.flatnonzero(ok)])


A1016_V1 = StrategyConfig(
    name="A1016",
    version_params={"factor": "relay_rebuilt_v1", "st": "exclude", "exit": "E0"},
    st_policy="exclude",
    exit_rule="E0",
    hold_nights=7,
    sizing="equal",
    n_buy=1,
    signal_fn=a1016_signal,
)

# 30 万账户变体（剔科创板）
A1016_V1_300K = StrategyConfig(
    name="A1016",
    version_params={"factor": "relay_rebuilt_v1", "st": "exclude", "exit": "E0",
                     "exSTAR": True},
    st_policy="exclude",
    exclude_star=True,
    exit_rule="E0",
    hold_nights=7,
    sizing="equal",
    n_buy=1,
    signal_fn=a1016_signal,
)

STRATEGIES = {
    "A1016@v1": A1016_V1,
    "A1016@v1_300k": A1016_V1_300K,
}


def get_strategy(name_ver: str) -> StrategyConfig:
    # 先精确匹配 key
    if name_ver in STRATEGIES:
        return STRATEGIES[name_ver]
    if "@" in name_ver:
        name, ver = name_ver.split("@", 1)
        for v in STRATEGIES.values():
            if v.name == name and ver in v.version:
                return v
    for k, v in STRATEGIES.items():
        if k.startswith(name_ver) or name_ver in k or v.name == name_ver:
            return v
    raise KeyError(f"策略 {name_ver} 未注册；可用：{list(STRATEGIES)}")
