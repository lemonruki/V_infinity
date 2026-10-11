# -*- coding: utf-8 -*-
"""L5 策略注册表。"""
from dataclasses import dataclass, field
from typing import Callable, Optional
import pandas as pd

REGISTRY = {}


@dataclass
class SignalContext:
    """信号函数的输入（由 L0/L2 提供）。"""
    date: str                                    # YYYYMMDD
    prices: dict = None                          # field→(T,N) 网格（含 vol/amount 归一后）
    factor_grid: Optional[pd.DataFrame] = None   # bare→score（因子库输出）
    conn: object = None                          # relay 只读连接（按需查小表）
    codes: list = None                           # 当日股票池


@dataclass
class SignalResult:
    """信号函数的输出。"""
    candidates: pd.Series                        # bare→score（降序=好）
    direction: int = 1                           # 1=高好，-1=低好
    metadata: dict = field(default_factory=dict)


def register(name: str, *, direction: int = 1):
    """装饰器：注册信号函数。direction 标注因子方向（用于聚簇方向统一）。"""
    def deco(fn):
        REGISTRY[name] = dict(fn=fn, direction=direction)
        return fn
    return deco


def get_signal(name: str) -> Callable:
    return REGISTRY[name]["fn"]


def list_signals():
    return {k: dict(direction=v["direction"]) for k, v in REGISTRY.items()}
