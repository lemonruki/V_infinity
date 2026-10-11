# -*- coding: utf-8 -*-
"""vinf.strategies — L5 信号与算法注册。

每个策略 = 配置 + 信号函数。信号只输出逐日候选名单与得分，不管仓位与净值。
"""
from .registry import register, get_signal, list_signals, SignalContext, SignalResult

__all__ = ["register", "get_signal", "list_signals", "SignalContext", "SignalResult"]
