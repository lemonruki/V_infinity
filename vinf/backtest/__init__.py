# -*- coding: utf-8 -*-
"""vinf.backtest — L4 回测引擎。

双模式：分仓（A5 类）与定期调仓（REB 类）。执行规则与 runner execute_fwd 一致。
"""
from .engine import CostSpec, StaggeredPortfolio, RebalancePortfolio

__all__ = ["CostSpec", "StaggeredPortfolio", "RebalancePortfolio"]
