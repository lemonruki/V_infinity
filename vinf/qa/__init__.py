# -*- coding: utf-8 -*-
"""vinf.qa — L1 数据质检。只读、可按日运行、输出 JSON 报告。"""
from .checks import run_daily, run_all

__all__ = ["run_daily", "run_all"]
