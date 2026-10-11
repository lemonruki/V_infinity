# -*- coding: utf-8 -*-
"""V∞ Alpha 工厂 v0（ALPHA_FACTORY_PLAN_20261011；审查方在云端编写，交 Zcode 接入）。

模块：
- registry   W1 特征登记（元数据 + 计算函数）
- features_basic  首批特征（只依赖 load_base + augment_base 的网格）
- truncation W1 截断一致性测试（防未来函数的硬门槛）
- evaluate   W2 统一检验流水线（只淘汰，不挑选）
- model      W3 组合模型（等权 → 岭回归 → 可选 LightGBM；滚动训练 + 清洗/隔离）
- overfit    PBO（CSCV）与 deflated Sharpe
- monitor    W5 衰减监控
- trials     试验登记（接 vinf.research.protocol）

约定：所有网格都是 (T, N) 的 numpy 数组，行 = base["dates"]，列 = base["codes"]。
第 t 行的特征只允许用到第 t 天收盘为止的信息。
"""
__version__ = "0.1.0"
