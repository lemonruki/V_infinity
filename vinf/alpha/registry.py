# -*- coding: utf-8 -*-
"""W1 特征登记表。

每个特征 = 元数据 + 计算函数 fn(base) -> (T, N) float 数组。
fn 只能读取 base 里的网格；第 t 行只能用到第 t 行及以前的数据（截断一致性测试强制）。
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

CATEGORIES = ("price_volume", "intraday", "flow_chips", "event",
              "fundamental", "regime", "a1016")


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
        missing = [k for k in self.sources if k not in base]
        if missing:
            raise KeyError(f"特征 {self.name} 缺少网格 {missing}")
        out = np.array(self.fn(base), dtype=float, copy=True)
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
    for f in REGISTRY.values():
        sp = {1: "+", -1: "−", 0: "未知"}[f.sign_prior]
        rows.append(f"| {f.name} | {f.category} | {f.rationale} | {sp} | "
                    f"{', '.join(f.sources)} | {f.lookback} | {f.version} |")
    return "\n".join(rows)
