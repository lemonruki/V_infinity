# -*- coding: utf-8 -*-
"""因子库（SO-20261012-02 第一阶段）：Alpha101、Alpha191（国泰君安）、Alpha158（Qlib）的公式，登记成特征。

- 登记表与主登记表分开：LIB_REGISTRY（同一个 Feature 类，同样过输入白名单 check_inputs 和截断一致性测试），
  不进 registry.REGISTRY——主登记表的 58 个特征、FEATURE_REGISTRY.md 与 W2 的冻结清单不受影响；
- LIB_CATALOG 记每条公式的结论：ok（可计算，进 LIB_REGISTRY）/ 数据缺（快照里没有输入，写明缺什么）/
  重复（与现有 58 个特征或库内更早登记的公式相同，写明与谁重复）；只有 ok 的进库内 W2（第四阶段，每个 1 次试验）；
- 字段（get_fields）：open = ohfq，close = chfq（后复权）；high / low = 原价最高 / 最低 × 当日复权因子（chfq / raw_close）；
  volume = raw_vol × 100（股）；vwap = amount / volume × 复权因子；returns = close / delay(close) − 1；
  amount（元）；cap = total_mv（万元）。原价最高 / 最低价、成交量都是 daily 表 trade_date = t 的值（close_t）；
- sign_prior：Alpha101 / Alpha191 按文献原式的方向记 +1（原文把公式本身当作看多信号）；Alpha158 是特征集合，
  文献没有方向，记 0。不是检验结论。

公式原文：Kakushadze (2016) "101 Formulaic Alphas"；国泰君安《基于短周期价量特征的多因子选股体系》（2017，191 个因子）；
Qlib Alpha158（qlib/contrib/data/handler.py 与 loader.py 的 Alpha158DL）。
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..registry import Feature, check_inputs, CATEGORIES

ORIGINS = ("alpha101", "alpha191", "alpha158")
STATUSES = ("ok", "数据缺", "重复")

# 字段 → 需要的输入网格（都在 registry.ALLOWED_INPUTS 里）
FIELD_SOURCES = {
    "open": ("ohfq",),
    "close": ("chfq",),
    "high": ("raw_high", "raw_close", "chfq"),
    "low": ("raw_low", "raw_close", "chfq"),
    "volume": ("raw_vol",),
    "vwap": ("amount", "raw_vol", "raw_close", "chfq"),
    "returns": ("chfq",),
    "amount": ("amount",),
    "cap": ("total_mv",),
}


class Fields:
    """把 Feature.compute 传进来的白名单视图包成字段（按需计算、缓存）。"""

    def __init__(self, view):
        self._v = view
        self._c = {}

    def _g(self, k):
        return np.asarray(self._v[k], dtype=float)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._c:
            self._c[name] = self._make(name)
        return self._c[name]

    def _adj(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            rc = self._g("raw_close")
            return np.where(rc > 0, self._g("chfq") / np.where(rc > 0, rc, 1.0), np.nan)

    def _make(self, name):
        from . import ops
        if name == "open":
            return self._g("ohfq")
        if name == "close":
            return self._g("chfq")
        if name == "high":
            return self._g("raw_high") * self._adj()
        if name == "low":
            return self._g("raw_low") * self._adj()
        if name == "volume":
            v = self._g("raw_vol") * 100.0
            return np.where(v > 0, v, np.nan)
        if name == "vwap":
            v = self._g("raw_vol") * 100.0
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(v > 0, self._g("amount") / np.where(v > 0, v, 1.0), np.nan) * self._adj()
        if name == "returns":
            c = self._g("chfq")
            return c / ops.delay(c, 1) - 1.0
        if name == "amount":
            return self._g("amount")
        if name == "cap":
            return self._g("total_mv")
        raise AttributeError(f"未知字段 {name}")


def sources_of(fields):
    out = []
    for f in fields:
        if f not in FIELD_SOURCES:
            raise ValueError(f"未知字段 {f}（可用：{sorted(FIELD_SOURCES)}）")
        for s in FIELD_SOURCES[f]:
            if s not in out:
                out.append(s)
    return tuple(out)


@dataclass(frozen=True)
class LibEntry:
    name: str                      # a101_001 / a191_001 / a158_KMID 等
    origin: str                    # alpha101 / alpha191 / alpha158
    formula: str                   # 原文公式（便于核对）
    status: str                    # ok / 数据缺 / 重复
    note: str = ""                 # 数据缺：缺什么；重复：与谁重复；ok：实现上的说明（可空）
    fields: Tuple[str, ...] = ()
    lookback: int = 0
    sign_prior: int = 0
    category: str = "price_volume"
    dup_of: Optional[str] = None


LIB_CATALOG: List[LibEntry] = []
LIB_REGISTRY: Dict[str, Feature] = {}


def lib(name, origin, formula, fields, lookback, *, sign_prior=None, category="price_volume", note=""):
    """装饰器：登记一条可计算的库公式（status = ok）。fn(F) 收到 Fields，返回 (T, N) 数组。"""
    if origin not in ORIGINS:
        raise ValueError(f"未知来源 {origin}")
    if category not in CATEGORIES:
        raise ValueError(f"未知类别 {category}")
    sp = (0 if origin == "alpha158" else 1) if sign_prior is None else int(sign_prior)
    src = sources_of(fields)
    check_inputs(name, src)

    def deco(fn):
        _add(LibEntry(name, origin, formula, "ok", note, tuple(fields), int(lookback), sp, category))
        rationale = f"{origin} 原式：{formula}" + (f"（{note}）" if note else "")
        LIB_REGISTRY[name] = Feature(name, category, rationale, src, int(lookback),
                                     lambda view, _fn=fn: _fn(Fields(view)), sp, version="lib1")
        return fn
    return deco


def missing(name, origin, formula, why):
    """登记一条快照缺输入、不能计算的公式（status = 数据缺）。"""
    _add(LibEntry(name, origin, formula, "数据缺", why))


def duplicate(name, origin, formula, dup_of, why=""):
    """登记一条与现有特征或库内更早公式重复的公式（status = 重复），不计算、不占试验。"""
    _add(LibEntry(name, origin, formula, "重复", why or f"与 {dup_of} 相同", dup_of=dup_of))


def mark_duplicate(name, dup_of, why):
    """整合时发现的重复：把已登记为 ok 的公式改记为“重复”（移出 LIB_REGISTRY，公式原文保留）。
    dup_of 必须是更早登记、仍为 ok 的库公式或主登记表的特征。"""
    i = next(k for k, x in enumerate(LIB_CATALOG) if x.name == name)
    e = LIB_CATALOG[i]
    if e.status != "ok":
        raise ValueError(f"{name} 不是 ok，不能改记重复")
    if dup_of in LIB_REGISTRY and list(LIB_REGISTRY).index(dup_of) > list(LIB_REGISTRY).index(name):
        raise ValueError(f"{name} 只能记为更早登记的 {dup_of} 的重复")
    LIB_CATALOG[i] = LibEntry(e.name, e.origin, e.formula, "重复", why, e.fields, e.lookback, e.sign_prior,
                              e.category, dup_of=dup_of)
    del LIB_REGISTRY[name]


def _add(e):
    if e.origin not in ORIGINS or e.status not in STATUSES:
        raise ValueError(f"{e.name}：来源或状态不合法")
    if any(x.name == e.name for x in LIB_CATALOG):
        raise ValueError(f"库公式重名：{e.name}")
    LIB_CATALOG.append(e)


KBAR = ("KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2")
PRICE = ("OPEN0", "HIGH0", "LOW0", "VWAP0")


def source_of(e):
    """每条公式的出处（文献或 Qlib 源码的位置）。公式按对原文的记忆实现，Zcode 用本机的 alpha101 / 158 / 191 结果交叉核对。"""
    if e.origin == "alpha101":
        return (f"Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott 2016(84): 72–81; arXiv:1601.00991, "
                f"Appendix A, Alpha#{int(e.name[5:])}")
    if e.origin == "alpha191":
        return f"国泰君安证券（2017）《基于短周期价量特征的多因子选股体系》，附录因子定义，Alpha{int(e.name[5:]):03d}"
    op = e.name[5:]
    if op in KBAR:
        part = "kbar"
    elif op in PRICE:
        part = "price（windows = [0]）"
    else:
        part = "rolling：" + op.rstrip("0123456789") + "（windows = [5, 10, 20, 30, 60]）"
    return f"Qlib qlib/contrib/data/loader.py，Alpha158DL.get_feature_config，{part}"


def load_all():
    """import 三个库模块（顺序固定：alpha101、alpha191、alpha158），返回 LIB_CATALOG。"""
    from . import alpha101, alpha191, alpha158  # noqa: F401
    return LIB_CATALOG


def summary():
    """{来源: {状态: 条数}}。"""
    out = {}
    for e in LIB_CATALOG:
        out.setdefault(e.origin, {s: 0 for s in STATUSES})[e.status] += 1
    return out
