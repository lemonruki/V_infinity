# -*- coding: utf-8 -*-
"""vinf_factors.alpha —— A 股因子公式库。

族：alpha101（WorldQuant 101）、alpha191（国泰君安）、alpha158（qlib）、
style（Barra CNE5 近似）、legacy22（gpt279 factor_daily 复算）。

约定见 README（停牌/上市不足/ST/北交所排除/禁未来函数）。
"""
from collections import OrderedDict

FAMILIES = OrderedDict()   # family -> OrderedDict(name -> callable)
META = {}                  # (family, name) -> dict(formula, fields, window, notes, status)


def register(family):
    def deco(fn):
        fam = FAMILIES.setdefault(family, OrderedDict())
        fam[fn.__name__] = fn
        META[(family, fn.__name__)] = dict(
            formula=getattr(fn, "formula", ""),
            fields=getattr(fn, "fields", ""),
            window=getattr(fn, "window", ""),
            notes=getattr(fn, "notes", ""),
            status=getattr(fn, "status", "implemented"),
        )
        return fn
    return deco


def compute_family(family, panel):
    """返回 OrderedDict(name -> (T,N) ndarray)。"""
    fam = FAMILIES[family]
    panel.activate()
    out = OrderedDict()
    for name, fn in fam.items():
        out[name] = np.asarray(fn(panel), float)
    return out


import numpy as np  # noqa: E402
from . import gridops as G  # noqa: E402,F401


def load_all():
    import importlib
    for mod in ("alpha158", "alpha101", "alpha191", "style", "legacy22"):
        try:
            importlib.import_module("." + mod, __package__)
        except ModuleNotFoundError:
            pass
