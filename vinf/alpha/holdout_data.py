# -*- coding: utf-8 -*-
"""封存段检验的本机数据路径（D-SO2-9）：股票范围与设计期快照一致、特征逐个转成排名后释放、峰值内存实测。

- 股票范围：本机 research_engine.load_base 读入全部非北交所股票（含创业板、科创板，约 5,558 只）；设计期快照只含
  “窗口内有过成交的主板股票（含已退市）”（snapshot_export.universe_mask，导出端的规则）。截面算子（rank 等）的结果依赖
  股票范围，所以在 load_base + augment_base 之后、PIT 扩展网格与特征之前，按导出端同一个函数过滤股票（restrict_universe），
  与快照的构造顺序相同（快照的原始表也只含范围内的股票）。窗口 = 本次读入的 [20200102, 终点]。
- 特征：逐个计算 → 乘方向 → 截面排名（model.cs_rank）→ 写进预分配的 float32 张量 → 立即释放原始数组
  （stream_tensor）。结果与 combo.build_tensor 逐元素相同：build_tensor 存的本来就是 float32 的排名；
  原始特征先转 float32 再排名会把 float64 下不同的值并成并列、改变排名，所以不那样做。
- 峰值内存：peak_gb()（Linux 用 getrusage，Windows 用 GetProcessMemoryInfo 的 PeakWorkingSetSize）。
"""
import gc
import os
import sys

import numpy as np

DATA_FROM = "20200102"


def peak_gb():
    """进程的峰值常驻内存（GB）。取不到时返回 NaN。"""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 / 1024 if sys.platform != "darwin" else r / 1024 ** 3
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 1024 ** 3
    except Exception:  # noqa: BLE001  取不到峰值不影响计算
        pass
    return float("nan")


def restrict_universe(base):
    """按设计期快照导出端的规则（snapshot_export.universe_mask：主板、窗口内有过成交、含已退市）过滤股票。
    所有 (T, N) 网格与长度 N 的数组按列截取；codes、N、dividends（列号重排）、dl_map 同步更新。
    遇到形状认不出的键直接报错（不静默放过）。返回新的 base 与保留的列号。"""
    from vinf.data.snapshot_export import universe_mask
    T, N = int(base["T"]), int(base["N"])
    keep = np.flatnonzero(universe_mask(base))
    if not len(keep):
        raise RuntimeError("按快照规则过滤后没有股票")
    pos = {int(j): n for n, j in enumerate(keep)}
    codes = np.asarray(base["codes"]).astype(str)
    out = {}
    for k, v in base.items():
        if k in ("T", "dates"):
            out[k] = v
        elif k == "N":
            out[k] = len(keep)
        elif k == "codes":
            out[k] = codes[keep] if isinstance(v, np.ndarray) else [str(c) for c in codes[keep]]
        elif k == "dividends":
            out[k] = sorted(((pos[int(j)],) + tuple(x[1:]) for x in v for j in (x[0],) if int(j) in pos),
                            key=lambda x: (x[1], x[0]))
        elif k == "dl_map":
            kept = set(codes[keep])
            out[k] = {c: d for c, d in v.items() if str(c) in kept}
        elif isinstance(v, np.ndarray) and v.ndim == 2 and v.shape == (T, N):
            out[k] = np.ascontiguousarray(v[:, keep])
        elif isinstance(v, np.ndarray) and v.ndim == 1 and v.shape == (N,):
            out[k] = v[keep]
        else:
            raise RuntimeError(f"restrict_universe：认不出键 {k!r} 的形状，停下")
    return out, keep


def load_local(family, end, start=DATA_FROM):
    """本机库：research_engine.load_base + engine2.augment_base → restrict_universe → PIT 扩展网格。
    end ≤ 20231229 时不经过封存段守卫（核对脚本用）；end = 20251231 时由 load_base 与 PITGrids 各调用一次
    check_holdout_access（封存段检验用）。"""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.join(root, "scripts") not in sys.path:
        sys.path.insert(0, os.path.join(root, "scripts"))
    from research_engine import load_base
    from research_run import add_pit_grids
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        raw = augment_base(load_base(con, start=start, end=end, family=family), con)
        n_raw = int(raw["N"])
        base, _ = restrict_universe(raw)
        del raw
        gc.collect()
        add_pit_grids(base, con, family)
    finally:
        con.close()
    base["_n_before_universe"] = n_raw
    return base


def strip_meta(base):
    """去掉本模块加的诊断键（以 _ 开头），返回诊断信息。"""
    return {k: base.pop(k) for k in [k for k in base if str(k).startswith("_")]}


def compute_feature(base, f):
    """SPEC 里的一个特征（方向已乘入），原样返回计算结果（不改 dtype）。"""
    from . import registry as R
    from . import library as L
    g = (R.get(f["source"]) if f["kind"] == "main" else L.LIB_REGISTRY[f["source"]]).compute(base)
    return f["direction"] * g


def stream_tensor(base, spec, U, progress=None):
    """逐个特征：计算 → 截面排名 → 写进 float32 张量 → 释放原始数组。与 combo.build_tensor(feats, U) 逐元素相同。
    返回 (X, 类别列表)。"""
    from .model import cs_rank
    feats = spec["features"]
    T, N = U.shape
    X = np.empty((T, N, len(feats)), np.float32)
    cats = []
    for k, f in enumerate(feats):
        g = compute_feature(base, f)
        X[:, :, k] = np.nan_to_num(cs_rank(g, U), nan=0.0)
        cats.append(f["category"])
        del g
        gc.collect()
        if progress:
            progress(k, f["name"])
    return X, cats
