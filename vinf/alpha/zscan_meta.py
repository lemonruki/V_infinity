# -*- coding: utf-8 -*-
"""zscan_meta.py — G27/G13: 元因子注册(共识/分歧)。

G27 meta_consensus: 每票被多少IC>0因子排进自身top10%(冻结方向)。
   语义: 共识计数高 = 拥挤。三窗验证共识反转(低共识跑赢高共识14-30pp),
   所以方向为负(回避高共识) — 作为排雷/低配因子注册。
G13 meta_disagree: 每票在各因子rank截面上的标准差。
   语义: 高分歧 = 因子群对这只票看法撕裂 = 信息不确定。
   方向由三窗浓度实验自定(默认0=方向中立, 由conc/anti两面测)。

实现: compute()内部迭代全部库因子, 结果缓存挂base['_meta_rank_cache'],
同一base上两个元因子只算一遍子因子(键:id(base), 防跨窗口串数据)。
"""
import numpy as np
import pandas as pd

META_REGISTRY = {}


def register(name, inputs, sign, desc):
    def deco(fn):
        META_REGISTRY[name] = {"name": name, "inputs": tuple(inputs),
                               "sign": sign, "desc": desc, "compute": fn}
        return fn
    return deco


def _rank_pct(x):
    return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy() - 0.5


def _sub_ranks(base, frozen=None, ic_data=None):
    """计算并缓存全部IC>0库因子的rank矩阵。返回 (names, ranks dict)

    REVIEW_127: frozen和ic_data改为函数参数传入(原先读out/research/下的5个中间结果文件)。
    生成这些中间结果的脚本和命令:
      - zscan_frozen_signs.json: python scripts/zscan_lib_run.py --family zscan_v1 --stage w2
      - zscan_strata_frozen_signs.json: python scripts/zscan_lib_run.py --family zscan_v1 --stage w2 (strata部分)
      - zscan_lib_w2.jsonl: 同上 (因子IC输出)
      - zscan_strata_w2.jsonl: 同上
      - zscan_tech_w2.jsonl: python scripts/zscan_lib_run.py --family zscan_v1 --stage w2 (tech部分)
    """
    cache = base.get("_meta_rank_cache")
    key = id(base)
    if cache is not None and cache.get("_key") == key:
        return cache["names"], cache["ranks"]
    from vinf.alpha.library import LIB_REGISTRY
    from vinf.alpha.zscan_strata import STRATA_REGISTRY
    from vinf.alpha.zscan_technical import TECH_REGISTRY
    reg = {**LIB_REGISTRY, **STRATA_REGISTRY, **TECH_REGISTRY}
    if frozen is None:
        frozen = {}
    if ic_data is None:
        ic_data = {}
    names = [n for n, r in ic_data.items()
             if r.get("ic_mean", 0) > 0 and n in reg and r.get("status") != "error"]
    T, N = base["T"], base["N"]
    ranks = {}
    for i, n in enumerate(names):
        try:
            x = reg[n].compute(base).astype(np.float32)
            d = int(frozen.get(n, 1))
            ranks[n] = _rank_pct(np.where(np.isfinite(x), x * d, np.nan)).astype(np.float32)
            del x
        except Exception:
            continue
        if (i + 1) % 120 == 0:
            pass  # 逐步算, 不额外gc(调用方管)
    cache = {"_key": id(base), "names": sorted(ranks.keys()), "ranks": ranks}
    base["_meta_rank_cache"] = cache
    return cache["names"], ranks


@register("meta_consensus", ("_meta",), -1, "多因子共识计数(高=拥挤, 方向为负)")
def _consensus(base, frozen=None, ic_data=None):
    names, ranks = _sub_ranks(base, frozen=frozen, ic_data=ic_data)
    T, N = base["T"], base["N"]
    count = np.zeros((T, N), np.float32)
    covered = np.zeros((T, N), np.int16)
    for n in names:
        sc = ranks[n]
        m = np.isfinite(sc)
        # 每日top10%命中(仅当日有效票≥200才计)
        hit = np.zeros((T, N), bool)
        for t in range(T):
            row = sc[t]
            mm = m[t]
            if mm.sum() < 200:
                continue
            q90 = np.nanpercentile(row[mm], 90)
            hit[t] = mm & (row >= q90)
        count += hit
        covered += m
    # 覆盖太少的格无效
    out = np.where(covered >= max(10, len(names) // 10), count / np.maximum(covered, 1), np.nan)
    return out


@register("meta_disagree", ("_meta",), 0, "因子群分歧度(rank截面std, 高=争议票)")
def _disagree(base, frozen=None, ic_data=None):
    names, ranks = _sub_ranks(base, frozen=frozen, ic_data=ic_data)
    T, N = base["T"], base["N"]
    sum2 = np.zeros((T, N), np.float64)
    sum1 = np.zeros((T, N), np.float64)
    cnt = np.zeros((T, N), np.int16)
    for n in names:
        sc = ranks[n]
        m = np.isfinite(sc)
        sum1[m] += sc[m]
        sum2[m] += (sc[m].astype(np.float64)) ** 2
        cnt[m] += 1
    mean = np.where(cnt > 0, sum1 / np.maximum(cnt, 1), np.nan)
    var = np.where(cnt > 1, np.maximum(sum2 / np.maximum(cnt, 1) - mean ** 2, 0), np.nan)
    return np.sqrt(var)
