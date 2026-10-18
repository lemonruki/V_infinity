# -*- coding: utf-8 -*-
"""合成器（SO-20261018-01 三.1）与选股 / 排雷冲突矩阵（三.0）。配置：docs/COMBINER_CONFIG.json；规格草稿：
docs/SO-20261018-01/COMBINER_SPEC_DRAFT.md（标 pending 的项等审查方确认）。

四层：
- 排雷层：硬过滤，命中任意一个选中的排雷器就剔除；每个排雷器按自己的稳健比例（中心 K ÷ 主板评估池）切；
- 合成层：按 W2（2020–21）的截面相关分组（阈值事先定好，average linkage），组内等权、组间等权，不按表现分配权重；
- 持股层：前 K 名等权，K 是参数（报告 5、10、20、30）；E35–E37 的接口在这里，默认关闭；
- 仓位层：默认满仓；E38 防御层开关的接口在这里，默认关闭。
参数按补充十一的规则选（pick_param：平区间中心、朝衰减较慢一侧偏一档、不选峰值），只在 W2 上选。
全部是描述性统计：不登记试验；ZSCAN 名单在 2020–2025 全样本上挑出，结果是样本内。
"""
import json
import math
import os
import re
import warnings

import numpy as np

from . import benchmark as B
from . import eval_v2 as V
from . import evaluate as E

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "docs", "COMBINER_CONFIG.json")
EXCESS_PATH = os.path.join(ROOT, "docs", "zscan", "EXCESS_FLOORS.md")
SURVIVORS_PATH = os.path.join(ROOT, "docs", "zscan", "SURVIVORS_SPEC.md")
ROSTER_PATH = os.path.join(ROOT, "docs", "zscan", "MINE_ROSTER.md")
_NAME = r"[A-Za-z0-9_]+"


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------- 名单（从 docs 里解析，不手抄） ----------------

def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def parse_selectors(text=None):
    """EXCESS_FLOORS.md 主表：[(因子, H*)]，按表内顺序。"""
    text = _read(EXCESS_PATH) if text is None else text
    main = text.split("## 主表", 1)[1].split("\n## ", 1)[0]
    return [(m.group(1), int(m.group(2))) for m in re.finditer(rf"^\| ({_NAME}) \| H(\d+) \|", main, re.M)]


def parse_directions(text=None):
    """SURVIVORS_SPEC.md 各表的“方向”列：{因子: ±1}。"""
    text = _read(SURVIVORS_PATH) if text is None else text
    return {m.group(1): int(m.group(2)) for m in
            re.finditer(rf"^\| ({_NAME}) \| [^|]+ \| ([+-]1) \|", text, re.M)}


def parse_mines(text=None):
    """MINE_ROSTER.md v2 主列：[(因子, H, 中心 K, 占池比例)]（比例是小数）。后置表不用。"""
    text = _read(ROSTER_PATH) if text is None else text
    main = text.split("## 主列", 1)[1].split("\n## ", 1)[0]
    out = []
    for m in re.finditer(rf"^\| ({_NAME}) \| botK[\d-]+@H(\d+) \| (\d+) \| ([\d.]+)% \|", main, re.M):
        out.append((m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4)) / 100.0))
    return out


def feature(name):
    """在主登记表、因子库、ZSCAN 的两个独立登记表里找同名特征；找不到就报错（不猜）。"""
    from . import library as L
    from . import registry as R
    from . import zscan_batch3 as Z3
    from . import zscan_strata as ZS
    L.load_all()
    for reg in (L.LIB_REGISTRY, ZS.STRATA_REGISTRY, Z3.BATCH3_REGISTRY):
        if name in reg:
            return reg[name]
    try:
        return R.get(name)
    except Exception as ex:  # noqa: BLE001
        raise KeyError(f"仓库里没有特征 {name}（ZSCAN 名单要先移植并逐元素核对）") from ex


def factor_score(base, name, direction):
    return direction * np.asarray(feature(name).compute(base), float)


# ---------------- 截面工具 ----------------

def cs_pct(x, U):
    """逐日池内百分位排名（0..1，NaN 和池外为 NaN）。"""
    from .model import cs_rank
    return np.asarray(cs_rank(np.where(U, x, np.nan), U), float)


def bottom_mask(score, U, frac):
    """每天池内分数最低的 frac（向下取整，至少 1 只）。"""
    out = np.zeros(score.shape, bool)
    for t in range(score.shape[0]):
        idx = np.flatnonzero(U[t] & np.isfinite(score[t]))
        if len(idx):
            n = max(1, int(math.floor(len(idx) * frac)))
            out[t, idx[np.argsort(score[t, idx], kind="stable")[:n]]] = True
    return out


def topk(score, U, t, K, exclude=None):
    m = U[t] & np.isfinite(score[t])
    if exclude is not None:
        m &= ~exclude[t]
    idx = np.flatnonzero(m)
    return idx[np.argsort(-score[t, idx], kind="stable")[:K]]


# ---------------- 三.0 冲突矩阵 ----------------

def conflict_cell(base, score, H, mines, U, s0, s1, K=10):
    """一个选股（score，持有期 H）× 一个排雷器（mines：T×N 布尔）在 [s0, s1) 里的统计（不扣费，前向收益从 t+1 开盘起）：
    excluded_share：前 K 名中被剔除的比例；excluded_excess / kept_excess：前 K 名里被剔除 / 保留的股票的持有期超额（相对池等权）；
    refill_delta：剔除后用第 K+1 名起补足 K 只的组合超额 − 不剔除的组合超额（扣费，组合引擎）。"""
    H = int(H)
    fwd = E.forward_returns(base, H, seal_to=E.norm_dates(base["dates"])[s1 - 1])
    shares, ex_e, kp_e = [], [], []
    for t in range(s0, min(s1, base["T"] - 1), H):
        ok = U[t] & np.isfinite(fwd[t])
        top = topk(score, U, t, K)
        if not len(top) or not ok.any():
            continue
        mu = fwd[t, ok].mean()
        hit = mines[t, top]
        shares.append(hit.mean())
        e = fwd[t, top[hit]]
        k = fwd[t, top[~hit]]
        if np.isfinite(e).any():
            ex_e.append(np.nanmean(e) - mu)
        if np.isfinite(k).any():
            kp_e.append(np.nanmean(k) - mu)
    bench = B.benchmark_daily_open(base, U)
    filt = np.where(mines, np.nan, score)
    with_ = B.excess(V.portfolio_returns(base, filt, H, K, s0, s1), bench, s0, s1)["ann_excess"]
    without = B.excess(V.portfolio_returns(base, score, H, K, s0, s1), bench, s0, s1)["ann_excess"]
    return {"periods": len(shares), "excluded_share": float(np.mean(shares)) if shares else np.nan,
            "excluded_excess": float(np.mean(ex_e)) if ex_e else np.nan,
            "kept_excess": float(np.mean(kp_e)) if kp_e else np.nan,
            "ann_excess_with": with_, "ann_excess_without": without, "refill_delta": with_ - without}


def beneficial(cells):
    """三.0 的“有益”：每个窗口里被剔除股票的超额都低于保留股票，并且补足后组合的超额不下降。缺任何一个数 → False。"""
    for c in cells:
        vals = (c.get("excluded_excess"), c.get("kept_excess"), c.get("refill_delta"))
        if any(v is None or not np.isfinite(v) for v in vals):
            return False
        if not (c["excluded_excess"] < c["kept_excess"] and c["refill_delta"] >= 0):
            return False
    return True


# ---------------- 三.1 合成层 ----------------

def rank_corr(scores, U, s0, s1):
    """各因子在 [s0, s1) 上逐日截面 Spearman 相关的均值（池内、两两都有值的股票）。scores：{名字: T×N}。"""
    names = list(scores)
    R = {n: cs_pct(scores[n], U) for n in names}
    C = np.eye(len(names))
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x, y = R[names[a]][s0:s1], R[names[b]][s0:s1]
            vals = []
            for t in range(x.shape[0]):
                m = np.isfinite(x[t]) & np.isfinite(y[t])
                if m.sum() >= 10:
                    c = np.corrcoef(x[t, m], y[t, m])[0, 1]
                    if np.isfinite(c):
                        vals.append(c)
            C[a, b] = C[b, a] = float(np.mean(vals)) if vals else 0.0
    return names, C


def group_by_corr(names, C, threshold):
    """average linkage 层次聚类：两组之间的平均相关 ≥ threshold 就合并，直到没有可合并的。返回 [[名字…]…]（组内按原顺序）。"""
    groups = [[i] for i in range(len(names))]
    while True:
        best, pair = -np.inf, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                v = float(np.mean([C[i, j] for i in groups[a] for j in groups[b]]))
                if v > best:
                    best, pair = v, (a, b)
        if pair is None or best < threshold:
            break
        a, b = pair
        groups[a] = sorted(groups[a] + groups[b])
        del groups[b]
    return [[names[i] for i in g] for g in groups]


def composite(scores, groups, U):
    """组内等权、组间等权：先把每个因子转成池内百分位，组内平均，再组间平均（某组当天全缺就不参与当天的平均）。"""
    parts = []
    with warnings.catch_warnings():                       # 某只股票当天所有因子都缺：结果是 NaN，不是错误
        warnings.simplefilter("ignore", RuntimeWarning)
        for g in groups:
            st = np.stack([cs_pct(scores[n], U) for n in g])
            parts.append(np.nanmean(st, axis=0) if len(g) > 1 else st[0])
        out = np.nanmean(np.stack(parts), axis=0)
    return np.where(U, out, np.nan)


def mine_layer(base, U, mines):
    """排雷层：mines = [(因子, 方向, 占池比例)]；命中任意一个就剔除（T×N 布尔）。"""
    m = np.zeros((base["T"], base["N"]), bool)
    for name, direction, frac in mines:
        m |= bottom_mask(factor_score(base, name, direction), U, frac)
    return m


# ---------------- 持股层 / 仓位层的接口（E35–E38，补充十） ----------------

def check_hooks(hooks):
    on = [k for k, v in (hooks or {}).items() if not k.startswith("_") and v.get("enabled")]
    if on:
        raise NotImplementedError(f"{on} 的规格还没推送（候选卡片 E35–E38）：不能打开")
    return True


def holding_score(score, mines, hooks=None):
    """持股层的输入分数：排雷层剔除的记 NaN；E35–E37 的接口在这里（默认关闭）。"""
    check_hooks(hooks)
    return np.where(mines, np.nan, score) if mines is not None else np.array(score, float)


def exposure(T, hooks=None):
    """仓位层：默认满仓；E38 防御层开关的接口在这里（默认关闭）。"""
    check_hooks(hooks)
    return np.ones(T)


# ---------------- 参数选择规则（补充十一） ----------------

def pick_param(grid, metric, flat_frac=0.5):
    """平区间中心、朝衰减较慢一侧偏一档、不选峰值。grid：从小到大的参数值；metric：同长度的指标（越大越好，NaN 视为最差）。
    平区间 = 包含最大值、每档都 ≥ max(0, flat_frac × 最大值) 的最长连续档；没有正值 → None（不选）。
    中心：奇数档时是中间一档，朝衰减较慢的一侧偏一档；偶数档时中心落在两档之间，取靠慢的一侧的那档（没有慢侧取小的那档）。
    衰减较慢的一侧 = 平区间外一档指标较高的一侧
    （有一端是网格边界时，两侧的衰减没法比较，不偏）；偏一档后仍须在平区间内。返回 (参数值, 说明)。"""
    m = np.array([v if v is not None and np.isfinite(v) else -np.inf for v in metric], float)
    if not len(m) or not np.isfinite(m).any() or m.max() <= 0:
        return None, {"reason": "没有正的指标：不选"}
    top = int(np.argmax(m))
    floor = max(0.0, flat_frac * m[top])
    lo = hi = top
    while lo - 1 >= 0 and m[lo - 1] >= floor:
        lo -= 1
    while hi + 1 < len(m) and m[hi + 1] >= floor:
        hi += 1
    left = m[lo - 1] if lo - 1 >= 0 else None
    right = m[hi + 1] if hi + 1 < len(m) else None
    if left is None or right is None:                 # 一端是网格边界：那一侧的衰减未知，不偏
        slow = 0
    else:
        slow = -1 if left > right else (+1 if right > left else 0)
    n = hi - lo + 1
    if n % 2:                                          # 奇数档：中心是一档，朝慢的一侧偏一档
        c = lo + n // 2
        pick = min(max(c + slow, lo), hi)
    else:                                              # 偶数档：中心落在两档之间，取慢的一侧那档（没有慢侧取小的那档）
        c = lo + n // 2 - 1
        pick = c + 1 if slow > 0 else c
    return grid[pick], {"flat": [grid[lo], grid[hi]], "peak": grid[top], "center": (grid[c] if n % 2 else
                                                                                       [grid[c], grid[c + 1]]),
                        "slow_side": {-1: "小", 1: "大", 0: "不偏"}[slow], "picked": grid[pick]}


# ---------------- 分段曲线（超额口径） ----------------

def segment_curve(base, score, H, U, s0, s1, width=50, upto=1200):
    """按分数从高到低每 width 名一段（到 upto 名），每段等权的持有期超额（相对池等权，不扣费），调仓日每 H 天；
    返回 [{"from","to","mean_excess","periods","nw_t"}]。"""
    H = int(H)
    fwd = E.forward_returns(base, H, seal_to=E.norm_dates(base["dates"])[s1 - 1])
    nseg = int(math.ceil(upto / width))
    rows = [[] for _ in range(nseg)]
    for t in range(s0, min(s1, base["T"] - 1), H):
        ok = U[t] & np.isfinite(fwd[t])
        if not ok.any():
            continue
        mu = fwd[t, ok].mean()
        order = topk(score, U, t, upto)
        for k in range(nseg):
            seg = order[k * width:(k + 1) * width]
            r = fwd[t, seg]
            r = r[np.isfinite(r)]
            if len(r):
                rows[k].append(r.mean() - mu)
    lags = max(1, math.ceil(B.NW_LAGS / H))
    out = []
    for k, x in enumerate(rows):
        x = np.asarray(x, float)
        out.append({"from": k * width + 1, "to": (k + 1) * width, "periods": int(len(x)),
                    "mean_excess": float(x.mean()) if len(x) else np.nan,
                    "nw_t": float(E.newey_west_t(x, lags)) if len(x) >= 10 else np.nan})
    return out
