# -*- coding: utf-8 -*-
"""合成器（SO-20261018-01 三.1）与选股 / 排雷冲突矩阵（三.0）。配置：docs/COMBINER_CONFIG.json；规格：
docs/review/RULINGS.md 的 R-20261018-03（审查方裁定，回答 COMBINER_SPEC_DRAFT 第 5 节）。

四层：
- 排雷层：L1（SURVIVORS_SPEC 五 R1：11 条因子各自最低 10% 的并集，固定，裁定第 7 条）+ 对合成总策略本身按“有益”规则
  挑出的 MINE_ROSTER v2 主列排雷器（裁定第 3 条）；命中任意一个就剔除。每个排雷器按自己的稳健比例切；共识陷阱不进合成器；
- 合成层：SURVIVORS_SPEC 全部 52 条选股因子，按 W2 截面 Spearman 相关均值的绝对值 ≥ 0.6 分组（average linkage），
  组内等权、组间等权（裁定第 2、4 条）；截面排名的范围与 ZSCAN 相同：全 A 股去北交所（rank_universe，裁定第 8 条），
  交易只在主板（evaluate.default_universe）；
- 持股层：前 K 名等权（报告 5、10、20、30）；E35–E37 在 holding_layer.py，各带对照组；
- 仓位层：满仓；E38 只做描述（holding_layer.defense_score / split_by_flag）。
参数按 R-20261018-02 选（pick_param：平区间中心、朝衰减较慢一侧偏一档、不选峰值），只在 W2 上选，W3 只报告。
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


def survivor_selectors(text=None):
    """SURVIVORS_SPEC.md 第一节（选股 52 条）的因子名，按表内顺序。"""
    text = _read(SURVIVORS_PATH) if text is None else text
    sec = text.split("## 一、", 1)[1].split("\n## ", 1)[0]
    return [m.group(1) for m in re.finditer(rf"^\| ({_NAME}) \| [^|]+ \| [+-]1 \|", sec, re.M)]


def check_selectors_match(selectors, survivors=None):
    """R-20261018-03 第 2 条：选股名单 = SURVIVORS_SPEC 全部 52 条；H* 来自 EXCESS_FLOORS 主表。两份名单不一致就报错。"""
    survivors = survivor_selectors() if survivors is None else survivors
    a, b = {n for n, _ in selectors}, set(survivors)
    if a != b:
        raise ValueError(f"EXCESS_FLOORS 主表与 SURVIVORS_SPEC 第一节的名单不一致：只在前者 {sorted(a - b)}，只在后者 {sorted(b - a)}")
    return True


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

RANK_BOARDS = (0, 1, 2)                                  # 科创板、创业板、主板（universe.board_of）；不含北交所 3


def check_rank_pool(base, RU, U):
    """R-20261018-03 第 8 条：排名范围与 ZSCAN 相同（全 A 股去北交所）。base 里有板块信息、排名池里却没有一只非主板股票
    （Zcode 10-18 R148：只按主板导出的数据就是这样）→ 报错，不静默用主板排名。返回排名池、交易池的平均只数。"""
    out = {"rank_pool_mean": float(RU.sum(axis=1)[RU.any(axis=1)].mean()) if RU.any() else 0.0,
           "trade_pool_mean": float(U.sum(axis=1)[U.any(axis=1)].mean()) if U.any() else 0.0}
    if "codes" in base:                                   # augment_base 把 8/4/92 开头的也记成主板（2）：北交所必须已被剔除
        from vinf.data.universe import board_of
        bj = [c for c in base["codes"] if board_of(str(c).split(".")[0]) == 3]
        if bj:
            raise ValueError(f"数据里有北交所股票 {bj[:5]}（共 {len(bj)} 只）：排名范围不含北交所（红线 8、R-20261018-03 第 8 条）")
    if "board" in base:
        board = np.asarray(base["board"])
        other = (RU & (board != 2)[None, :]).any()
        out["non_main_in_rank_pool"] = bool(other)
        if not other:
            raise ValueError("排名池里没有创业板、科创板股票：数据只含主板，与 ZSCAN 的排名范围（全 A 股去北交所）不同"
                             "（R-20261018-03 第 8 条）。换用含全 A 股的加载路径")
    return out


def rank_universe(base):
    """截面排名的范围（R-20261018-03 第 8 条：与 ZSCAN 相同，全 A 股去北交所）：除板块外与 default_universe 相同的过滤
    （非 ST、非 S、当天有成交、未退市、价格 ≥ 2、总市值 ≥ 10 亿，预热段不进）。base 没有 board 时与 default_universe 相同。"""
    if "board" not in base:
        return E.default_universe(base)
    b = dict(base)
    board = np.asarray(base["board"])
    b["board"] = np.where(np.isin(board, RANK_BOARDS), 2, -1)           # 只借用 default_universe 的其余过滤条件
    return E.default_universe(b)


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
    """各因子在 [s0, s1) 上逐日截面 Spearman 相关的均值（池内、两两都有值的股票）。scores：{名字: T×N}。
    U 用排名范围（rank_universe）。分组用相关的绝对值（R-20261018-03 第 4 条，见 group_by_corr）。"""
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
    """average linkage 层次聚类：两组之间平均的 |相关| ≥ threshold 就合并，直到没有可合并的。返回 [[名字…]…]（组内按原顺序）。
    用绝对值（R-20261018-03 第 4 条）：方向已经乘过，正常情况下同组因子是正相关；负相关很强的两条也算同一组信息。"""
    C = np.abs(np.asarray(C, float))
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


def composite(scores, groups, U, RU=None):
    """组内等权、组间等权：先把每个因子转成排名范围 RU 内的百分位（默认 RU = U），组内平均，再组间平均（某组当天全缺就
    不参与当天的平均）；结果只保留交易池 U 内的股票。"""
    RU = U if RU is None else RU
    parts = []
    with warnings.catch_warnings():                       # 某只股票当天所有因子都缺：结果是 NaN，不是错误
        warnings.simplefilter("ignore", RuntimeWarning)
        for g in groups:
            st = np.stack([cs_pct(scores[n], RU) for n in g])
            parts.append(np.nanmean(st, axis=0) if len(g) > 1 else st[0])
        out = np.nanmean(np.stack(parts), axis=0)
    return np.where(U, out, np.nan)


def mine_layer(base, U, mines):
    """排雷层：mines = [(因子, 方向, 占池比例)]；命中任意一个就剔除（T×N 布尔）。"""
    m = np.zeros((base["T"], base["N"]), bool)
    for name, direction, frac in mines:
        m |= bottom_mask(factor_score(base, name, direction), U, frac)
    return m


L1_FACTORS = ("s4_turn", "s3_hnum", "s1_zha20", "a101_088", "a101_040", "a101_016", "a101_003", "a101_006",
              "a158_MIN5", "a158_MIN10", "a158_QTLD10")       # SURVIVORS_SPEC 五 R1


def parse_l1(text=None):
    """SURVIVORS_SPEC 五 R1 的因子清单；与 L1_FACTORS 不一致就报错（不静默用旧名单）。"""
    text = _read(SURVIVORS_PATH) if text is None else text
    sec = text.split("### R1", 1)[1].split("\n### ", 1)[0]
    m = re.search(r"因子清单：([^\n]+)", sec)
    names = tuple(x.strip() for x in m.group(1).split(",")) if m else ()
    if names != L1_FACTORS:
        raise ValueError(f"SURVIVORS_SPEC 的 L1 清单变了：{names}")
    return names


FROZEN_FILES = ("zscan_frozen_signs.json", "zscan_strata_frozen_signs.json")   # ZSCAN 冻结的方向（本机 out/research）


def load_frozen_signs(paths):
    """ZSCAN 冻结的方向文件（{因子: ±1}），按顺序合并（与 ZSCAN 脚本相同）。一个都不存在 → 报错（不静默用 +1）。"""
    frozen, found = {}, []
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                frozen.update({k: int(v) for k, v in json.load(fh).items()})
            found.append(p)
    if not found:
        raise FileNotFoundError(f"找不到 ZSCAN 冻结方向文件 {list(paths)}：排雷因子的方向记在这里（Zcode 10-18 R148），不能默认 +1")
    return frozen, found


def resolve_directions(spec, frozen, selectors, mine_names):
    """方向。ZSCAN 的所有脚本都是 score = compute 输出 × frozen.get(名字, 1)，再按 score 降序买前 K 名（补充二十二核对）：
    **实际买入的一端由冻结方向文件决定**。SURVIVORS_SPEC 的方向列与它不一定一致——W2 判定为 sign_flip 的因子（事先方向 +1、
    W2 IC 显著为负）冻结为 −1，而 SURVIVORS_SPEC 至少把 a191_095、a191_070、a191_179 列成了 +1（与 SO-02 LIB_W2_RESULTS 的
    方向 −1 不一致）。所以：
    - 选股因子：必须在冻结文件里，并且与 SURVIVORS_SPEC 一致；不在冻结文件里或不一致 → 报错（不静默用 +1）；
    - 排雷因子（MINE_ROSTER、L1）：与 ZSCAN 相同，取 frozen.get(名字, 1)——冻结文件里没有的按 +1，全部列进 defaulted，
      报告里写明；SURVIVORS_SPEC 里也有方向、但与冻结文件不一致 → 报错。
    返回 (方向 dict, defaulted 列表)。"""
    out, bad, missing, defaulted = {}, [], [], []
    for n in selectors:
        if n not in spec:
            raise KeyError(f"SURVIVORS_SPEC 里没有选股因子 {n} 的方向")
        if n not in frozen:
            missing.append(n)
        elif frozen[n] != spec[n]:
            bad.append((n, spec[n], frozen[n]))
        out[n] = spec[n]
    for n in mine_names:
        d = int(frozen.get(n, 1))
        if n not in frozen:
            defaulted.append(n)
        if n in spec and spec[n] != d:
            bad.append((n, spec[n], d))
        if n in out and out[n] != d:
            bad.append((n, out[n], d))
        out[n] = d
    if bad:
        raise ValueError(f"SURVIVORS_SPEC 的方向与 ZSCAN 冻结方向不一致（因子, spec, frozen）：{sorted(set(bad))}"
                         f"——ZSCAN 实际买入的一端由冻结方向决定（补充二十二），拒绝运行")
    if missing:
        raise ValueError(f"这些选股因子不在 ZSCAN 冻结方向文件里：{missing}——ZSCAN 对它们用的是默认 +1，"
                         f"与 SURVIVORS_SPEC 的方向是否一致无法核对（补充二十二），拒绝运行")
    return out, sorted(set(defaulted))


def check_sort_direction(base, U, name="s4_mv", days=5):
    """补充二十二：用方向显而易见的因子验证“+1 = 买分数最高的一端”。s4_mv = 总市值池内百分位取反（越大 = 市值越小）：
    乘 +1 后，池内与总市值的截面秩相关必须明显为负，且按本模块的 topk 选出的前 10 名市值中位数低于池内中位数。
    任何一天不满足 → ValueError（排序约定不一致，拒绝运行）。返回检查记录。"""
    sc = factor_score(base, name, +1)
    mv = np.asarray(base["total_mv"], float)
    ts = [t for t in range(base["T"]) if U[t].sum() >= 50]
    if not ts:
        raise ValueError("股票池太小，无法核对排序方向")
    pick = [ts[int(k)] for k in np.linspace(0, len(ts) - 1, min(days, len(ts)))]
    rows = []
    for t in pick:
        m = U[t] & np.isfinite(sc[t]) & np.isfinite(mv[t])
        a = np.argsort(np.argsort(sc[t, m]))
        b = np.argsort(np.argsort(mv[t, m]))
        rho = float(np.corrcoef(a, b)[0, 1])
        top = topk(sc, U, t, 10)
        ok = rho < -0.9 and float(np.median(mv[t, top])) < float(np.median(mv[t, m]))
        rows.append({"t": int(t), "rank_corr_with_total_mv": rho, "top10_mv_median": float(np.median(mv[t, top])),
                     "pool_mv_median": float(np.median(mv[t, m])), "ok": bool(ok)})
        if not ok:
            raise ValueError(f"排序方向核对失败（{name}，第 {t} 行）：{rows[-1]}——“+1 = 买分数最高的一端”不成立，拒绝运行")
    return {"factor": name, "rows": rows}


def l1_mask(base, U, directions, frac=0.10, names=None):
    """L1：每条因子（乘方向后）池内最低 frac 的并集（T×N 布尔）。方向必须显式给出（resolve_directions），缺了报错。"""
    names = parse_l1() if names is None else names
    miss = [n for n in names if n not in directions]
    if miss:
        raise KeyError(f"L1 因子没有方向：{miss}")
    m = np.zeros((base["T"], base["N"]), bool)
    for n in names:
        m |= bottom_mask(factor_score(base, n, directions[n]), U, frac)
    return m


# ---------------- 持股层 / 仓位层（E35–E38，R-20261018-03 第 9 条） ----------------

HOOKS = {"E35_stratified_replication", "E36_preselect_then_diversify", "E37_holding_buffer", "E38_defense_switch"}


def check_hooks(hooks):
    """E35–E37 实现了（holding_layer.py）；E38 只能是描述（mode = describe），要它切换仓位就报错。认不出的接口名也报错。"""
    for k, v in (hooks or {}).items():
        if k.startswith("_"):
            continue
        if k not in HOOKS:
            raise NotImplementedError(f"认不出的接口 {k}（只有 E35–E38）")
        if k == "E38_defense_switch" and v.get("enabled") and v.get("mode") != "describe":
            raise NotImplementedError("E38 只能在 W2/W3 上做描述（mode = describe），不能切换仓位")
    return True


def holding_score(score, mines, hooks=None):
    """持股层的输入分数：排雷层剔除的记 NaN。E35–E37 的选股在 holding_layer 里，以这个分数为输入。"""
    check_hooks(hooks)
    return np.where(mines, np.nan, score) if mines is not None else np.array(score, float)


def exposure(T, hooks=None):
    """仓位层：满仓。E38 只做描述，不改仓位。"""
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
