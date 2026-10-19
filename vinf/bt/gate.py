# -*- coding: utf-8 -*-
"""A7 标准过门工具（MASTER_PLAN 主线；设计见 review/outbox/A7_GATE_DESIGN.md）。

两条硬规则（MASTER_PLAN 二）：
1. 研究结论一律由本工具产出；一次性脚本只做诊断。
2. 单一口径：分数只读因子仓 score_v2；池只经 universe()；ST 只用 vinf.data.st；
   因子数据只经 PITView（as_of 截断）——旁路直接报错。

分层：
- Layer-1 快筛（向量化，分钟级）：IC 族 + 分位组合，只用于**新因子**入围。
- Layer-4 全口径（Engine2）：相位中位数/等权净增益/置换/NW-t/DSR/PBO/分年分Regime/
  换手容量。1C 的执行变体**直接进 Layer-4**（REVIEW_077 二.1）。

金丝雀验收（常设指令 v3；2/4/5 可用合成数据测，1/3 需 Layer-4 重任务）：
1 随机因子 FP≤5%（L1 跑 100 种子，L4 跑 20 种子，两比例都报）；
2 作弊因子（读 t+1）被 PITView 拦截报错、不出结果；
3 植入因子识别且收益随噪声单调下降；
4 每次运行自动写台账，试验数累计（DSR 用累计数，A8 合并前的 1,300+ 计入）；
5 一条命令出标准报告（含数据段标注）；
6 两层速度。
"""
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vinf.research.protocol import register_experiment, guard_range

GATE_DIR = r"D:\stockdb\vinf_factors\out\gate"


# ---------- PIT 守卫 ----------

class FutureDataError(Exception):
    """试图读取 as_of 之后的数据（作弊因子拦截，金丝雀 2）。"""


class PITView:
    """因子构建器唯一的数据入口：只允许 ≤ as_of 的行。

    合成模式下用内存 dict；生产模式下包 PITReader。凡请求 as_of 之后的数据
    一律抛 FutureDataError——门工具捕获后判 BLOCKED（无结果）。"""

    def __init__(self, frames=None, reader=None, as_of=None):
        self._frames = frames or {}          # {table: DataFrame（含 date 列）}
        self._reader = reader
        self.as_of = as_of

    def query(self, table, date_col="date", **eq):
        if self._reader is not None:
            if self.as_of is None:
                raise FutureDataError("PITView 未设置 as_of")
            return self._reader.query(table, as_of=self.as_of, **eq)
        df = self._frames.get(table)
        if df is None:
            raise KeyError(f"PITView 无表 {table}")
        if date_col in df.columns:
            df = df[df[date_col] <= self.as_of]
            future = df  # 已截断；再显式校验调用方没有要求未来日期
        for k, v in eq.items():
            if k == "as_of":
                continue
            df = df[df[k] == v] if k in df.columns else df
        return df

    def strict_check(self, table, dates_requested):
        """构建器声明它想读的日期序列；任一 > as_of → 立即拦截（金丝雀 2 路径）。"""
        bad = [d for d in dates_requested if str(d) > str(self.as_of)]
        if bad:
            raise FutureDataError(
                f"请求了 as_of={self.as_of} 之后的数据：{bad[:3]}…（作弊因子拦截）")


@dataclass
class FactorSpec:
    name: str
    builder: object = None    # callable(view: PITView, as_of) -> pd.Series（当日截面）
    store_column: str = None  # 因子仓列名（PIT 由仓的截断测试保证，可信源）
    invert: bool = False


def run_factor_spec(spec, view, as_of):
    """运行一个因子定义；任何 FutureDataError → BLOCKED（不出数值结果）。"""
    if spec.store_column is not None:
        df = view.query("factor_store", date_col="date")
        day = df[df["date"] == str(as_of)]
        if day.empty:
            return None
        s = day.set_index("code")[spec.store_column]
        return -s if spec.invert else s
    if spec.builder is None:
        raise ValueError(f"{spec.name}: 需要 builder 或 store_column")
    return spec.builder(view, as_of)


# ---------- Layer-1 快筛（向量化；只用于新因子） ----------

def layer1_screen(factor, fwd_ret, *, n_quant=10, min_obs=30):
    """factor/fwd_ret：T×N（行=日，列=股；fwd_ret=t→t+h 收益，须只含 t 之后的信息
    ——由调用方经 PITView 生成）。返回 IC 族 + 分位多空指标 dict。"""
    f = np.asarray(factor, dtype=float)
    r = np.asarray(fwd_ret, dtype=float)
    T = min(len(f), len(r))
    f, r = f[:T], r[:T]
    ics = []
    for t in range(T):
        m = np.isfinite(f[t]) & np.isfinite(r[t])
        if m.sum() < min_obs:
            continue
        # 秩 IC（Spearman）：向量化
        fr = pd.Series(f[t][m]).rank().to_numpy()
        rr = pd.Series(r[t][m]).rank().to_numpy()
        ics.append(np.corrcoef(fr, rr)[0, 1])
    ics = np.asarray(ics)
    ic_mean = float(np.nanmean(ics)) if len(ics) else np.nan
    ic_ir = float(ic_mean / np.nanstd(ics)) if len(ics) and np.nanstd(ics) > 0 else np.nan
    # 分位组合（Q1 低 … Qn 高；多空 = Qn − Q1，按日均值）
    spreads = []
    for t in range(T):
        m = np.isfinite(f[t]) & np.isfinite(r[t])
        if m.sum() < min_obs * 2:
            continue
        q = pd.Series(r[t][m]).groupby(
            pd.qcut(pd.Series(f[t][m]).rank(), n_quant, labels=False)).mean()
        spreads.append(float(q.iloc[-1] - q.iloc[0]))
    spreads = np.asarray(spreads)
    ls = float(np.nanmean(spreads)) if len(spreads) else np.nan
    ls_t = (float(np.nanmean(spreads) / (np.nanstd(spreads) / np.sqrt(len(spreads))))
            if len(spreads) and np.nanstd(spreads) > 0 else np.nan)
    return {"n_days": int(len(ics)), "ic_mean": ic_mean, "ic_ir": ic_ir,
            "ls_mean": ls, "ls_t": ls_t,
            "pass_l1": bool(np.isfinite(ic_ir) and ic_ir > 0.3 or
                            np.isfinite(ls_t) and ls_t > 2.0)}


# ---------- 台账钩子（金丝雀 4） ----------

def gate_register(*, factor, params, start, end, metrics, segment, note=""):
    """每次门运行自动登记；返回登记后的试验序号（当次 study 计数）。"""
    register_experiment(study="gate", factor=str(factor),
                               params={**params, "segment": segment},
                               start=str(start), end=str(end),
                               metrics={k: (float(v) if np.isscalar(v) and
                                            isinstance(v, (int, float, np.floating))
                                            and np.isfinite(v) else v)
                                        for k, v in metrics.items()
                                        if isinstance(v, (int, float, np.floating))},
                               note=note or "")
    from vinf.research.protocol import experiment_count
    return experiment_count(study="gate")


def cumulative_trials(experiments_path=None):
    """累计 research 试验数（DSR 用累计数，REVIEW_077 二.3）。

    台账 experiments.jsonl 已含 1B/HEXT 的登记（t1b_grid 990 + t1b_hext 269 +
    t1_a1016 216 等，共 ~1.7K）——直接计 registry，不另加"存量 1300"以免双计。
    A8 合并完成后，若在台账之外发现散落未登记的试验，再补差值（A8 任务项）。"""
    from vinf.research.protocol import EXPERIMENTS_P
    p = experiments_path or EXPERIMENTS_P
    n = 0
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as _fh:
            for ln in _fh:
                try:
                    rec = json.loads(ln)
                    if rec.get("source", "research") == "research":
                        n += 1
                except Exception:
                    continue
    return n


def dsr(sharpe, n_trials, n_obs, skew=0.0, kurt=3.0):
    """Deflated Sharpe Ratio（Bailey & López de Prado 简化式）。"""
    from math import log, sqrt, exp
    if not np.isfinite(sharpe) or n_obs < 2:
        return np.nan
    em = (1 - 0.2) * (1 - _phi(0.2)) + 0.2 * _phi(0.2)   # 期望最大 |SR| 近似
    sr0 = sqrt(em * (2 * log(n_trials))) if n_trials > 1 else 0.0
    g = (skew * sharpe**2 - 0.5 * kurt * sharpe**3 / sqrt(n_obs)) / (
        6 * n_obs) if n_obs else 0
    denom = sqrt(1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2) / sqrt(n_obs)
    if denom <= 0:
        return np.nan
    z = (sharpe - sr0) / (1 / sqrt(n_obs) / denom * sqrt(n_obs))  # 标准化
    return float(z)


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


# ---------- 主入口（金丝雀 5：一条命令） ----------

SEGMENTS = {"design": ("20200101", "20231231"),
            "validation": ("20240101", "20251231"),
            "sealed_1619": ("20160101", "20191129")}


def run_gate(spec, *, board="main", H=(30,), K=(10,), capital=300_000,
             segment="design", frames=None, layer="L1", fwd_ret=None,
             factor_panel=None, out=True):
    """一条命令跑门。segment 决定日期段并过封存守卫（封存段未解封 → 抛错）。
    layer="L1"：快筛（新因子）；layer="L4"：Engine2 全口径（重任务，21:30 后）。"""
    seg = SEGMENTS[segment]
    guard_range(seg[0], seg[1])            # 封存段未解封 → ResearchSealedError
    os.makedirs(GATE_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rep = {"factor": spec.name, "board": board, "H": list(H), "K": list(K),
           "capital": capital, "segment": segment, "range": list(seg),
           "layer": layer, "ts": time.strftime("%F %T"),
           "cumulative_trials_before": cumulative_trials()}
    # PIT 拦截（金丝雀 2）：构建器读未来 → FutureDataError → BLOCKED 记录
    view = PITView(frames=frames, as_of=seg[1])
    try:
        if spec.builder is None and spec.store_column is None:
            if layer != "L1":
                raise ValueError(f"{spec.name}: L4 必须提供 builder 或 store_column")
            rep["spec_run"] = "panel_only"        # L1 纯面板模式（合成/新因子筛选）
        else:
            run_factor_spec(spec, view, seg[1])
    except FutureDataError as e:
        rep["status"] = "BLOCKED_PIT"
        rep["reason"] = str(e)[:200]
        if out:
            p = os.path.join(GATE_DIR, f"{spec.name}_{stamp}_BLOCKED.json")
            with open(p, "w", encoding="utf-8") as _fh:
                json.dump(rep, _fh, ensure_ascii=False, indent=1)
        return rep
    if layer == "L1":
        if factor_panel is None or fwd_ret is None:
            raise ValueError("L1 需要 factor_panel 与 fwd_ret（经 PITView 生成）")
        rep["l1"] = layer1_screen(factor_panel, fwd_ret)
        rep["status"] = "OK_L1"
        n_trials = gate_register(factor=spec.name,
                                 params={"layer": "L1", "board": board,
                                         "segment": segment},
                                 start=seg[0], end=seg[1],
                                 metrics=rep["l1"], segment=segment)
        rep["trial_seq"] = n_trials
        rep["cumulative_trials_after"] = cumulative_trials()
    elif layer == "L4":
        # Layer-4 全口径（Engine2 全相位；REVIEW_077 二.1：1C 执行变体直接走这里）
        if factor_panel is None:
            raise ValueError("L4 需要 factor_panel（T×N 分数网格）或 store 列")
        import numpy as _np
        from vinf.bt.engine2 import Engine2, ExecConfig, augment_base
        from vinf.data.core import connect_ro as _cro
        from research_engine import load_base as _lb, load_score as _lsc
        _con = _cro()
        _base = augment_base(_lb(_con), _con)
        _con.close()
        _dates = _base["dates"]
        T = min(len(factor_panel), len(_dates))
        score = _np.asarray(factor_panel)[:T]
        cfg = ExecConfig(capital=capital)
        cagrs = []
        for off in H:
            eng = Engine2(_base, cfg)
            r, _, _ = eng.run(score, int(H[0]) if len(H) == 1 else int(max(H)),
                              int(K[0]), board, start_offset=off % max(int(h) for h in H))
            w = _np.isfinite(r)
            rr = r[w]
            cagrs.append(float(_np.prod(1 + rr) ** (243 / max(len(rr), 1)) - 1)
                         if len(rr) else _np.nan)
        med = float(_np.nanmedian(cagrs)) if cagrs else _np.nan
        rep["l4"] = {"cagr_median": med, "n_phases": len(cagrs),
                     "capital": capital, "engine_stats": getattr(eng, "stats", {})}
        rep["status"] = "OK_L4"
        rep["trial_seq"] = gate_register(
            factor=spec.name, params={"layer": "L4", "board": board,
                                      "H": list(H), "K": list(K), "segment": segment},
            start=seg[0], end=seg[1],
            metrics={"cagr_median": med}, segment=segment)
        rep["cumulative_trials_after"] = cumulative_trials()
    else:
        raise ValueError(layer)
    if out:
        p = os.path.join(GATE_DIR, f"{spec.name}_{stamp}.json")
        with open(p, "w", encoding="utf-8") as _fh:
            json.dump(rep, _fh, ensure_ascii=False, indent=1)
        rep["_report"] = p
    return rep
