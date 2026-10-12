# -*- coding: utf-8 -*-
"""第五阶段：组合网格（开工令 SO-20261012-02，预登记 docs/COMBO_PREREG.md）。

- 输入：W3 与库内 W3 的存活特征（方向固定、类别），设计期 base，R3 状态标签；
- 训练：扩展窗口（决策日 20200102 起），按自然季度滚动重训，测试段 2022Q1..2023Q4；训练行止于测试季度第一个决策日之前
  h_label + 1 + EMBARGO 行（purge + embargo），训练样本每 train_step 天取一行；
- 方法：等权排名、IC 加权（只用训练段 IC）、Ridge / Lasso / ElasticNet（各 3 个强度，坐标下降的闭式实现，不依赖 sklearn）、
  LightGBM 浅 / 中 / 深（没装直接报错，不降级）、分层（类内等权 → 类间等权或 Ridge）；
- 标签：1 / 5 / 10 / 20 日与多周期混合（5、10、20 日截面排名的均值）；
- 市场状态：不处理 / R3 状态作为输入（线性模型用“特征 × 状态”交互项，LightGBM 用状态哑变量）/ 按 R3 状态分开训练；
- 组合：R2 PortfolioEngine（主板、最多 10 只、t+1 开盘成交），持有 H 天 × K 只；
- 每个配置 1 次试验；全部配置一个 PBO（CSCV，逐日多空），DSR 的 N = 累计试验数。
只报原始统计量；最优配置在 2022–2023 的表现用于挑选，不是独立证据。
"""
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import evaluate as E
from . import longrun, overfit, trials
from .model import cs_rank, build_tensor, Ridge, _stack_rows

FIRST_TEST, LAST_TEST, TRAIN_FROM = "20220104", "20231229", "20200102"
EMBARGO = 5
MIN_TRAIN_ROWS = 1000
STATES = ("risk_on", "neutral", "risk_off")
LGBM_PARAMS = {
    "shallow": dict(num_leaves=7, max_depth=3, n_estimators=200),
    "medium": dict(num_leaves=15, max_depth=5, n_estimators=300),
    "deep": dict(num_leaves=63, max_depth=8, n_estimators=500),
}
LGBM_COMMON = dict(learning_rate=0.03, min_child_samples=500, subsample=0.7, subsample_freq=1,
                   colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=4, random_state=0)
RIDGE_A = (0.01, 0.1, 1.0)
LASSO_A = (1e-4, 1e-3, 1e-2)
ENET_A = (1e-4, 1e-3, 1e-2)
ENET_L1 = 0.5


@dataclass(frozen=True)
class Config:
    cid: str
    method: str            # ew / icw / ridge / lasso / enet / lgbm / hier_ew / hier_ridge
    strength: object       # 正则强度或 LightGBM 档位；ew / icw / hier_ew 为 None
    horizon: object        # 1 / 5 / 10 / 20 / "multi"
    regime: str            # none / feature / split
    H: int                 # 持有（调仓周期）
    K: int                 # 持股数

    def label_h(self):
        return 20 if self.horizon == "multi" else int(self.horizon)

    def as_dict(self):
        return asdict(self)


# ---------------- 预登记的网格（docs/COMBO_PREREG.md 第 3 节；改这里必须同时改预登记，测试核对） ----------------

METHODS = ([("ew", None), ("icw", None)] + [("ridge", a) for a in RIDGE_A] + [("lasso", a) for a in LASSO_A]
           + [("enet", a) for a in ENET_A] + [("lgbm", k) for k in LGBM_PARAMS]
           + [("hier_ew", None), ("hier_ridge", 0.1)])
HORIZONS = (1, 5, 10, 20, "multi")
HOLD_OF = {1: 5, 5: 5, 10: 10, 20: 20, "multi": 10}
REGIME_METHODS = (("ridge", 0.1), ("enet", 1e-3), ("lgbm", "medium"), ("hier_ridge", 0.1))
PORT_METHODS = (("ew", None), ("ridge", 0.1), ("lgbm", "medium"))
PORTS = ((5, 5), (5, 10), (10, 5), (10, 10), (20, 5), (20, 10))


def grid():
    out = []

    def add(m, s, h, rg, H, K):
        cid = f"{m}{'' if s is None else '_' + str(s)}|h{h}|{rg}|H{H}K{K}"
        if any(c.cid == cid for c in out):
            return
        out.append(Config(cid, m, s, h, rg, H, K))
    for m, s in METHODS:                                   # A：方法 × 标签，不处理状态，持有与标签匹配，10 只
        for h in HORIZONS:
            add(m, s, h, "none", HOLD_OF[h], 10)
    for m, s in REGIME_METHODS:                            # B：状态处理
        for rg in ("feature", "split"):
            add(m, s, 10, rg, 10, 10)
    for m, s in PORT_METHODS:                              # C：组合构建
        for H, K in PORTS:
            add(m, s, 10, "none", H, K)
    return out


# ---------------- 线性模型（坐标下降；输入是截面排名，目标是截面排名） ----------------

def _center(X, y):
    mx, my = X.mean(0), y.mean()
    return X - mx, y - my, mx, my


class Linear:
    """kind = ridge / lasso / enet。目标：(1/2n)||y − Xw||² + a·(l1·|w|₁ + (1−l1)/2·||w||²)（Ridge 用 model.Ridge 的口径）。"""

    def __init__(self, kind, a):
        self.kind, self.a = kind, float(a)

    def fit(self, X, y):
        X = X.astype(np.float64)
        y = y.astype(np.float64)
        Xc, yc, self.mx, self.my = _center(X, y)
        if self.kind == "ridge":
            self.w = Ridge(self.a).fit(Xc, yc, None).w
            return self
        l1 = 1.0 if self.kind == "lasso" else ENET_L1
        n, K = Xc.shape
        G = Xc.T @ Xc / n
        c = Xc.T @ yc / n
        w = np.zeros(K)
        lam1, lam2 = self.a * l1, self.a * (1 - l1)
        for _ in range(500):
            mx_change = 0.0
            for k in range(K):
                rho = c[k] - G[k] @ w + G[k, k] * w[k]
                new = np.sign(rho) * max(abs(rho) - lam1, 0.0) / (G[k, k] + lam2) if G[k, k] + lam2 > 0 else 0.0
                mx_change = max(mx_change, abs(new - w[k]))
                w[k] = new
            if mx_change < 1e-8:
                break
        self.w = w
        return self

    def predict(self, X):
        return (X - self.mx) @ self.w + self.my


class LGB:
    """LightGBM 原生接口（lgb.train，不依赖 scikit-learn）；没装 lightgbm 直接报错（开工令：不降级）。"""

    def __init__(self, level):
        import lightgbm as lgb
        self.lgb = lgb
        p = {**LGBM_COMMON, **LGBM_PARAMS[level]}
        self.rounds = int(p.pop("n_estimators"))
        self.params = {"objective": "regression", "num_leaves": p["num_leaves"], "max_depth": p["max_depth"],
                       "learning_rate": p["learning_rate"], "min_data_in_leaf": p["min_child_samples"],
                       "bagging_fraction": p["subsample"], "bagging_freq": p["subsample_freq"],
                       "feature_fraction": p["colsample_bytree"], "lambda_l2": p["reg_lambda"],
                       "verbosity": -1, "num_threads": p["n_jobs"], "seed": p["random_state"],
                       "deterministic": True, "force_row_wise": True}

    def fit(self, X, y):
        self.m = self.lgb.train(self.params, self.lgb.Dataset(np.asarray(X, np.float32), label=np.asarray(y)),
                                num_boost_round=self.rounds)
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, np.float32))


# ---------------- 数据准备 ----------------

def quarter_blocks(dates):
    d = E.norm_dates(dates)
    out, cur = [], None
    for t, x in enumerate(d):
        if x < FIRST_TEST or x > LAST_TEST:
            continue
        q = f"{x[:4]}Q{(int(x[4:6]) - 1) // 3 + 1}"
        if cur is None or cur[0] != q:
            if cur:
                out.append(tuple(cur))
            cur = [q, t, t + 1]
        else:
            cur[2] = t + 1
    if cur:
        out.append(tuple(cur))
    return out


def targets(base, U):
    """各周期标签：未来 h 日收益的截面排名（出场日不越过 LAST_TEST）；multi = 5、10、20 日排名的均值再排名。"""
    Y = {h: cs_rank(E.forward_returns(base, h, seal_to=LAST_TEST), U) for h in (1, 5, 10, 20)}
    ok = np.isfinite(Y[5]) & np.isfinite(Y[10]) & np.isfinite(Y[20])
    m = np.where(ok, (np.nan_to_num(Y[5]) + np.nan_to_num(Y[10]) + np.nan_to_num(Y[20])) / 3.0, np.nan)
    Y["multi"] = cs_rank(m, U)
    return Y


def state_codes(labels, T):
    """R3 综合状态 → 0/1/2（risk_on / neutral / risk_off）；unknown 记 neutral。"""
    lab = list(labels)
    if len(lab) != T:
        raise ValueError("状态序列长度与 base 不一致")
    return np.array([STATES.index(x) if x in STATES else 1 for x in lab], int)


# ---------------- 单个配置：滚动训练与打分 ----------------

def _rows(tr_end, step, d):
    return [t for t in range(0, tr_end, step) if d[t] >= TRAIN_FROM]


def _ic_weights(X, Y, U, rows):
    K = X.shape[2]
    ics = np.zeros(K)
    for k in range(K):
        v = []
        for t in rows:
            m = U[t] & np.isfinite(Y[t])
            if m.sum() >= 50 and np.std(X[t, m, k]) > 0:
                v.append(np.corrcoef(X[t, m, k], Y[t, m])[0, 1])
        ics[k] = np.nanmean(v) if v else 0.0
    w = np.clip(ics, 0, None)
    return w / w.sum() if w.sum() > 0 else np.full(K, 1.0 / K), ics


def _hier(X, cats):
    """类内等权 → 每类一个分数（再做截面排名的输入）。返回 (T, N, C)。"""
    names = sorted(set(cats))
    out = np.empty(X.shape[:2] + (len(names),), np.float32)
    for i, c in enumerate(names):
        idx = [k for k, x in enumerate(cats) if x == c]
        out[:, :, i] = X[:, :, idx].mean(axis=2)
    return out, names


def _design(Xm, cfg, st):
    """（旧路径，只留作等价性测试的参照，D-SO2-5）整张 (T, N, K') 的设计张量：状态作为输入时，线性 / 分层 Ridge →
    特征 × 状态交互；LightGBM → 状态哑变量。99 个特征 × 3 个状态时约 3.8GB，拼接时峰值翻倍，在真实数据上内存不足。"""
    if cfg.regime != "feature":
        return Xm
    T, N, K = Xm.shape
    D = np.zeros((T, N, len(STATES)), np.float32)
    for s in range(len(STATES)):
        D[st == s, :, s] = 1.0
    if cfg.method == "lgbm":
        return np.concatenate([Xm, D], axis=2)
    inter = [Xm * D[:, :, s:s + 1] for s in range(len(STATES))]
    return np.concatenate(inter, axis=2)


def _row_design(x, cfg, s):
    """一个交易日的设计矩阵（D-SO2-5：交互项只为当前训练、打分的行构建）。x：(n, K) float32；s：当天的状态码。
    与 _design 逐元素相同：哑变量是 float32 的 0 / 1，交互项 = x × 哑变量，列的顺序 = [状态 0 块, 状态 1 块, 状态 2 块]；
    LightGBM = [x, 哑变量]。"""
    n = x.shape[0]
    D = np.zeros((n, len(STATES)), np.float32)
    D[:, s] = 1.0
    if cfg.method == "lgbm":
        return np.concatenate([x, D], axis=1)
    return np.concatenate([x * D[:, k:k + 1] for k in range(len(STATES))], axis=1)


def _stack_design(Xm, Y, U, rows, design):
    """与 model._stack_rows 相同的取行规则（股票池内、标签有值、当天 ≥ 50 只），每行先过 design 再堆叠。"""
    xs, ys = [], []
    for t in rows:
        m = U[t] & np.isfinite(Y[t])
        if m.sum() < 50:
            continue
        xs.append(design(Xm[t, m], t))
        ys.append(Y[t, m])
    if not xs:
        return np.zeros((0, Xm.shape[2])), np.zeros(0)
    return np.vstack(xs), np.concatenate(ys)


def _n_nonzero(mdl, K):
    """模型的非零系数个数（D-SO2-6 诊断）：线性模型 = |w| > 0 的个数；LightGBM = 被用来分裂过的特征个数。"""
    if hasattr(mdl, "w"):
        return int(np.count_nonzero(np.asarray(mdl.w)))
    if hasattr(mdl, "m"):
        return int(np.count_nonzero(mdl.m.feature_importance(importance_type="split")))
    return K


def _fit_predict(cfg, Xm, Y, U, rows, test_rows, st=None, diag=None):
    """在 rows 上训练，给 test_rows 打分。返回 {t: (股票掩码, 分数)}。st 给了（状态作为输入）就按行构建交互项。
    diag：给了就追加本窗口的非零系数个数（D-SO2-6 诊断，不影响计算）。"""
    design = (lambda x, t: _row_design(x, cfg, int(st[t]))) if st is not None else (lambda x, t: x)
    out = {}
    if cfg.method in ("ew", "hier_ew"):
        for t in test_rows:
            m = U[t]
            if m.any():
                out[t] = (m, Xm[t, m].mean(axis=1))
        return out
    if cfg.method == "icw":
        w, _ = _ic_weights(Xm, Y, U, rows)
        if diag is not None:
            diag.append(int(np.count_nonzero(w)))
        for t in test_rows:
            m = U[t]
            if m.any():
                out[t] = (m, Xm[t, m] @ w)
        return out
    Xt, yt = _stack_design(Xm, Y, U, rows, design)
    if len(yt) < MIN_TRAIN_ROWS:
        return out
    if cfg.method == "lgbm":
        mdl = LGB(cfg.strength).fit(Xt, yt)
    else:
        kind = "ridge" if cfg.method in ("ridge", "hier_ridge") else cfg.method
        mdl = Linear(kind, cfg.strength).fit(Xt, yt)
    if diag is not None:
        diag.append(_n_nonzero(mdl, Xt.shape[1]))
    for t in test_rows:
        m = U[t]
        if m.any():
            out[t] = (m, mdl.predict(design(Xm[t, m], t)))
    return out


def score_config(cfg, X, cats, Y, U, dates, st=None, materialize=False, diag=None):
    """一个配置在测试段的分数网格 (T, N)。materialize=True 走旧路径（先建整张设计张量，只用于等价性测试）。"""
    d = E.norm_dates(dates)
    T, N, _ = X.shape
    Xm = _hier(X, cats)[0] if cfg.method.startswith("hier") else X
    if cfg.regime != "none" and st is None:
        raise ValueError("状态处理需要 R3 状态序列")
    row_st = None
    if cfg.regime == "feature":
        if materialize:
            Xm = _design(Xm, cfg, st)
        else:
            row_st = st
    Yh = Y[cfg.horizon]
    hl = cfg.label_h()
    step = max(hl, 5)
    score = np.full((T, N), np.nan)
    for _, s, e in quarter_blocks(dates):
        tr_end = s - hl - 1 - EMBARGO
        rows = _rows(tr_end, step, d)
        test_rows = list(range(s, e))
        if cfg.regime == "split" and cfg.method not in ("ew", "hier_ew"):
            pooled = _fit_predict(cfg, Xm, Yh, U, rows, test_rows, diag=diag)
            for k in range(len(STATES)):
                rk = [t for t in rows if st[t] == k]
                tk = [t for t in test_rows if st[t] == k]
                part = _fit_predict(cfg, Xm, Yh, U, rk, tk, diag=diag) if tk else {}
                for t in tk:                                # 该状态训练样本不足 → 用合并训练的模型
                    pooled[t] = part.get(t, pooled.get(t))
            res = pooled
        else:
            res = _fit_predict(cfg, Xm, Yh, U, rows, test_rows, st=row_st, diag=diag)
        for t, v in res.items():
            if v is not None:
                score[t, v[0]] = v[1]
    return score


# ---------------- 评估 ----------------

def _ic_series(score, fwd, U, method):
    T = score.shape[0]
    out = np.full(T, np.nan)
    for t in range(T):
        m = U[t] & np.isfinite(score[t]) & np.isfinite(fwd[t])
        if m.sum() < E.MIN_CROSS_SECTION or np.std(score[t, m]) == 0 or np.std(fwd[t, m]) == 0:
            continue
        a, b = score[t, m], fwd[t, m]
        if method == "spearman":
            a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):       # 近似常数的截面：corrcoef 给 NaN（不改任何取值）
            out[t] = np.corrcoef(a, b)[0, 1]
    return out


def capacity(score, base, U, test, K, pct=0.01):
    """容量估计：各调仓日前 K 名在决策日的成交额（元）的中位数 × pct × K（单笔不超过成交额 1% 时能放进的资金），取测试段中位数。"""
    amt = np.asarray(base["amount"], float)
    caps = []
    for t in np.flatnonzero(test):
        s = np.where(U[t] & np.isfinite(score[t]), score[t], np.nan)
        ok = np.isfinite(s)
        if ok.sum() < K:
            continue
        top = np.argsort(-np.where(ok, s, -np.inf))[:K]
        a = amt[t, top]
        if np.isfinite(a).any():
            caps.append(float(np.nanmedian(a)) * pct * K)
    return float(np.median(caps)) if caps else np.nan


def evaluate_config(cfg, score, base, U, fwd, fwd1, st, run_portfolio=None):
    d = np.asarray(E.norm_dates(base["dates"]), dtype=object)
    test = (d >= FIRST_TEST) & (d <= LAST_TEST)
    hl = cfg.label_h()
    ic = np.where(test, _ic_series(score, fwd[hl], U, "pearson"), np.nan)
    ric = np.where(test, _ic_series(score, fwd[hl], U, "spearman"), np.nan)
    from .research_pipeline import ls_daily
    ls = ls_daily(score, fwd1, U & test[:, None])
    from .model import neutralize
    sn = neutralize(np.where(test[:, None], score, np.nan), U, how="size", mv=base["total_mv"])
    ric_sn = np.where(test, _ic_series(sn, fwd[hl], U, "spearman"), np.nan)
    out = {"rank_ic_size_neutral": float(np.nanmean(ric_sn)) if np.isfinite(ric_sn).any() else np.nan,"ic_mean": float(np.nanmean(ic)) if np.isfinite(ic).any() else np.nan,
           "rank_ic_mean": float(np.nanmean(ric)) if np.isfinite(ric).any() else np.nan,
           "rank_ic_t": float(E.conservative_t(ric[test], hl)) if np.isfinite(ric).sum() > 2 else np.nan,
           "ls_ann_mean": float(np.nanmean(ls[test]) * 243) if np.isfinite(ls[test]).any() else np.nan,
           "ls_sharpe_ann": float(overfit.sharpe(ls[test][np.isfinite(ls[test])])) if np.isfinite(ls[test]).sum() > 2
           else np.nan,
           "capacity_yuan": capacity(score, base, U, test, cfg.K)}
    by = {}
    if st is not None:
        for k, name in enumerate(STATES):
            sel = test & (st == k)
            by[name] = {"days": int(sel.sum()),
                        "rank_ic_mean": float(np.nanmean(ric[sel])) if np.isfinite(ric[sel]).any() else np.nan,
                        "ls_mean": float(np.nanmean(ls[sel])) if np.isfinite(ls[sel]).any() else np.nan}
    out["by_regime"] = by
    if run_portfolio is not None:
        out["portfolio"] = run_portfolio(score, cfg)
    out["_ls"] = np.where(test, ls, np.nan)
    return out


def cost_model():
    """组合引擎（Engine2 默认 ExecConfig）的交易成本口径（D-SO2-3：报告写明）。全为 0 时报错停下（裁定：默认没计成本就停）。"""
    from vinf.bt import engine2 as EG
    c = EG.ExecConfig()
    out = {"commission": EG.FEE, "commission_min_yuan": EG.COMM_MIN, "commission_side": "买卖双边",
           "stamp_sell_before_" + EG.STAMP_SPLIT: 0.001, "stamp_sell_from_" + EG.STAMP_SPLIT: 0.0005,
           "transfer_before_" + EG.TRANS_SPLIT: 0.00002, "transfer_from_" + EG.TRANS_SPLIT: 0.00001,
           "slippage_each_side": c.slip, "constant_fees": c.constant_fees}
    for side, d in (("buy", "20220104"), ("sell", "20231229")):
        st, tr = EG.fees_at(d, side)
        if side == "sell" and st <= 0:
            raise RuntimeError("组合引擎默认没有计印花税：停下报告（D-SO2-3）")
    if EG.FEE <= 0 or c.slip <= 0:
        raise RuntimeError("组合引擎默认没有计佣金或滑点：停下报告（D-SO2-3）")
    return out


def size_pctl(base, U):
    """每天股票池内 log 总市值的截面百分位（0..1）。"""
    mv = np.asarray(base["total_mv"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lm = np.where(U & (mv > 0), np.log(mv), np.nan)
    return pd.DataFrame(lm).rank(axis=1, pct=True).to_numpy(dtype=float, copy=True)


def default_portfolio(base):
    """R2 PortfolioEngine（默认执行口径：主板、t+1 开盘先卖后买、开盘涨停不买），测试段的年化收益、最大回撤、换手。"""
    from .portfolio_engine import PortfolioEngine, PortfolioConfig, metrics
    from vinf.bt.engine2 import ExecConfig
    d = np.asarray(E.norm_dates(base["dates"]), dtype=object)
    s0 = int(np.searchsorted(d, FIRST_TEST))
    s1 = int(np.searchsorted(d, LAST_TEST, side="right"))
    pct = size_pctl(base, E.default_universe(base))
    code_j = {str(c): j for j, c in enumerate(base["codes"])}

    def run(score, cfg):
        if cfg.K > 10:
            raise ValueError("最多持有 10 只")
        eng = PortfolioEngine(base, ExecConfig(), PortfolioConfig())
        _, nav, trades = eng.run(score, int(cfg.H), int(cfg.K), "main", start_offset=s0)
        m = metrics(nav, eng.cfg.capital, None, None, start=s0, end=s1)
        # 每笔持仓只算一次：Engine2 买入时记一条 kind="buy"（sell_t = −1）、卖出时再记一条，按 (代码, 买入日) 合并
        pos = {}
        for x in trades:
            key = (str(x.get("code"))[:6], int(x.get("buy_t", -1)))
            st = int(x.get("sell_t", -1))
            pos[key] = max(pos.get(key, -1), st)
        # 换手：测试段每次调仓平均买入只数 / K
        n_reb = len(range(s0, min(s1, base["T"] - 1), int(cfg.H)))
        buys = sum(1 for (_, bt) in pos if s0 <= bt < s1)
        m["turnover"] = buys / (n_reb * cfg.K) if n_reb else np.nan
        # 市值暴露（D-SO2-3，描述性）：测试段每天持仓股票的 log 总市值截面百分位的平均（持有日 = 买入日之后到卖出日）
        held = np.zeros(pct.shape, bool)
        for (code, bt), st in pos.items():
            j = code_j.get(code)
            if j is None:
                continue
            lo, hi = max(bt + 1, s0), min(s1 if st < 0 else st + 1, s1)
            if hi > lo:
                held[lo:hi, j] = True
        v = np.where(held, pct, np.nan)
        m["size_pctl_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        return {k: m.get(k) for k in ("ann_return", "sharpe", "max_dd", "turnover", "days", "size_pctl_mean")}
    return run


RECHECK_TOL = 1e-9
CONST_DAY_SHARE = 0.99
CONST_NOTE = "系数全为 0，分数为常数，无信息量"


def constant_diag(cfg, score, U, nonzero):
    """D-SO2-6 的机械标准：训练窗口内全部系数都是 0（每个窗口的非零系数个数都为 0），或测试期内超过 99% 的交易日
    分数横截面标准差为 0。返回诊断 dict（只是诊断信息，不算试验）。ew / hier_ew 没有训练出的系数，nonzero 为空。"""
    days = zero = 0
    for t in range(score.shape[0]):
        x = score[t][U[t] & np.isfinite(score[t])]
        if len(x) < 2:
            continue
        days += 1
        zero += int(np.std(x) == 0)
    share = zero / days if days else np.nan
    all_zero = bool(nonzero) and all(n == 0 for n in nonzero)
    flag = all_zero or (days > 0 and share > CONST_DAY_SHARE)
    return {"nonzero_coef_per_window": list(nonzero), "nonzero_min": min(nonzero) if nonzero else None,
            "nonzero_max": max(nonzero) if nonzero else None, "zero_std_day_share": share,
            "constant_score": bool(flag), "note": CONST_NOTE if flag else ""}


def ledger_rank_ic(path, fam, key="rank_ic_mean"):
    """台账里本阶段已登记（source = research）的配置 → 登记的指标（默认 rank IC 均值，按登记顺序）。"""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("params", {}).get("family") == fam and r.get("source", "research") == "research":
                v = r["metrics"].get(key)
                out[r["factor"]] = np.nan if v is None else float(v)
    return out


def _mark_recheck(path, fam, cid, logged, got, by_sharpe=None):
    """D-SO2-5：复算核对通过后，在台账末尾追加一条标记行（source = recheck，n_configs = 0，不计试验；原记录不改）。"""
    from vinf.timeutil import now_cn
    rec = {"ts": now_cn().strftime("%F %T"), "study": "combo_recheck", "factor": cid,
           "params": {"family": fam, "n_configs": 0}, "range": [FIRST_TEST, LAST_TEST],
           "metrics": {"value_logged": logged, "value_recomputed": got, "abs_diff": abs(got - logged),
                       "compared": "rank_ic_mean" if not by_sharpe else "ls_sharpe_ann（rank IC 两边都是 NaN，D-SO2-6）"},
           "note": "已复算、结果一致（D-SO2-5）", "source": "recheck", "for_tuning": False}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_combo(base, feats, cats, *, trials_path, regime_labels=None, configs=None, run_portfolio="default",
              prereg=None, start_order=longrun.START_ORDER, progress_path=None, release_feats=False,
              resume=None):
    """feats：{名字: 带方向的特征网格（方向已乘好）}；cats：{名字: 类别}。configs 默认 = grid()。
    先核对本阶段上限，再逐个配置训练、打分、评估，各登记 1 次试验；最后 PBO（CSCV）与 DSR。
    D-SO2-5：台账里已登记过的配置（中断前算完的）复算、核对 rank IC 与登记值差异 < RECHECK_TOL，不另计试验，通过后追加
    “已复算、结果一致”标记行；对不上直接报错停下。progress_path：每个配置算完立即追加一行结果（中断也不丢已完成的配置）。
    release_feats=True：建好张量后清空 feats（省内存；调用方不能再用这个 dict）。
    D-SO2-6：核对时台账值与复算值都是 NaN、且复算的逐日多空 Sharpe 与台账差异 < 1e-9，也算一致；每个配置输出非零系数个数与
    分数恒定的机械判定（constant_diag）。resume：{cid: 已保存的结果}（中断前已复算核对并写出的配置），直接沿用、不重算。"""
    configs = grid() if configs is None else configs
    fam = longrun.family("combo")
    logged = ledger_rank_ic(trials_path, fam)
    logged_sr = ledger_rank_ic(trials_path, fam, key="ls_sharpe_ann")
    resume = resume or {}
    done = [c.cid for c in configs if c.cid in logged]
    if done != [c.cid for c in configs[:len(done)]] or set(logged) - set(done):
        raise RuntimeError("台账里已登记的组合配置不是网格的前缀（顺序或内容不一致）：停下报告")
    used_before = longrun.check_stage(trials_path, "combo", len(configs) - len(done))
    d = E.norm_dates(base["dates"])
    if d[-1] > LAST_TEST:
        raise PermissionError(f"base 的日期越过 {LAST_TEST}（S10）")
    U = E.default_universe(base)
    names = list(feats)
    X, _ = build_tensor(feats, U)
    if release_feats:
        feats.clear()
    cat_list = [cats[n] for n in names]
    Y = targets(base, U)
    fwd = {h: E.forward_returns(base, h, seal_to=LAST_TEST) for h in (1, 5, 10, 20)}
    fwd1 = fwd[1]
    st = None if regime_labels is None else state_codes(regime_labels, base["T"])
    costs = cost_model()
    rp = default_portfolio(base) if run_portfolio == "default" else run_portfolio
    res = {"family": fam, "start_order": start_order, "auth": longrun.AUTH, "prereg": prereg,
           "used_before": used_before, "features": names, "n_configs": len(configs), "configs": {},
           "cost_model": costs, "rechecked": [], "registered": []}
    res["resumed"] = []
    for cfg in configs:
        if cfg.cid in resume:                                  # D-SO2-6 第 3 条：前 35 个已核对、已标记，沿用
            r = dict(resume[cfg.cid])
            r["_ls"] = np.array([np.nan if v is None else v for v in r["_ls"]], float)
            dg = dict(r.get("diag") or {"constant_score": False, "note": "", "nonzero_coef_per_window": None})
            dg["resumed_without_recompute"] = True
            r["diag"] = dg
            res["configs"][cfg.cid] = r
            res["resumed"].append(cfg.cid)
            continue
        nonzero = []
        score = score_config(cfg, X, cat_list, Y, U, base["dates"], st, diag=nonzero)
        r = evaluate_config(cfg, score, base, U, fwd, fwd1, st, rp)
        r["config"] = cfg.as_dict()
        r["diag"] = constant_diag(cfg, score, U, nonzero)
        if cfg.cid in logged:
            lv, got = logged[cfg.cid], r["rank_ic_mean"]
            lv_nan = lv is None or not np.isfinite(lv)
            got_nan = got is None or not np.isfinite(got)
            if lv_nan and got_nan:                              # D-SO2-6 第 1 条：两边都是 NaN → 看逐日多空 Sharpe
                ls_l, ls_g = logged_sr.get(cfg.cid), r["ls_sharpe_ann"]
                ok = ls_l is not None and ls_g is not None and np.isfinite(ls_l) and np.isfinite(ls_g) \
                    and abs(ls_g - ls_l) < RECHECK_TOL
                if not ok:
                    raise RuntimeError(f"复算不一致：{cfg.cid} rank IC 两边都是 NaN，但逐日多空 Sharpe 台账 = {ls_l}，"
                                       f"复算 = {ls_g}（D-SO2-6：停下报告）")
                _mark_recheck(trials_path, fam, cfg.cid, ls_l, ls_g, by_sharpe=True)
            elif lv_nan or got_nan or abs(got - lv) >= RECHECK_TOL:
                raise RuntimeError(f"复算不一致：{cfg.cid} 台账 rank IC = {lv}，复算 = {got}（D-SO2-5：停下报告）")
            else:
                _mark_recheck(trials_path, fam, cfg.cid, lv, got)
            res["rechecked"].append(cfg.cid)
        else:
            trials.register("combo", fam, cfg.cid, {**cfg.as_dict(), "prereg": prereg}, FIRST_TEST, LAST_TEST,
                            {k: r[k] for k in ("rank_ic_mean", "rank_ic_t", "ls_sharpe_ann")}, note="combo",
                            _fallback_path=trials_path)
            res["registered"].append(cfg.cid)
        res["configs"][cfg.cid] = r
        if progress_path:
            from .research_pipeline import _clean
            with open(progress_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(_clean({"cid": cfg.cid, **{k: v for k, v in r.items() if k != "_ls"},
                                            "_ls": r["_ls"].tolist()}), ensure_ascii=False, allow_nan=False) + "\n")
    finalize(res, trials_path)
    return res


def _ledger_total(path):
    from .w3 import ledger_total
    return ledger_total(path)


def finalize(res, trials_path):
    """PBO（全部配置的逐日多空，CSCV 10 段）、DSR（N = 累计试验数）、最优配置与封存段候选（预登记第 5 节的规则）。"""
    cids = list(res["configs"])
    L = np.vstack([res["configs"][c]["_ls"] for c in cids]).T            # (T, C)
    keep = np.isfinite(L).all(axis=1)
    M = L[keep]
    if M.shape[0] >= 20 and M.shape[1] >= 2:
        pbo, det = overfit.pbo_cscv(M, n_blocks=10)
        res["pbo"] = {"pbo": float(pbo), "days": int(M.shape[0]), "detail": {k: v for k, v in det.items()
                                                                              if k in ("n_splits", "lambda_median")}}
    else:
        res["pbo"] = {"pbo": np.nan, "days": int(M.shape[0])}
    srs = np.array([overfit.sharpe(L[keep, i]) / np.sqrt(243) if keep.sum() > 2 else np.nan for i in range(len(cids))])
    var_sr = float(np.nanvar(srs, ddof=1)) if np.isfinite(srs).sum() > 1 else np.nan
    n_total = _ledger_total(trials_path)
    res["dsr_n"], res["var_sr_trials"] = n_total, var_sr

    def key(c):
        if (res["configs"][c].get("diag") or {}).get("constant_score"):
            return -np.inf                                   # D-SO2-6：分数恒定的配置计入 PBO，但不能当候选（机械标准）
        p = res["configs"][c].get("portfolio") or {}
        v = p.get("sharpe")
        return v if v is not None and np.isfinite(v) else -np.inf
    ranked = sorted(cids, key=key, reverse=True)
    best = ranked[0] if ranked and np.isfinite(key(ranked[0])) else None
    res["best"] = best
    if best is not None and np.isfinite(var_sr):
        x = L[keep, cids.index(best)]
        res["best_dsr"], _ = overfit.deflated_sharpe(x, max(n_total, 2), var_sr)
    else:
        res["best_dsr"] = np.nan
    fam_of = lambda c: ("lgbm" if res["configs"][c]["config"]["method"] == "lgbm" else      # noqa: E731
                        "hier" if res["configs"][c]["config"]["method"].startswith("hier") else "linear")
    cands, seen = [], set()
    for c in ranked:
        if not np.isfinite(key(c)):
            break
        if fam_of(c) in seen:
            continue
        cands.append(c)
        seen.add(fam_of(c))
        if len(cands) == 3:
            break
    res["candidates"] = cands
    res["constant_configs"] = [c for c in cids if (res["configs"][c].get("diag") or {}).get("constant_score")]
    for c in cids:
        res["configs"][c].pop("_ls", None)
    return res


def to_markdown(res):
    def f(v, k=4):
        return "—" if v is None or not isinstance(v, (int, float)) or not np.isfinite(v) else f"{v:.{k}f}"
    L = [f"# 组合网格（family={res['family']}，开工令 {res['start_order']}，{res['auth']}）", "",
         f"- 预登记：{res.get('prereg') or '—'}；配置 {res['n_configs']} 个（每个 1 次试验）；特征 {len(res['features'])} 个",
         f"- 测试段 {FIRST_TEST}..{LAST_TEST}，季度滚动、扩展窗口（{TRAIN_FROM} 起），purge + embargo {EMBARGO} 行",
         f"- PBO（CSCV，全部配置的逐日多空）= {f(res['pbo']['pbo'], 3)}；DSR 的 N = 累计试验数 {res['dsr_n']}",
         f"- 最优配置（按组合年化 Sharpe）：{res['best']}；DSR = {f(res.get('best_dsr'), 3)}。"
         "**最优配置在 2022–2023 的表现是挑选用的，不是独立证据。**",
         f"- 封存段候选（最多 3 个，每个方法族至多 1 个）：{', '.join(res['candidates']) or '无'}",
         "- 只报原始统计量；结论由审查方裁定。",
         "- 组合输入没有 e10_seal_ratio：它是按事件研究口径检验的稀疏事件特征（只在涨停股上有值），没有逐日全截面的连续分数，"
         "按 COMBO_PREREG 第 2 节不进组合网格，只在总表里报告（D-SO2-5 第 6 条）。",
         "- 交易成本（Top-K 组合，Engine2 默认口径，D-SO2-3）：" + "，".join(f"{k} = {v}" for k, v in res.get("cost_model", {}).items())
         + "。逐日多空（前后各 10%）是不计成本的毛收益。",
         "- 市值暴露（描述性）：持仓平均市值分位 = 测试段每天持仓股票 log 总市值的池内百分位的平均（0.5 = 中性）；"
         "市值中性 rank IC = 分数逐日对 log 总市值回归取残差后的 rank IC。", "",
         "- 分数恒定（D-SO2-6 机械标准：训练窗口内全部系数为 0，或测试期 > 99% 的交易日分数截面标准差为 0）的配置标注“"
         + CONST_NOTE + "”：计入 PBO，不能当最优配置或候选。非零系数个数是各训练窗口的最小–最大（诊断信息，不算试验）；"
         "“沿用”= 中断前已复算核对的配置，按裁定不重算，没有这项诊断。"
         + (f"本次分数恒定的配置：{', '.join(res.get('constant_configs') or []) or '无'}。" if "constant_configs" in res else ""), "",
         "| 配置 | IC | rank IC | rank IC t | 市值中性 rank IC | 多空年化 | 多空 Sharpe | Top-K 年化 | 最大回撤 | 换手 | 持仓市值分位 | 容量（万元） | 非零系数 | 分数恒定 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in res["configs"].items():
        p = r.get("portfolio") or {}
        cap = r.get("capacity_yuan")
        L.append(f"| {c} | {f(r['ic_mean'])} | {f(r['rank_ic_mean'])} | {f(r['rank_ic_t'], 2)} | "
                 f"{f(r.get('rank_ic_size_neutral'))} | {f(r['ls_ann_mean'], 3)} | "
                 f"{f(r['ls_sharpe_ann'], 2)} | {f(p.get('ann_return'), 3)} | {f(p.get('max_dd'), 3)} | "
                 f"{f(p.get('turnover'), 2)} | {f(p.get('size_pctl_mean'), 3)} | "
                 f"{f(cap / 1e4 if cap is not None and np.isfinite(cap) else np.nan, 0)} | {_nz(r)} | "
                 f"{(r.get('diag') or {}).get('note') or ''} |")
    if res.get("candidates"):
        L += ["", "## 封存段候选（D-SO2-5 第 7 条：市值暴露、扣费后收益、换手；2022–2023 的数字用于挑选，不是独立证据）", "",
              "| 候选 | 方法族 | Top-K 年化（扣费） | Top-K 年化 Sharpe | 最大回撤 | 换手 | 持仓市值分位 | rank IC | 市值中性 rank IC |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in res["candidates"]:
            r = res["configs"][c]
            p = r.get("portfolio") or {}
            m = r["config"]["method"]
            famname = "LightGBM" if m == "lgbm" else "分层" if m.startswith("hier") else "线性"
            L.append(f"| {c} | {famname} | {f(p.get('ann_return'), 3)} | {f(p.get('sharpe'), 2)} | {f(p.get('max_dd'), 3)} | "
                     f"{f(p.get('turnover'), 2)} | {f(p.get('size_pctl_mean'), 3)} | {f(r['rank_ic_mean'])} | "
                     f"{f(r.get('rank_ic_size_neutral'))} |")
    if res["configs"] and next(iter(res["configs"].values())).get("by_regime"):
        L += ["", "## 按 R3 状态（rank IC 均值 / 逐日多空均值，描述性）", "",
              "| 配置 | " + " | ".join(STATES) + " |", "|---|" + "---|" * len(STATES)]
        for c, r in res["configs"].items():
            L.append(f"| {c} | " + " | ".join(
                f"{f(r['by_regime'][s]['rank_ic_mean'])} / {f(r['by_regime'][s]['ls_mean'], 5)}（{r['by_regime'][s]['days']} 天）"
                for s in STATES) + " |")
    return "\n".join(L) + "\n"


def _nz(r):
    d = r.get("diag") or {}
    if d.get("resumed_without_recompute"):
        return "沿用"
    lo, hi = d.get("nonzero_min"), d.get("nonzero_max")
    return "—" if lo is None else (str(lo) if lo == hi else f"{lo}–{hi}")


def save(res, out_dir):
    from .research_pipeline import _clean
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "COMBO.md"), "w", encoding="utf-8") as fh:
        fh.write(to_markdown(res))
    with open(os.path.join(out_dir, "combo.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean(res), fh, ensure_ascii=False, indent=1, allow_nan=False)
