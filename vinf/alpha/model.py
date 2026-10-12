# -*- coding: utf-8 -*-
"""W3 组合模型：等权（L1）→ 岭回归（L2）→ 可选 LightGBM（L3）。

纪律（MODEL_PROTOCOL 的代码化）：
1. 只做滚动（扩展窗口）训练：训练段永远在测试段之前。
2. 清洗（purge）：训练样本 t 的标签用到 t+1+h 日的开盘价，必须早于测试段起点 s 的
   成交日 s+1，所以训练只用 t ≤ s-h-2 的行（purge = h+1 行，再多留 1 行余量）。
3. 测试段默认不得晚于 20231229（S10 封存线）。要预测 2024 年以后，必须显式传
   holdout_family，并通过 vinf.research.protocol.check_holdout_access（一次性）。
4. 输入特征逐日做截面排名，缩放到 [-0.5, 0.5]；缺失记 0（中性）。
5. 标签 = 远期收益的截面排名（同样缩放），对异常值稳健。
6. C5：可选特征中性化（行业、市值，逐日截面回归取残差，只用当天截面）；
   岭回归 alpha 用嵌套滚动选择（只在外层训练段内部切出验证段，绝不看测试段）；
   每个滚动块输出特征重要性与顶部分组换手。
"""
import numpy as np
import pandas as pd

from .evaluate import forward_returns, default_universe, rank_ic_series, norm_dates

SEAL3_TO = "20231229"


# ---------- 预处理 ----------
def cs_rank(x, universe):
    """逐日截面排名 → [-0.5, 0.5]；股票池外与缺失为 NaN。"""
    v = np.where(universe, x, np.nan)
    r = pd.DataFrame(v).rank(axis=1, pct=True).to_numpy()
    return r - 0.5


NEUTRALIZE_OPTIONS = (None, "size", "industry", "industry+size")


def neutralize(x, universe, *, how, mv=None, industry=None, min_n=30):
    """逐日截面中性化：在股票池内把 x 对 [常数, log 总市值, 行业哑变量] 回归，返回残差（池外 NaN）。
    只用第 t 天的截面，不跨日（截断一致）。industry：(T, N) 或 (N,)，缺失为 -1/NaN（这些股票不参与）。"""
    if how not in NEUTRALIZE_OPTIONS or how is None:
        raise ValueError(f"neutralize 只能是 {NEUTRALIZE_OPTIONS[1:]}")
    x = np.asarray(x, float)
    T, N = x.shape
    use_size = "size" in how
    use_ind = "industry" in how
    if use_size and mv is None:
        raise ValueError("市值中性化需要 mv（total_mv）")
    if use_ind and industry is None:
        raise ValueError("行业中性化需要 industry 标签")
    ind = None
    if use_ind:
        ind = np.asarray(industry, dtype=float)
        ind = np.broadcast_to(ind, (T, N)) if ind.ndim == 1 else ind
    out = np.full((T, N), np.nan)
    for t in range(T):
        m = universe[t] & np.isfinite(x[t])
        cols = [np.ones(N)]
        if use_size:
            lmv = np.log(np.where(np.asarray(mv[t], float) > 0, mv[t], np.nan))
            m &= np.isfinite(lmv)
            cols.append(lmv)
        if use_ind:
            lab = ind[t]
            m &= np.isfinite(lab) & (lab >= 0)
            for g in np.unique(lab[m])[1:]:                 # 第一类作基准，避免共线
                cols.append((lab == g).astype(float))
        if m.sum() < max(min_n, len(cols) + 2):
            continue
        A = np.column_stack(cols)[m]
        beta, *_ = np.linalg.lstsq(A, x[t, m], rcond=None)
        out[t, m] = x[t, m] - A @ beta
    return out


def build_tensor(feats: dict, universe, *, neutralize_how=None, mv=None, industry=None):
    """返回 X (T, N, K) float32 与特征名列表；缺失填 0。预分配后逐个填入，避免 np.stack 的双倍峰值。
    neutralize_how：None / "size" / "industry" / "industry+size"，先中性化再做截面排名。"""
    names = list(feats)
    T, N = universe.shape
    X = np.empty((T, N, len(names)), np.float32)
    for k, n in enumerate(names):
        f = feats[n]
        if neutralize_how:
            f = neutralize(f, universe, how=neutralize_how, mv=mv, industry=industry)
        X[:, :, k] = np.nan_to_num(cs_rank(f, universe), nan=0.0)
    return X, names


def target(base, h, universe, seal_to=SEAL3_TO):
    return cs_rank(forward_returns(base, h, seal_to=seal_to), universe)


# ---------- 切分 ----------
def walk_forward_blocks(dates, h, first_test="20220104", block_days=60,
                        last_test=SEAL3_TO, min_train_days=243):
    """返回 [(train_end_excl, test_start, test_end_excl)] 的行号三元组。
    train 行 = [0, test_start - h - 2]（含）；test 行 = [test_start, test_end_excl)。"""
    d = norm_dates(dates)
    T = len(d)
    s = next((i for i, x in enumerate(d) if x >= first_test), T)
    last = max([i for i, x in enumerate(d) if x <= last_test] or [-1])
    blocks = []
    while s <= last:
        e = min(s + block_days, last + 1)
        tr_end = s - h - 1          # 不含：训练行 < tr_end
        if tr_end >= min_train_days:
            blocks.append((tr_end, s, e))
        s = e
    return blocks


def _guard_dates(dates, blocks, holdout_family):
    d = norm_dates(dates)
    last = max(d[e - 1] for _, _, e in blocks) if blocks else ""
    if last > SEAL3_TO:
        if not holdout_family:
            raise PermissionError(
                f"测试段延伸到 {last}，超过 S10 封存线 {SEAL3_TO}；"
                f"必须传 holdout_family 并通过注册表（一次性）")
        from vinf.research.protocol import check_holdout_access
        check_holdout_access(str(holdout_family))


# ---------- 模型 ----------
class EqualWeight:
    """L1：方向 = 训练段平均 IC 的符号（或事先给定的 sign_prior），等权相加。"""
    level = "L1"

    def __init__(self, sign_prior=None):
        self.sign_prior = sign_prior or {}

    def fit(self, X, y, names):
        w = []
        for k, n in enumerate(names):
            sp = self.sign_prior.get(n, 0)
            if sp:
                w.append(float(sp))
            else:
                xi, yi = X[:, k], y
                c = np.corrcoef(xi, yi)[0, 1] if np.std(xi) > 0 else 0.0
                w.append(float(np.sign(c)) if np.isfinite(c) else 0.0)
        self.w = np.array(w) / max(len(w), 1)
        return self

    def predict(self, X):
        return X @ self.w


class Ridge:
    """L2：截面排名特征上的岭回归（闭式解，不依赖 sklearn）。"""
    level = "L2"

    def __init__(self, alpha=0.01):
        # 目标函数：||y - Xw||² + alpha·n·||w||²（按样本数缩放，和训练段长短无关）
        self.alpha = float(alpha)

    def fit(self, X, y, names):
        X = X.astype(np.float64)
        K = X.shape[1]
        A = X.T @ X + self.alpha * len(y) * np.eye(K)
        self.w = np.linalg.solve(A, X.T @ y.astype(np.float64))
        return self

    def predict(self, X):
        return X @ self.w


class LGBM:
    """L3：可选。设备上没装 lightgbm 时，构造即报错（不会静默退回）。"""
    level = "L3"

    def __init__(self, **params):
        import lightgbm as lgb   # noqa: F401
        self.params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15,
                           min_child_samples=500, subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=10.0, verbose=-1)
        self.params.update(params)

    def fit(self, X, y, names):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(**self.params).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def _stack_rows(X, Y, U, rows):
    xs, ys = [], []
    for t in rows:
        m = U[t] & np.isfinite(Y[t])
        if m.sum() < 50:
            continue
        xs.append(X[t, m])
        ys.append(Y[t, m])
    if not xs:
        return np.zeros((0, X.shape[2])), np.zeros(0)
    return np.vstack(xs), np.concatenate(ys)


RIDGE_ALPHAS = (0.001, 0.01, 0.1, 1.0)


def select_ridge_alpha(X, Y, universe, tr_end, h, alphas=RIDGE_ALPHAS, step=None,
                       val_days=120, min_inner_days=120):
    """嵌套滚动选 alpha：只用外层训练段 [0, tr_end) 的行。
    验证行 = [tr_end - val_days, tr_end)；内层训练行 < 验证起点 - h - 1（清洗，标签不跨进验证段）。
    指标 = 验证行上逐日 IC 的均值；并列时取较大的 alpha（更保守的收缩）。
    返回 (alpha, {alpha: 验证 IC})；内层样本不够时返回 (最大 alpha, {})。"""
    step = step or h
    v0 = tr_end - val_days
    inner_end = v0 - h - 1
    if inner_end < min_inner_days:
        return max(alphas), {}
    Xt, yt = _stack_rows(X, Y, universe, list(range(0, inner_end, step)))
    if len(yt) < 1000:
        return max(alphas), {}
    scores = {}
    for a in alphas:
        w = Ridge(a).fit(Xt, yt, None).w
        ics = []
        for t in range(v0, tr_end):
            m = universe[t] & np.isfinite(Y[t])
            if m.sum() < 50:
                continue
            p = X[t, m] @ w
            if np.std(p) > 0:
                ics.append(pd.Series(p).corr(pd.Series(Y[t, m]), method="spearman"))
        scores[a] = float(np.nanmean(ics)) if ics else np.nan
    finite = {a: v for a, v in scores.items() if np.isfinite(v)}
    if not finite:
        return max(alphas), scores
    best = max(finite.values())
    return max(a for a, v in finite.items() if v >= best - 1e-12), scores


def importance(mdl, names):
    """特征重要性：线性模型 = |权重| 归一化（输入都是同尺度的截面排名）；LightGBM = 分裂增益归一化。"""
    if hasattr(mdl, "w"):
        v = np.abs(np.asarray(mdl.w, float))
    elif hasattr(mdl, "m") and hasattr(mdl.m, "feature_importances_"):
        v = np.asarray(mdl.m.feature_importances_, float)
    else:
        return {}
    s = v.sum()
    return {n: float(x / s) if s > 0 else 0.0 for n, x in zip(names, v)}


def top_turnover(score, universe, rows, q=0.1):
    """顶部分组换手：相邻两个调仓日（rows）里，分数前 q 的股票集合被替换的比例的均值。"""
    prev, tos = None, []
    for t in rows:
        s = np.where(universe[t], score[t], np.nan)
        ok = np.isfinite(s)
        if ok.sum() < 10:
            continue
        k = max(1, int(round(ok.sum() * q)))
        cur = set(np.argsort(-np.where(ok, s, -np.inf))[:k].tolist())
        if prev is not None:
            tos.append(1.0 - len(cur & prev) / max(len(cur), 1))
        prev = cur
    return float(np.mean(tos)) if tos else np.nan


def walk_forward_predict(base, feats: dict, model_factory, h=10, universe=None,
                         first_test="20220104", block_days=60, last_test=SEAL3_TO,
                         train_step=None, holdout_family=None, neutralize_how=None,
                         industry=None, ridge_alphas=None, family=None, _trials_path=None):
    """滚动训练并预测。返回 (score (T,N)，测试段内有值，其余 NaN；meta)。
    train_step：训练样本每隔几天取一行，默认 = h（减少重叠标签的冗余）。
    neutralize_how / industry：特征中性化选项（见 neutralize）。默认不做行业中性化：industry 必须由调用方显式传入，
    不会自动取 base["sw_l1"]——本机证实 sw_l1 只有当前截面（out_date 全空，2021 年以前按 2021 版回填），
    不是 PIT（D-C8-5）。neutralize_how 含 industry 却没传 industry 时直接报错。
    ridge_alphas：给了就对每个滚动块做嵌套选择（select_ridge_alpha），model_factory 必须接受 alpha 参数
    （如 Ridge）；选中的 alpha 与各 alpha 的验证 IC 记在 meta。
    family：必填（S10 切分与试验预算的依据），每次调用都登记 trials.register
    （一条记录，n_configs = alpha 网格大小）；不传直接报错。
    每个块的 meta 另有 importance（特征重要性）和 turnover（测试段内每 h 天的顶部 10% 换手）。"""
    if not family:
        raise ValueError("walk_forward_predict 需要显式传 family（S10、试验登记）")
    universe = default_universe(base) if universe is None else universe
    dates = base["dates"]
    blocks = walk_forward_blocks(dates, h, first_test, block_days, last_test)
    _guard_dates(dates, blocks, holdout_family)
    if neutralize_how and "industry" in neutralize_how and industry is None:
        raise ValueError("行业中性化需要显式传 industry；base['sw_l1'] 是当前截面、不是 PIT，"
                         "不会自动使用（D-C8-5）")
    X, names = build_tensor(feats, universe, neutralize_how=neutralize_how,
                            mv=base.get("total_mv"), industry=industry)
    Y = target(base, h, universe, seal_to=None if holdout_family else SEAL3_TO)
    step = train_step or h
    score = np.full(universe.shape, np.nan)
    meta = []
    for tr_end, s, e in blocks:
        rows = list(range(0, tr_end, step))
        Xt, yt = _stack_rows(X, Y, universe, rows)
        if len(yt) < 1000:
            continue
        sel = None
        if ridge_alphas:
            alpha, val = select_ridge_alpha(X, Y, universe, tr_end, h, alphas=tuple(ridge_alphas),
                                            step=step)
            mdl = model_factory(alpha=alpha).fit(Xt, yt, names)
            sel = {"alpha": alpha, "val_ic": val}
        else:
            mdl = model_factory().fit(Xt, yt, names)
        for t in range(s, e):
            m = universe[t]
            if m.any():
                score[t, m] = mdl.predict(X[t, m])
        meta.append({"train_rows": f"0..{tr_end - 1}", "test": f"{dates[s]}..{dates[e - 1]}",
                     "n_train": int(len(yt)), "level": getattr(mdl, "level", "?"),
                     "weights": getattr(mdl, "w", np.array([])).round(5).tolist(),
                     "importance": importance(mdl, names),
                     "turnover": top_turnover(score, universe, list(range(s, e, h))),
                     "ridge_selection": sel})
    out_meta = {"blocks": meta, "features": names, "h": h, "neutralize": neutralize_how}
    from . import trials
    trials.register("walk_forward", family, "+".join(names),
                    {"h": h, "neutralize": neutralize_how,
                     "ridge_alphas": list(ridge_alphas or [])},
                    dates[0], dates[blocks[-1][2] - 1] if blocks else dates[-1],
                    {"n_blocks": len(meta)}, n_configs=len(ridge_alphas or [1]),
                    _fallback_path=_trials_path)
    return score, out_meta


def oos_ic(base, score, h, universe=None, seal_to=SEAL3_TO):
    """测试段上的逐日 IC（用于层级升级比较）。出场日超过 seal_to 的标签为 NaN，
    防止 2023 年末的决策用 2024 年的价格打分。"""
    universe = default_universe(base) if universe is None else universe
    return rank_ic_series(score, forward_returns(base, h, seal_to=seal_to), universe)


def upgrade_ok(ic_lower, ic_upper, min_gain=0.005, t_min=2.0, h=10):
    """层级升级规则（事先固定）：上一级的测试段 IC 均值至少高 min_gain，
    并且两者之差的保守 t（见 evaluate.conservative_t）≥ t_min。"""
    from .evaluate import conservative_t
    d = np.asarray(ic_upper, float) - np.asarray(ic_lower, float)
    if np.isfinite(d).sum() < 20:
        return False, {"reason": "样本不足"}
    gain, t = float(np.nanmean(d)), float(conservative_t(d, h))
    return (gain >= min_gain and t >= t_min), {"gain": gain, "t_nw": t}
