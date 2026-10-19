# -*- coding: utf-8 -*-
"""三个封存段候选的因子权重描述（设计期快照 2022–2023，描述性，不登记试验，不改 combo.py）。

    python scripts/candidate_weights.py --data snapshot:<v2 快照> --trials <台账> --w3 <w3.json> --lib-w3 <lib_w3.json>
                                        --combo <combo.json> --out docs/SO-20261012-02/CANDIDATE_WEIGHTS.md

- 用与第五阶段相同的代码重算候选（combo.score_config，d039eb3），运行时临时包一层 Linear.fit / LGB.fit / _fit_predict，
  只记录每个训练窗口拟合出的模型（不改任何计算）；重算的 rank IC 与台账差异 < 1e-9 才输出，对不上就报错停下。
- 线性（①）：每个窗口的系数（输入是截面排名、方向已乘入，系数可直接比大小）；分层（③）：每个窗口的类间系数，
  以及折算到单个因子的等效系数（类分数 = 类内等权平均，所以因子等效系数 = 类系数 / 类内因子数）；
  LightGBM（②）：每个窗口的 gain 特征重要性（窗口内归一成占比）。
- 类别汇总两种口径：模型用的分组（主特征按登记类别、库公式按出处，与分层方法的分组相同）和经济类别（库公式的 category）。
"""
import argparse
import contextlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TOL = 1e-9
TOP = 15


@contextlib.contextmanager
def capture_models():
    """记录每个训练窗口（测试季度）拟合出的模型。只包一层、不改计算；退出时还原。"""
    from vinf.alpha import combo as C
    rec, cur = [], {}
    of_fp, of_lin, of_lgb = C._fit_predict, C.Linear.fit, C.LGB.fit

    def fp(cfg, Xm, Y, U, rows, test_rows, *a, **k):
        cur["window"] = C.E.norm_dates(cur["dates"])[test_rows[0]] if test_rows else None
        return of_fp(cfg, Xm, Y, U, rows, test_rows, *a, **k)

    def lin(self, X, y):
        r = of_lin(self, X, y)
        rec.append((cur.get("window"), self))
        return r

    def lgb(self, X, y):
        r = of_lgb(self, X, y)
        rec.append((cur.get("window"), self))
        return r
    C._fit_predict, C.Linear.fit, C.LGB.fit = fp, lin, lgb
    try:
        yield rec, cur
    finally:
        C._fit_predict, C.Linear.fit, C.LGB.fit = of_fp, of_lin, of_lgb


def quarter_of(d):
    return f"{d[:4]}Q{(int(d[4:6]) - 1) // 3 + 1}"


def weights(base, feats, cats, econ, ledger, cids, release_feats=False):
    """对每个候选：重算分数、核对 rank IC，返回各窗口的权重表 {cid: {...}}。"""
    import numpy as np
    from vinf.alpha import combo as C
    U = C.E.default_universe(base)
    names = list(feats)
    X, _ = C.build_tensor(feats, U)
    if release_feats:
        feats.clear()
    cat_list = [cats[n] for n in names]
    Y = C.targets(base, U)
    d = np.asarray(C.E.norm_dates(base["dates"]), dtype=object)
    test = (d >= C.FIRST_TEST) & (d <= C.LAST_TEST)
    out = {"features": names, "cats": cat_list, "econ": [econ[n] for n in names], "candidates": {}}
    for cid in cids:
        cfg = next(c for c in C.grid() if c.cid == cid)
        with capture_models() as (rec, cur):
            cur["dates"] = base["dates"]
            score = C.score_config(cfg, X, cat_list, Y, U, base["dates"])
        fwd = C.E.forward_returns(base, cfg.label_h(), seal_to=C.LAST_TEST)
        got = float(np.nanmean(np.where(test, C._ic_series(score, fwd, U, "spearman"), np.nan)))
        if cid not in ledger or abs(got - ledger[cid]) >= TOL:
            raise RuntimeError(f"{cid}：重算 rank IC {got} 与台账 {ledger.get(cid)} 不一致，停下")
        nq = len(C.quarter_blocks(base["dates"]))
        if len(rec) != nq:
            raise RuntimeError(f"{cid}：记录到 {len(rec)} 个模型，应为 {nq} 个训练窗口")
        wins = [quarter_of(w) for w, _ in rec]
        if cfg.method == "lgbm":
            raw = np.array([m.m.feature_importance(importance_type="gain") for _, m in rec], float)
            kind, cols = "gain", names
        elif cfg.method.startswith("hier"):
            raw = np.array([m.w for _, m in rec], float)
            kind, cols = "hier", C._hier(X[:1], cat_list)[1]
        else:
            raw = np.array([m.w for _, m in rec], float)
            kind, cols = "linear", names
        out["candidates"][cid] = {"method": cfg.method, "strength": cfg.strength, "kind": kind, "windows": wins, "columns": list(cols),
                                  "raw": raw.tolist(), "rank_ic_check": got}
    return out


def per_factor(c, names, cats):
    """每个窗口每个因子的权重（线性 = 系数；分层 = 类系数 / 类内因子数；LightGBM = gain 占比）。(W, K)。"""
    import numpy as np
    raw = np.asarray(c["raw"], float)
    if c["kind"] == "gain":
        s = raw.sum(axis=1, keepdims=True)
        return np.where(s > 0, raw / np.where(s > 0, s, 1), 0.0)
    if c["kind"] == "hier":
        cnt = {g: sum(1 for x in cats if x == g) for g in c["columns"]}
        j = {g: i for i, g in enumerate(c["columns"])}
        return np.array([[row[j[cats[k]]] / cnt[cats[k]] for k in range(len(names))] for row in raw])
    return raw


def shares(W, groups, absval=True):
    """各组占比（每个窗口 Σ|w| 归一后按组求和，再对窗口取平均）。"""
    import numpy as np
    A = np.abs(W) if absval else W
    tot = A.sum(axis=1, keepdims=True)
    P = np.where(tot > 0, A / np.where(tot > 0, tot, 1), 0.0)
    gs = sorted(set(groups))
    return {g: float(P[:, [k for k, x in enumerate(groups) if x == g]].sum(axis=1).mean()) for g in gs}


def to_markdown(out, meta):
    import numpy as np
    names, cats, econ = out["features"], out["cats"], out["econ"]
    L = ["# 三个封存段候选的因子权重（描述性）", "",
         "- **只用设计期快照**（v2，2020–2023）；测试段 2022Q1..2023Q4 共 8 个季度训练窗口，与第五阶段完全相同（扩展窗口从 20200102 起，"
         "purge + embargo 5 行）。不登记试验；combo.py 与 PR #27 的冻结文件都没改。",
         "- 重算方法：运行时临时包一层 `Linear.fit` / `LGB.fit` / `_fit_predict`，只记录每个窗口拟合出的模型。三个候选重算的 rank IC "
         "与台账的差异都 < 1e-9，说明记录到的就是候选实际用的模型。",
         "- 输入是截面排名、方向（W3 / 库内 W3 定的）已乘入，所以线性系数可以直接比大小；**正系数 = 与事先方向一致**。",
         "- 窗口按测试季度命名：“2022Q1”= 用 2022Q1 开始前（purge 之前）的数据训练、给 2022Q1 打分的模型。",
         "- 类别有两种口径：**模型分组**（主特征按登记类别、库公式按出处 alpha101 / 158 / 191，与分层方法 ③ 的分组相同）和"
         "**经济类别**（库公式全部是 price_volume）。占比 = 每个窗口内 |权重| 归一后按组求和，再对 8 个窗口取平均。",
         "- **读系数时注意**：99 个输入之间有相关（同类的波动、换手、涨停类因子尤其如此），线性模型里单个因子的系数是在其他因子都在"
         "模型里时的偏效应，符号与它单独使用时的方向可以相反（下表“符号与事先方向一致的窗口”为 0 / 8 的就是这种情况），不能单独解读为"
         "该因子方向反了。LightGBM 的 gain 只表示分裂贡献，没有方向。",
         "- 只是描述，不是对因子或候选的判定；结论由审查方裁定。", "",
         f"数据：{meta['data']}；台账：{meta['trials']}（只读）。", ""]
    for cid, c in out["candidates"].items():
        W = per_factor(c, names, cats)
        wins = c["windows"]
        L += [f"## {cid}", ""]
        if c["kind"] == "gain":
            L += ["LightGBM 浅树。权重 = 每个窗口内各特征 gain 的占比（窗口内合计 = 1）；gain 是非负的，没有方向。", ""]
        elif c["kind"] == "hier":
            L += ["分层：类内等权 → 类间 Ridge α = 0.1。下面先列各窗口的**类间系数**，再列折算到单个因子的等效系数"
                  "（= 类系数 / 类内因子数；同一类内的因子等效系数相同）。", "",
                  "### 各窗口的类间系数", "",
                  "| 类别（因子数） | " + " | ".join(wins) + " | 平均 |", "|---|" + "---|" * (len(wins) + 1)]
            raw = np.asarray(c["raw"], float)
            for j, g in enumerate(c["columns"]):
                n = sum(1 for x in cats if x == g)
                L.append(f"| {g}（{n}） | " + " | ".join(f"{v:+.4f}" for v in raw[:, j]) + f" | {raw[:, j].mean():+.4f} |")
            L.append("")
        else:
            nz = [int(np.count_nonzero(r)) for r in np.asarray(c["raw"])]
            from vinf.alpha import combo as C
            L += [f"弹性网（l1 比例 {C.ENET_L1}，强度 {c['strength']}）。各窗口非零系数个数：" + "、".join(map(str, nz))
                  + f"（共 {len(names)} 个因子）。", ""]
        mean = W.mean(axis=0)
        absmean = np.abs(W).mean(axis=0)
        order = np.argsort(-absmean, kind="stable")
        lab = "平均 gain 占比" if c["kind"] == "gain" else "平均 |系数|"
        L += [f"### 前 {TOP} 个因子（按 8 个窗口的{lab}）", ""]
        if c["kind"] == "hier":
            top = order[:TOP]
            last = absmean[top[-1]]
            tied = [k for k in range(len(names)) if np.isclose(absmean[k], last)]
            L += [f"- 分层方法里同一类的因子等效系数相同，排名只到类的层面：下表是等效系数最大的类里的全部因子，"
                  f"第 {TOP} 名所在的类（{cats[top[-1]]}，{len(tied)} 个因子并列）按输入顺序截取，"
                  f"并列的其余 {len([k for k in tied if k not in top])} 个没有列出。", ""]
        L += [
              "| # | 因子 | 模型分组 | 经济类别 | " + ("平均占比 | 最小 | 最大 |" if c["kind"] == "gain" else
                                                   "平均系数 | 平均 \\|系数\\| | 符号与事先方向一致的窗口 |"),
              "|---|---|---|---|---|---|---|"]
        for r, k in enumerate(order[:TOP], 1):
            if c["kind"] == "gain":
                L.append(f"| {r} | {names[k]} | {cats[k]} | {econ[k]} | {mean[k]:.2%} | {W[:, k].min():.2%} | {W[:, k].max():.2%} |")
            else:
                L.append(f"| {r} | {names[k]} | {cats[k]} | {econ[k]} | {mean[k]:+.4f} | {absmean[k]:.4f} | "
                         f"{int((W[:, k] > 0).sum())} / {len(wins)} |")
        for title, grp in (("模型分组", cats), ("经济类别", econ)):
            sh = shares(W, grp)
            L += ["", f"### 按{title}汇总的权重占比", "", f"| {title} | 因子数 | 权重占比 |", "|---|---|---|"]
            for g, v in sorted(sh.items(), key=lambda x: -x[1]):
                L.append(f"| {g} | {sum(1 for x in grp if x == g)} | {v:.1%} |")
        if c["kind"] != "hier":
            L += ["", "### 各窗口的全部权重", "", "<details><summary>展开（99 个因子 × 8 个窗口）</summary>", "",
                  "| 因子 | " + " | ".join(wins) + " |", "|---|" + "---|" * len(wins)]
            fmt = (lambda v: f"{v:.2%}") if c["kind"] == "gain" else (lambda v: f"{v:+.4f}")
            for k in order:
                L.append(f"| {names[k]} | " + " | ".join(fmt(v) for v in W[:, k]) + " |")
            L += ["", "</details>"]
        L.append("")
    return "\n".join(L)


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    for k in ("data", "trials", "w3", "lib-w3", "combo", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--json", default=None, help="另存各窗口的原始权重（JSON，放在工作目录，不进仓库）")
    a = ap.parse_args(argv)
    from vinf.alpha import combo as C, longrun
    from vinf.alpha import library as L
    from vinf.alpha import registry as R
    import combo_benchmark as CB
    import export_registry
    import lib_run
    export_registry.load_all_features()
    L.load_all()
    with open(a.combo, encoding="utf-8") as fh:
        cids = list(json.load(fh)["candidates"])
    ledger = C.ledger_rank_ic(a.trials, longrun.family("combo"))
    base = (loader or lib_run.load_v2)(a.data, longrun.family("combo"))
    feats, cats = CB.build_features(base, a.w3, a.lib_w3)
    lib_cat = {e.name: e.category for e in L.LIB_CATALOG}
    from vinf.alpha import w3
    econ = {n: lib_cat[n] if n in lib_cat else R.get(w3.SUBJECTS.get(n, (n, 0))[0]).category for n in feats}
    out = weights(base, feats, cats, econ, ledger, cids, release_feats=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
    md = to_markdown(out, {"data": a.data, "trials": os.path.basename(a.trials)})
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"[weights] {len(out['candidates'])} 个候选 → {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
