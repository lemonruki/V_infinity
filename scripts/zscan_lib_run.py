# -*- coding: utf-8 -*-
"""ZSCAN 库扫描 runner（预登记 review/outbox/ZSCAN_LIB_PREREG.md，2026-10-14 冻结）。

用法：
  python scripts/zscan_lib_run.py --stage smoke   # 3 条公式端到端 + 口径断言
  python scripts/zscan_lib_run.py --stage w2      # 2020-2021 淘汰窗，359 条
  python scripts/zscan_lib_run.py --stage w3      # 2022-2023 测试窗（W2 存活者）

纪律（预登记 §6/§7）：
- 逐条计算，算完即 del + gc，不建全库特征大矩阵（2026-10-13 COMBO OOM 教训）；
- 单条公式异常（含 MemoryError）记 status=error 按淘汰继续；运行级错误停；
- 增量 JSONL 断点续跑（幂等）；每条输出一行；
- 主判据 = evaluate.quantile_returns 的 ls_ann_net（含换手扣费）+ 内联同构 LS 序列的
  conservative_t（与裁判 ls_ann_gross 做逐条一致性断言，误差 >1e-6 记 assert_mismatch）。
数据：load_base(family="zscan_v1")，S10 只读 ≤20231229；不碰 2024+ 与 2026。
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))


def origin_of(name):
    p = name.split("_")[0]
    return {"a101": "alpha101", "a191": "alpha191", "a158": "alpha158", "b1b": "b1b_index", "tech": "technical",
            "s1": "strata_lu", "s2": "strata_overnight", "s3": "strata_event", "s4": "strata_edge",
            "mf": "batch3_moneyflow", "mt": "batch3_margin", "bb": "batch3_billboard"}[p]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W2_END = "20211231"
W3_START, W3_END = "20220104", "20231229"
WARMUP_START = "20190102"        # LIB_PREREG 口径：预热段只作特征输入，统计自 DECISION_FLOOR
FALLBACK_START = "20200102"
H = 10                           # 主周期
LS_T_MIN = 1.5                   # 预登记 §3
CORR_MAX = 0.9
CORR_EVERY = 5
OUT_DIR = os.path.join(REPO, "out", "research")
FAMILY = "zscan_v1"
PREREG = "ZSCAN_LIB_PREREG.md（2026-10-14 00:5x 冻结）"
AUTH_NOTE = "用户 2026-10-14 00:4x 指令（分段式回测 2020-21/2022-23，库公式起点，防过拟合）"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _add_index_grid(base, con):
    """399001(999002表) 当日开/收 → idx_o/idx_c (T,N) 行广播（close_t 口径，PIT 安全）。"""
    import numpy as _np
    d0, d1 = str(base["dates"][0]), str(base["dates"][-1])
    rows = con.execute(
        "SELECT trade_date, open, close FROM index_daily WHERE ts_code='399001.SZ' "
        "AND trade_date>=? AND trade_date<=? ORDER BY trade_date", (d0, d1)).fetchall()
    m = {str(r[0]): (float(r[1]), float(r[2])) for r in rows if r[1] is not None and r[2] is not None}
    T, N = base["T"], base["N"]
    io = _np.full((T, N), _np.nan)
    ic = _np.full((T, N), _np.nan)
    miss = 0
    for t, dt in enumerate(base["dates"]):
        v = m.get(str(dt))
        if v:
            io[t, :] = v[0]
            ic[t, :] = v[1]
        else:
            miss += 1
    base["idx_o"], base["idx_c"] = io, ic
    if miss:
        log(f"[index] {d0}..{d1} 共 {T} 行，指数缺失 {miss} 行")


def _holder_num_chg_grid_1619(base, con):
    """pit_grids.holder_number 逐字移植（未封存窗对拍 100.000% 全等，2026-10-14；用于 1619 段）。"""
    import pandas as pd
    from vinf.data.pit_grids import _num, next_trade_idx, _change_vs_known_previous
    dates = [str(d) for d in base["dates"]]
    codes = list(base["codes"])
    T, N = base["T"], base["N"]
    ci = {str(c): j for j, c in enumerate(codes)}
    df = pd.read_sql_query(
        "SELECT ts_code, ann_date, end_date, holder_num FROM stk_holdernumber WHERE ann_date>=? AND ann_date<=?",
        con, params=(dates[0], dates[-1]))
    df["j"] = df.ts_code.astype(str).str[:6].map(ci)
    df = df[df["j"].notna()]
    df["j"] = df["j"].astype(int)
    df["ann"] = df["ann_date"].astype(str).str.strip()
    df["n"] = _num(df["holder_num"])
    df = df[np.isfinite(df["n"].to_numpy(float)) & (df["n"] > 0)]
    first = df.groupby(["j", "end_date"])["ann"].transform("min")
    df = df[df["ann"] == first].drop_duplicates(["j", "end_date"], keep="first")
    rep = df[["j", "end_date", "ann", "n"]].rename(columns={"n": "ratio"}).sort_values(["j", "end_date"]).reset_index(drop=True)
    prev = rep["ratio"] - _change_vs_known_previous(rep)
    rep["chg"] = rep["ratio"] / prev - 1
    eff = next_trade_idx(dates, rep["ann"].to_numpy(object))
    keep = eff < T
    ev = pd.DataFrame({"t": eff[keep], "j": rep["j"].to_numpy()[keep],
                       "o": rep["end_date"].astype(float).to_numpy()[keep],
                       "v": rep["chg"].to_numpy(float)[keep]})
    ev = ev.sort_values(["j", "t", "o"]).drop_duplicates(["j", "t"], keep="last")
    ev = ev[ev["t"].notna()]
    g = np.full((T, N), np.nan)
    g[ev["t"].to_numpy(int), ev["j"].to_numpy(int)] = ev["v"].to_numpy()
    base["holder_num_chg"] = pd.DataFrame(g).ffill().to_numpy()
    log(f"[1619grids] holder_num_chg 完成（事件行 {len(ev)}）")


def _add_1619_grids(base, con):
    """1619 段自建 PIT 等价网格（PITGrids 通道对该段硬闭；预登记 ZSCAN_1619_PREREG §3 披露）。
    先显式守卫扣额，再只读 SQL；语义逐项复刻 pit_grids（touch_lu 的 round(x,2) 口径）。"""
    import pandas as pd
    # 记账修订（ZSCAN_1619_PREREG 附录）：授权随 load_base 的守卫扣额（1 次/运行）；
    # 本函数不再显式扣额——09:4x 事故的废弃装载已耗 1 次，剩余 1 次必须覆盖完整运行。
    d0, d1 = str(base["dates"][0]), str(base["dates"][-1])
    codes = list(base["codes"])
    ci = {c: j for j, c in enumerate(codes)}
    T, N = base["T"], base["N"]
    di = {str(d): t for t, d in enumerate(base["dates"])}

    def grid(df, col):
        g = np.full((T, N), np.nan)
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.ts_code.astype(str).str[:6].map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)
        g[ii[m].astype(int), jj[m].astype(int)] = pd.to_numeric(df[col], errors="coerce").to_numpy()[m]
        return g

    ph = ",".join("?" * len(codes))
    suf = [f"{c}.SH" if c[0] == "6" else f"{c}.SZ" for c in codes]
    daily = pd.read_sql_query(
        f"SELECT ts_code, trade_date, high, low, vol FROM daily WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [d0, d1])
    base["raw_high"] = grid(daily, "high")
    base["raw_low"] = grid(daily, "low")
    base["raw_vol"] = grid(daily, "vol") * 100.0          # 手→股（库口径约定）
    db = pd.read_sql_query(
        f"SELECT ts_code, trade_date, turnover_rate FROM daily_basic WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [d0, d1])
    base["turnover_rate"] = grid(db, "turnover_rate")
    stk = pd.read_sql_query(
        f"SELECT ts_code, trade_date, up_limit FROM stk_limit WHERE ts_code IN ({ph}) AND trade_date>=? AND trade_date<=?",
        con, params=suf + [d0, d1])
    hi = grid(daily, "high")
    up = grid(stk, "up_limit")
    ok = np.isfinite(hi) & np.isfinite(up)
    base["touch_lu"] = np.where(ok, (np.round(hi, 2) >= np.round(up, 2) - 1e-9).astype(float), np.nan)
    _holder_num_chg_grid_1619(base, con)
    log(f"[1619grids] raw_high/low/vol + turnover_rate + touch_lu + holder_num_chg 完成（{d0}..{d1}）")


def load_1619_base():
    """1619 段装载：load_base(seal_study=zscan_1619) + 自建网格；不经 PITGrids（对其硬闭）。
    DECISION_FLOOR 必须在 main() 计算 default_universe 之前重绑——09:5x 事故根因即重绑晚了。"""
    import research_engine as RE
    from vinf.alpha import evaluate as _E
    _E.DECISION_FLOOR = "20160104"
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        base = augment_base(RE.load_base(con, start="20150601", end="20191231", family=FAMILY,
                                         seal_study="zscan_1619_hnum", seal_purpose="sealed_1619_backtest"), con)
        _add_1619_grids(base, con)
    finally:
        con.close()
    return base


def load_base_grid(family=FAMILY, end=W3_END, add_index=True, no_warmup=False):
    import research_engine as RE
    import research_run as RR
    from vinf.bt.engine2 import augment_base
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        if no_warmup:
            # sealed 段专用：load_base 的 holdout 检查在预热守卫之前执行——预热尝试会白扣额度（2026-10-14 06:1x 事故）
            base = augment_base(RE.load_base(con, start=FALLBACK_START, end=end, family=family), con)
        else:
            try:
                base = augment_base(RE.load_base(con, start=WARMUP_START, end=end, family=family), con)
            except Exception as e:  # 预热段触碰 2019 封存段会被 S10 拦（ResearchSealedError）——工厂同款路径本就是无预热
                log(f"预热段 start={WARMUP_START} 被守卫拒绝（{type(e).__name__}），回退 start={FALLBACK_START}（与工厂 W2 完全同路径）")
                con2 = connect_ro()
                try:
                    base = augment_base(RE.load_base(con2, start=FALLBACK_START, end=end, family=family), con2)
                finally:
                    con2.close()
        RR.add_pit_grids(base, con, family)   # 库运行的真实加载路径（raw_high/raw_low/vol 等来自 PITGrids，s10_guard 同源）
        if add_index:                            # 批次1b 才需要；sealed 阶段跳过（避免无守卫的 index_daily 直读）
            _add_index_grid(base, con)
        if family == FAMILY and os.environ.get("B3_ATTACH") == "1":
            # 批次3 L/S 腿: 龙虎榜网格挂载(mf/mt用既有PIT网格); 仅 registry=batch3 时经环境变量开启
            from vinf.alpha.zscan_batch3 import attach_grids as b3_attach
            b3_attach(base)
    finally:
        con.close()
    return base


def ls_series_of(x, fwd, universe, h=H, n_q=10, direction=1):
    """内联复刻 quantile_returns 的多空序列（只取序列，统计判定仍以裁判输出为准）。"""
    T = x.shape[0]
    out = []
    for t in range(0, T - h - 1, h):
        m = universe[t] & np.isfinite(x[t]) & np.isfinite(fwd[t])
        if m.sum() < 100:
            continue
        idx = np.where(m)[0]
        q = pd.qcut(pd.Series(x[t, idx]).rank(method="first"), n_q, labels=False).to_numpy()
        g_top = float(np.mean(fwd[t, idx[q == n_q - 1]]))
        g_bot = float(np.mean(fwd[t, idx[q == 0]]))
        out.append((g_top - g_bot) * direction)
    return np.asarray(out, float)


def judge_w2(row):
    """预登记 §3 W2 淘汰规则。返回 (status, direction)。"""
    sp = row["sign_prior"]
    if row["ls_ann_net"] <= 0 or not np.isfinite(row["ls_t"]) or row["ls_t"] < LS_T_MIN:
        # sign_flip 例外：方向相反且强（t ≤ -1.5）→ 存活翻转（仅 sign_prior=+1 的库）
        if sp == 1 and row["ls_ann_gross"] < 0 and np.isfinite(row["ls_t"]) and row["ls_t"] <= -LS_T_MIN:
            return "sign_flip", -1
        return "weak", None
    d = 1 if sp == 1 else (1 if row["ic_mean"] >= 0 else -1)
    return "keep", d


def judge_w3(row, w2_dir):
    if row["ls_ann_net"] > 0 and np.isfinite(row["ls_t"]) and row["ls_t"] >= LS_T_MIN \
            and row["direction_used"] == w2_dir:
        return "keep_w3"
    return "drop_w3"


def subsample_corr(xs_sub, order, survivors, corr_max=CORR_MAX):
    """与 evaluate.feature_corr 同构（每 CORR_EVERY 行、逐行 Spearman、截面≥100），
    输入已是子采样后的行。登记顺序淘汰 |ρ|>corr_max。"""
    kept, dropped = [], []
    for n in order:
        if n not in survivors:
            continue
        dup = None
        for k in kept:
            a, b = xs_sub[k], xs_sub[n]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum(axis=1).min() < 2:
                continue
            rhos = []
            for i in range(a.shape[0]):
                m = ok[i]
                if m.sum() < 100:
                    continue
                ra = pd.Series(a[i][m]).rank()
                rb = pd.Series(b[i][m]).rank()
                c = ra.corr(rb)
                if np.isfinite(c):
                    rhos.append(c)
            if rhos and abs(float(np.mean(rhos))) > corr_max:
                dup = (k, float(np.mean(rhos)))
                break
        if dup:
            dropped.append((n, dup[0], round(dup[1], 4)))
        else:
            kept.append(n)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "w2", "w3", "sealed", "sealed1619"], required=True)
    ap.add_argument("--registry", choices=["lib", "strata", "b1b", "tech", "batch3"], default="lib",
                    help="lib=批次1公共公式层359；strata=批次2制度微观结构46；b1b=批次1b基准指数4条（ZSCAN_B1B_PREREG）")
    a = ap.parse_args()

    from vinf.alpha import evaluate as E
    from vinf.alpha import trials

    SEALED_FAMILY = "zscan_holdout_2425_r2"  # 补发条目（用户 2026-10-14 选2；原条目因预热事故额度烧光）
    if a.stage in ("sealed", "sealed1619"):
        from vinf.alpha.library import LIB_REGISTRY as _LR, load_all as _la
        from vinf.alpha.zscan_strata import STRATA_REGISTRY as _SR
        from vinf.alpha.zscan_b1b import B1B_REGISTRY as _BR
        _la()
        merged, frozen, srcs = {}, {}, {}
        if a.stage == "sealed1619":
            # 参与者 = 封存段存活者；Feature 按名字前缀回批次注册表；方向从两个批次冻结文件取
            w3p = os.path.join(OUT_DIR, "zscan_sealed_sealed.jsonl")
            if not os.path.exists(w3p):
                sys.exit(f"1619 段需要 {w3p}（先完成封存段）")
            keep = [json.loads(l)["name"] for l in open(w3p, encoding="utf-8")
                    if json.loads(l)["status"] == "keep_w3"]
            fr_all = {}
            for fn in ("zscan_frozen_signs.json", "zscan_strata_frozen_signs.json"):
                fr_all.update(json.load(open(os.path.join(OUT_DIR, fn), encoding="utf-8")))
            for n in keep:
                _is_lib = n.startswith(("a101_", "a191_", "a158_"))
                merged[n] = (_LR if _is_lib else _SR)[n]
                frozen[n] = int(fr_all[n])
                srcs[n] = "zscan_lib" if _is_lib else "zscan_strata"
        else:
            for pref, regd in (("zscan_lib", _LR), ("zscan_strata", _SR), ("zscan_b1b", _BR)):
                w3p = os.path.join(OUT_DIR, f"{pref}_w3.jsonl")
                if not os.path.exists(w3p):
                    sys.exit(f"封存段需要 {w3p}（先完成对应 W3）")
                keep = [json.loads(l) for l in open(w3p, encoding="utf-8")]
                keep = [r["name"] for r in keep if r["status"] == "keep_w3"]
                fp = os.path.join(OUT_DIR, "zscan_frozen_signs.json" if pref == "zscan_lib" else pref + "_frozen_signs.json")
                fr = json.load(open(fp, encoding="utf-8"))
                for n in keep:
                    merged[n] = regd[n]
                    frozen[n] = int(fr[n])
                    srcs[n] = pref
        REG = merged
        log(f"参与者 {len(merged)} 条（lib {sum(1 for v in srcs.values() if v=='zscan_lib')} / strata "
            f"{sum(1 for v in srcs.values() if v=='zscan_strata')} / b1b {sum(1 for v in srcs.values() if v=='zscan_b1b')}）")
        globals()["SEALED_FROZEN"] = frozen

    if a.stage in ("sealed", "sealed1619"):
        pass  # REG 已在上方合并（sealed1619 若漏此处会被 lib 默认分支覆盖回 359 全库——2026-10-14 09:4x 事故修复）
    elif a.registry == "lib":
        from vinf.alpha.library import LIB_REGISTRY, load_all
        load_all()
        REG = LIB_REGISTRY
    elif a.registry == "strata":
        from vinf.alpha.zscan_strata import STRATA_REGISTRY
        REG = STRATA_REGISTRY
    elif a.registry == "tech":
        from vinf.alpha.zscan_technical import TECH_REGISTRY
        REG = TECH_REGISTRY
    elif a.registry == "batch3":
        os.environ["B3_ATTACH"] = "1"   # load_base_grid 内挂龙虎榜网格
        from vinf.alpha.zscan_batch3 import BATCH3_REGISTRY
        REG = BATCH3_REGISTRY
    else:
        from vinf.alpha.zscan_b1b import B1B_REGISTRY
        REG = B1B_REGISTRY
    names = list(REG)

    if a.stage == "sealed1619":
        prefix, study = "zscan_1619", "zscan_1619"
    elif a.stage == "sealed":
        prefix, study = "zscan_sealed", "zscan_sealed"
    else:
        prefix = {"lib": "zscan_lib", "strata": "zscan_strata", "b1b": "zscan_b1b", "tech": "zscan_tech",
                  "batch3": "zscan_batch3"}[a.registry]
        study = prefix
    frozen_path = os.path.join(OUT_DIR, "zscan_frozen_signs.json" if a.registry == "lib" else prefix + "_frozen_signs.json")
    import collections
    _cnt = collections.Counter(origin_of(n) for n in names)
    log(f"LIB_REGISTRY={len(names)} {dict(_cnt)}")

    if a.stage == "sealed1619":
        base = load_1619_base()
    else:
        _fam = SEALED_FAMILY if a.stage == "sealed" else FAMILY
        base = load_base_grid(family=_fam, end=("20251231" if a.stage == "sealed" else W3_END), add_index=(a.stage != "sealed"), no_warmup=(a.stage == "sealed"))
    log(f"base: T={base['T']} dates {base['dates'][0]}..{base['dates'][-1]}")
    U_full = E.default_universe(base)
    d = np.array(E.norm_dates(base["dates"]))
    t0_all = time.time()

    if a.stage == "sealed1619":
        end, mask = "20191231", (d >= "20160104")
        # s3_hnum 数据已回补（2026-10-14，84,326 行）；断点机制下旧 13 条跳过，本次只算 s3_hnum
        stage_names = list(names)
        frozen = SEALED_FROZEN
        E.DECISION_FLOOR = "20160104"      # 幂等重绑（真正生效点在 load_1619_base 开头，先于 universe）
        log(f"1619 段: 参与者 {len(stage_names)} 条（s3_hnum 无法评估）")
    elif a.stage == "sealed":
        end, mask = "20251231", (d >= "20240102")
        stage_names = names
        frozen = SEALED_FROZEN
    elif a.stage == "w2":
        end, mask = W2_END, np.ones(len(d), bool)
        stage_names = names
    elif a.stage == "w3":
        end, mask = W3_END, (d >= W3_START)
        # W3 输入 = W2 存活者
        w2_path = os.path.join(OUT_DIR, f"{prefix}_w2.jsonl")
        if not os.path.exists(w2_path):
            sys.exit(f"W3 需要 {w2_path}（先跑 W2）")
        w2_rows = {json.loads(l)["name"]: json.loads(l) for l in open(w2_path, encoding="utf-8")}
        frozen = json.load(open(frozen_path, encoding="utf-8"))
        stage_names = [n for n in names if n in w2_rows
                       and w2_rows[n]["status"] in ("keep", "sign_flip")
                       and n in frozen]
        log(f"W3 输入：W2 存活 {len(stage_names)} 条")
    else:  # smoke
        end, mask = W2_END, np.ones(len(d), bool)
        stage_names = [n for n in names if n.startswith(("a101_", "a191_", "a158_"))][:1] + \
                      [n for n in names if n.startswith("a191_")][:1] + \
                      [n for n in names if n.startswith("a158_")][:1]

    U = U_full & mask[:, None]

    if a.registry in ("strata", "b1b", "tech"):
        from vinf.alpha import truncation
        bad = []
        for n in names:
            try:
                ok, det = truncation.check_feature(REG[n], base, n_points=2)
            except Exception as e:
                sys.exit(f"strata 截断检验异常（{n}）：{e!r} 原文见下\n{traceback.format_exc()}")
            if not ok:
                bad.append((n, det.get("failures")))
        if bad:
            sys.exit(f"strata 截断一致性未通过，停止（不算收益）：{bad}")
        log(f"strata 截断一致性 {len(names)}/{len(names)} 通过（真实数据 2 截断点）")
    out_path = os.path.join(OUT_DIR, f"{prefix}_{a.stage}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["name"] for l in open(out_path, encoding="utf-8")}
        log(f"断点续跑：已完成 {len(done)} 条")

    # 试验登记（计算收益之前）
    trials.register(study, SEALED_FAMILY if a.stage == "sealed" else FAMILY, f"sweep_{a.stage}",
                    {"prereg": PREREG, "stage": a.stage, "order": AUTH_NOTE},
                    W2_END if a.stage == "w2" else W3_START,
                    W2_END if a.stage == "w2" else W3_END,
                    {"stage": "preregistered"}, n_configs=len(stage_names))

    fwd = E.forward_returns(base, H, seal_to=end)
    sub_rows = np.arange(0, base["T"], CORR_EVERY)
    xs_sub = {}
    fh = open(out_path, "a", encoding="utf-8")
    n_err = 0
    for i, n in enumerate(stage_names):
        if n in done:
            continue
        feat = REG[n]
        sp = int(feat.sign_prior)
        t0 = time.time()
        try:
            x = feat.compute(base).astype(np.float32)
            rep = E.evaluate_feature(n, x, base, U, sign_prior=sp, end=end)
            q = rep.get("quantiles", {})
            if not q or q.get("n_periods", 0) == 0:
                row = {"name": n, "origin": origin_of(n), "sign_prior": sp, "stage": a.stage,
                       "status": "no_periods", "error": "无可统计期间"}
            else:
                direction = 1 if sp >= 0 else -1
                ls = ls_series_of(x, fwd, U, direction=direction)
                gross_check = float(np.mean(ls) * (243.0 / H)) if len(ls) else np.nan
                ls_t = float(E.conservative_t(ls, H)) if len(ls) >= 10 else np.nan
                dec10 = rep["decay"][str(H)] if str(H) in rep["decay"] else rep["decay"][H]
                row = {"name": n, "origin": origin_of(n), "sign_prior": sp, "stage": a.stage,
                       "ls_ann_net": float(q["ls_ann_net"]), "ls_ann_gross": float(q["ls_ann_gross"]),
                       "ls_t": ls_t, "top_turnover": float(q["top_turnover"]),
                       "n_periods": int(q["n_periods"]), "monotonic_rho": float(q.get("monotonic_rho", np.nan)),
                       "group_mean": q.get("group_mean"),
                       "ic_mean": float(dec10["ic_mean"]), "ic_t_nw": float(dec10["t_nw"]),
                       "assert_gross_diff": abs(gross_check - float(q["ls_ann_gross"])),
                       "status": "pending"}
                if row["assert_gross_diff"] > 1e-6:
                    row["status"] = "assert_mismatch"
                elif a.stage in ("w2", "smoke"):
                    row["status"], row["direction"] = judge_w2(row)
                    if row["status"] in ("keep", "sign_flip"):
                        xs_sub[n] = np.where(U_full[sub_rows][:, :], x[sub_rows], np.nan)
                else:
                    row["direction_used"] = int(frozen[n])
                    row["status"] = judge_w3(row, int(frozen[n]))
            del x
        except MemoryError:
            row = {"name": n, "origin": origin_of(n), "sign_prior": sp, "stage": a.stage,
                   "status": "error", "error": "MemoryError"}
            n_err += 1
        except Exception as e:  # 单条缺陷不烧整轮（预登记 §7）
            row = {"name": n, "origin": origin_of(n), "sign_prior": sp, "stage": a.stage,
                   "status": "error", "error": repr(e)[:200]}
            n_err += 1
        row["sec"] = round(time.time() - t0, 1)
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        gc.collect()
        if (i + 1) % 10 == 0 or i + 1 == len(stage_names):
            log(f"  {i + 1}/{len(stage_names)} {n} {row['status']} net={row.get('ls_ann_net', float('nan')):.4f} "
                f"t={row.get('ls_t', float('nan')):.2f} ({row['sec']}s, 累计 {round((time.time() - t0_all) / 60, 1)}min)")

    # W2 冗余淘汰（登记顺序 |ρ|>0.9）
    if a.stage == "w2":
        rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
        survivors = [r["name"] for r in rows if r["status"] in ("keep", "sign_flip")]
        # 断点续跑时补齐缺失的子采样行
        for r in rows:
            if r["name"] in survivors and r["name"] not in xs_sub:
                try:
                    xs_sub[r["name"]] = np.where(U_full[sub_rows], LIB_REGISTRY[r["name"]].compute(base).astype(np.float32)[sub_rows], np.nan)
                except Exception:
                    xs_sub[r["name"]] = np.full((len(sub_rows), base["N"]), np.nan, np.float32)
        kept, dropped = subsample_corr(xs_sub, [r["name"] for r in rows], set(survivors))
        log(f"冗余淘汰：{len(dropped)} 条 redundant；最终存活 {len(kept)} 条")
        status_map = {r["name"]: r for r in rows}
        for r in rows:
            if r["name"] in [dn for dn, _, _ in dropped]:
                r["status"] = "redundant"
        # 方向冻结
        frozen_out = {r["name"]: r.get("direction", 1) for r in rows if r["status"] in ("keep", "sign_flip")}
        json.dump(frozen_out, open(frozen_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        # 回写 jsonl（含冗余淘汰后的状态）
        with open(out_path, "w", encoding="utf-8") as f2:
            for r in rows:
                f2.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_keep = sum(1 for r in rows if r["status"] in ("keep", "sign_flip"))
        log(f"W2 完成：keep/sign_flip={n_keep} weak={sum(1 for r in rows if r['status']=='weak')} "
            f"redundant={len(dropped)} error={n_err} no_periods={sum(1 for r in rows if r['status']=='no_periods')}")
    else:
        rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
        if a.stage == "w3":
            n_keep = sum(1 for r in rows if r["status"] == "keep_w3")
            log(f"W3 完成：存活 {n_keep}/{len(stage_names)}；error={n_err}")
        else:
            log(f"smoke 完成：{[(r['name'], r['status'], round(r.get('ls_ann_net', float('nan')), 4), round(r.get('ls_t', float('nan')), 2)) for r in rows]}")
    fh.close()
    log(f"输出 → {out_path}；总耗时 {round((time.time() - t0_all) / 60, 1)} 分钟")


if __name__ == "__main__":
    main()
