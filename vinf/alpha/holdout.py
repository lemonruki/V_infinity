# -*- coding: utf-8 -*-
"""封存段（2024–2025）一次性检验（D-SO2-7 / D-SO2-8，docs/HOLDOUT_PREREG.md）：只在本机由 Zcode 运行。

- 冻结：3 个候选的配置、99 个特征（名字、来源、方向、类别、顺序）、计算代码的哈希（代码基准 d039eb3；之后新增的基准模块
  benchmark.py 以 ADDED_BASIS 为准），都写在 docs/HOLDOUT_SPEC.json；本模块的 SPEC_SHA256 与该文件一致、
  计算代码与 SPEC 里的哈希一致，才允许读数据。
- 训练：与第五阶段相同（combo.score_config：季度滚动、扩展窗口从 20200102 起，purge + embargo 不变），
  只把测试段换成 20240102..20251231——用 patch_window() 临时替换 combo 模块的 FIRST_TEST / LAST_TEST，combo.py 不改。
- 读数据：family = combo_holdout_2425，一次读 20200102..20251231（不读 2026）。本机的一次读取会经过两道守卫
  （research_engine.load_base 和 PITGrids 的 s10_guard），各调用一次 check_holdout_access，所以注册表条目须是
  max_uses = 2、used = 0（由用户签发）；读之前先核对，不对就不读。
- 基准（D-SO2-8 定死）：同一股票池的主板等权组合，开盘到开盘的后复权收益，股票池按入场前一交易日判定，
  持有期内退市记 −1，不扣费（benchmark.benchmark_daily_open）。
- 判定（每个候选分别；三条都满足 → “存活”，否则 “淘汰”，算不出 → “无法评估”）：
  1. 2024–2025 扣费后年化 > 基准年化；
  2. 逐日超额的 Newey-West t（滞后 10 天）≥ 2.0；
  3. 2024 年和 2025 年的年度超额都不低于 −10%。
- 描述性输出（不参与判定）：分年、分季度超额，市值暴露，2024 年 1–2 月微盘股崩盘期间的表现，换手，rank IC。
  R3 状态分组不可用：regime 的窗口守卫拒绝没有 forward_start 的家族读 2023-12-29 以后（守卫不改）。
"""
import contextlib
import hashlib
import json
import os

import numpy as np

from . import benchmark as B
from . import combo as C

FAMILY = "combo_holdout_2425"
STUDY = "combo_holdout"
DATA_FROM = "20200102"
HOLDOUT_FROM, HOLDOUT_TO = "20240102", "20251231"
YEARS = ("2024", "2025")
JANFEB_2024 = ("20240102", "20240229")
NW_LAGS = B.NW_LAGS
PASS_NW_T = 2.0
YEAR_EXCESS_FLOOR = -0.10
REGISTRY_MAX_USES = 2                 # 本机一次读取 = load_base + PITGrids 两次 check_holdout_access
CODE_BASIS = "d039eb3"
CANDIDATES = ("enet_0.0001|h20|none|H20K10", "lgbm_shallow|hmulti|none|H10K10", "hier_ridge_0.1|hmulti|none|H10K10")
ADDED_FILES = ("vinf/alpha/benchmark.py",)     # d039eb3 之后新增、参与判定的代码（基准）
ADDED_BASIS = "b29929c"
# D-SO2-9：本机数据路径（股票范围与快照一致、逐个特征转排名）。这些文件的哈希写在 SPEC 的 code_dso29，以 DSO29_BASIS 为准
DSO29_FILES = ("vinf/alpha/holdout_data.py", "vinf/data/snapshot_export.py", "vinf/data/pit_grids.py",
               "scripts/research_engine.py", "scripts/research_run.py")
DSO29_BASIS = "62ccaee"
UNIVERSE_CHECK = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "review", "outbox", "HOLDOUT_UNIVERSE_CHECK.json")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMPACT_REPORT = os.path.join(ROOT, "review", "outbox", "HOLDOUT_IMPACT_2223.json")   # D-SO2-10 影响评估报告
DSO210_MIN_OVERLAP, DSO210_MAX_ANN_DIFF = 0.95, 0.01
# D-SO2-10 补充（数据指纹）：影响评估与封存段检验必须用同一份本机数据
FINGERPRINT_TABLES = {"top10_holders": ("ann_date",), "stk_holdernumber": ("ann_date",),
                      "share_float": ("ann_date", "float_date"), "repurchase": ("ann_date",)}
SPEC_PATH = os.path.join(ROOT, "docs", "HOLDOUT_SPEC.json")
SPEC_SHA256 = "6d8bf9671e9907b75cf9c6cea941489d99835d427f2f057b474466f73dfdecbf"


# ---------------- 冻结与核对 ----------------

def _norm_bytes(path):
    """换行统一成 LF（本机 Windows 检出可能是 CRLF），哈希与 git 里的内容一致。"""
    with open(path, "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n")


def blob_sha(path):
    """git blob 哈希（LF 规范化后）：与 `git rev-parse <提交>:<路径>` 相同。"""
    b = _norm_bytes(path)
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def file_sha256(path):
    return hashlib.sha256(_norm_bytes(path)).hexdigest()


def load_all(root=ROOT):
    """登记全部主特征与因子库公式（与 combo_run 相同）。"""
    import sys
    from . import library as L
    if os.path.join(root, "scripts") not in sys.path:
        sys.path.insert(0, os.path.join(root, "scripts"))
    import export_registry
    export_registry.load_all_features()
    L.load_all()


def code_closure(root=ROOT):
    """组合计算实际用到的 vinf 模块（导入组合、特征登记表、因子库、组合引擎后的 sys.modules），相对路径排序。"""
    import sys
    import vinf.alpha.combo  # noqa: F401
    import vinf.alpha.portfolio_engine  # noqa: F401
    import vinf.bt.engine2  # noqa: F401
    load_all(root)
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        f = os.path.abspath(f)
        rel = os.path.relpath(f, root).replace("\\", "/")
        if rel.startswith("vinf/") and rel.endswith(".py") and "/holdout" not in rel and "/benchmark" not in rel:
            out.add(rel)
    return sorted(out)


def build_spec(w3_js, lib_w3_js, combo_js, root=ROOT, files=None):
    """冻结 SPEC：候选配置、特征（与第五阶段 combo_run 的构造顺序相同）、计算代码哈希。"""
    from . import w3
    from . import registry as R
    from . import library as L
    load_all(root)
    feats = []
    for n, r in w3_js["features"].items():
        if r["verdict"] == "存活":
            src = w3.SUBJECTS.get(n, (n, r["direction"]))[0]
            feats.append({"name": n, "kind": "main", "source": src, "direction": int(r["direction"]),
                          "category": R.get(src).category})
    for n, r in lib_w3_js["features"].items():
        if r["verdict"] == "存活":
            feats.append({"name": n, "kind": "library", "source": n, "direction": int(r["direction"]),
                          "category": next(e.origin for e in L.LIB_CATALOG if e.name == n)})
    names = [f["name"] for f in feats]
    if names != list(combo_js["features"]):
        raise RuntimeError("特征顺序与 combo.json 不一致：停下")
    cands = []
    for cid in CANDIDATES:
        if cid not in combo_js["candidates"]:
            raise RuntimeError(f"{cid} 不是第五阶段的候选")
        cands.append(combo_js["configs"][cid]["config"])
    files = code_closure(root) if files is None else files
    return {"family": FAMILY, "code_basis": CODE_BASIS, "window": [HOLDOUT_FROM, HOLDOUT_TO], "data_from": DATA_FROM,
            "candidates": cands, "features": feats,
            "code": {p: blob_sha(os.path.join(root, p)) for p in files},
            "code_added_basis": ADDED_BASIS,
            "code_added": {p: blob_sha(os.path.join(root, p)) for p in ADDED_FILES},
            "code_dso29_basis": DSO29_BASIS,
            "code_dso29": {p: blob_sha(os.path.join(root, p)) for p in DSO29_FILES}}


def load_spec(path=SPEC_PATH, expect_sha=None):
    got = file_sha256(path)
    want = SPEC_SHA256 if expect_sha is None else expect_sha
    if got != want:
        raise RuntimeError(f"SPEC 文件的 sha256 {got} 与预登记的 {want} 不一致：停下，不读数据")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_code(spec, root=ROOT):
    for key, basis in (("code", spec["code_basis"]), ("code_added", spec.get("code_added_basis")),
                       ("code_dso29", spec.get("code_dso29_basis"))):
        bad = [p for p, h in spec.get(key, {}).items()
               if not os.path.exists(os.path.join(root, p)) or blob_sha(os.path.join(root, p)) != h]
        if bad:
            raise RuntimeError(f"计算代码与冻结的 {basis} 不一致：{bad}；停下，不读数据")
    if set(spec.get("code_added", {})) != set(ADDED_FILES):
        raise RuntimeError("SPEC 里没有冻结基准模块的哈希：停下，不读数据")
    if set(spec.get("code_dso29", {})) != set(DSO29_FILES):
        raise RuntimeError("SPEC 里没有冻结 D-SO2-9 数据路径的哈希：停下，不读数据")
    for c in spec["candidates"]:
        g = next((x for x in C.grid() if x.cid == c["cid"]), None)
        if g is None or g.as_dict() != c:
            raise RuntimeError(f"候选 {c['cid']} 的配置与预登记网格不一致：停下")
    return True


class UniverseCheckFailed(RuntimeError):
    """一致性核对报告存在、对应当前 SPEC，但没有通过（report 属性是报告本身）。"""

    def __init__(self, msg, report):
        super().__init__(msg)
        self.report = report


def check_universe_report(path=UNIVERSE_CHECK, spec_sha=None):
    """D-SO2-9：封存段检验之前，必须已有本机 2020–2023 一致性核对（scripts/holdout_verify_universe.py）的通过报告，
    且报告对应的就是这份 SPEC。没有、没通过或对不上就停下，不读数据。"""
    want = SPEC_SHA256 if spec_sha is None else spec_sha
    if not os.path.exists(path):
        raise RuntimeError(f"没有 2020–2023 一致性核对报告 {path}：先在本机运行 scripts/holdout_verify_universe.py；没有读数据")
    with open(path, encoding="utf-8") as fh:
        rep = json.load(fh)
    if rep.get("spec_sha256") != want:
        raise RuntimeError(f"一致性核对报告对应的 SPEC {rep.get('spec_sha256')} 不是当前的 {want}：重新核对；没有读数据")
    if rep.get("ok") is not True:
        raise UniverseCheckFailed("2020–2023 一致性核对没有通过：停下，没有读数据", rep)
    return rep


def table_fingerprint(con, tables=None):
    """四张公告类表的指纹：整表行数、max(rowid)、各日期列的最大值。只读计数和最大值，不读任何数值列、任何行的内容。"""
    out = {}
    for t, cols in (tables or FINGERPRINT_TABLES).items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info([{t}])")}
        if not have:
            out[t] = None
            continue
        mx = ", ".join(f"MAX([{c}])" for c in cols if c in have)
        row = con.execute(f"SELECT COUNT(*), MAX(rowid){', ' + mx if mx else ''} FROM [{t}]").fetchone()
        rec = {"rows": int(row[0]), "max_rowid": None if row[1] is None else int(row[1])}
        k = 2
        for c in cols:
            if c in have:
                rec[f"max_{c}"] = None if row[k] is None else str(row[k])
                k += 1
        out[t] = rec
    return out


def local_fingerprint():
    """本机库的数据指纹（holdout_impact_2223 记录、holdout_run 核对）。"""
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        return table_fingerprint(con)
    finally:
        con.close()


def check_fingerprint(recorded, now):
    """影响评估报告里的指纹与现在读到的逐项比较；不一致或缺失就停下。"""
    if not recorded or set(recorded) != set(FINGERPRINT_TABLES):
        raise RuntimeError("影响评估报告里没有完整的数据指纹（D-SO2-10 补充）：重新评估；没有读数据")
    bad = [f"{t}: 报告 {recorded.get(t)} / 现在 {now.get(t)}" for t in FINGERPRINT_TABLES if recorded.get(t) != now.get(t)]
    if bad:
        raise RuntimeError("本机数据在影响评估之后变了（数据指纹不一致）：" + "；".join(bad) + "。停下，没有读数据")
    return True


def check_dso210(check_rep, ruling, impact_path=IMPACT_REPORT, spec_sha=None, fingerprint=None):
    """D-SO2-10（HOLDOUT_PREREG.md 末节）：一致性核对没通过时，以本机数据为准跑封存段检验需要同时有：
    1. 审查方裁定“差异归因于导出后的数据更新”成立的编号（ruling，写进结果）；
    2. 一致性核对里交易日、股票列表、股票池都相同（只有特征 / 网格的取值不同）；
    3. 影响评估报告（scripts/holdout_impact_2223.py）对应当前 SPEC，三个候选都满足：2022–23 年平均持仓重合度 ≥ 0.95、
       Top-K 扣费年化差的绝对值 ≤ 0.01；
    4. 数据指纹（D-SO2-10 补充）：现在读到的四张公告类表的行数、max(rowid)、最新日期与报告里记录的逐项相同
       （fingerprint 是读指纹的函数，默认读本机库）。
    缺任何一样就停下，不读数据。返回写进结果的摘要。"""
    want = SPEC_SHA256 if spec_sha is None else spec_sha
    if not ruling or not str(ruling).strip():
        raise RuntimeError("一致性核对没有通过；D-SO2-10 要求审查方的裁定编号（--dso210-ruling）：没有读数据")
    checks = check_rep.get("checks", {})
    if not all(checks.get(k) is True for k in ("dates_equal", "codes_equal", "universe_equal")):
        raise RuntimeError("一致性核对里交易日、股票列表或股票池不同：不适用 D-SO2-10，停下，没有读数据")
    if not os.path.exists(impact_path):
        raise RuntimeError(f"没有 D-SO2-10 影响评估报告 {impact_path}：先在本机运行 scripts/holdout_impact_2223.py；没有读数据")
    with open(impact_path, encoding="utf-8") as fh:
        imp = json.load(fh)
    if imp.get("spec_sha256") != want:
        raise RuntimeError(f"影响评估报告对应的 SPEC {imp.get('spec_sha256')} 不是当前的 {want}：重新评估；没有读数据")
    now = (fingerprint or local_fingerprint)()                       # D-SO2-10 补充：先核对数据指纹
    check_fingerprint(imp.get("fingerprint"), now)
    cand = imp.get("candidates", {})
    if set(cand) != set(CANDIDATES):
        raise RuntimeError(f"影响评估报告的候选 {sorted(cand)} 不是冻结的三个：没有读数据")
    bad = []
    for cid, x in cand.items():
        ov, d = x.get("overlap_mean"), x.get("ann_diff")
        if not (isinstance(ov, (int, float)) and ov >= DSO210_MIN_OVERLAP):
            bad.append(f"{cid} 平均持仓重合度 {ov}")
        if not (isinstance(d, (int, float)) and abs(d) <= DSO210_MAX_ANN_DIFF):
            bad.append(f"{cid} 年化差 {d}")
    if bad or imp.get("ok") is not True:
        raise RuntimeError(f"D-SO2-10 接受标准不满足（{'；'.join(bad) or '报告 ok 不是 true'}）：停下，交用户；没有读数据")
    return {"ruling": str(ruling).strip(), "impact_time": imp.get("time"), "fingerprint": now,
            "features_differ": [n for n, x in check_rep.get("features", {}).items() if not x.get("ok")],
            "candidates": {cid: {"overlap_mean": x["overlap_mean"], "overlap_min": x.get("overlap_min"),
                                 "ann_diff": x["ann_diff"]} for cid, x in cand.items()}}


def check_registry(reg, family=FAMILY):
    """读之前核对注册表（只读，不改）：有且只有一条 open 的 holdout_2425 条目，max_uses = 2、used = 0。"""
    es = [e for e in reg.get("entries", []) if e.get("study") == family and e.get("purpose") == "holdout_2425"
          and e.get("status") == "open"]
    if len(es) != 1:
        raise RuntimeError(f"注册表里 family={family}、purpose=holdout_2425、status=open 的条目有 {len(es)} 条（应为 1）："
                           "请用户签发后再运行；没有读数据")
    e = es[0]
    if int(e.get("max_uses", 1)) != REGISTRY_MAX_USES or int(e.get("used", 0)) != 0:
        raise RuntimeError(f"holdout 条目 max_uses={e.get('max_uses', 1)}、used={e.get('used', 0)}；应为 "
                           f"max_uses={REGISTRY_MAX_USES}、used=0（本机一次读取经过两道守卫）：没有读数据")
    return e


def check_ledger(path, family=FAMILY):
    """一次性：台账里不能已经有本家族的试验。"""
    if not path or not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        n = sum(1 for ln in fh if ln.strip() and json.loads(ln).get("params", {}).get("family") == family)
    if n:
        raise RuntimeError(f"台账里已有 {n} 条 family={family} 的记录：封存段只检验一次，不重测")
    return 0


def check_dates(base):
    d = C.E.norm_dates(base["dates"])
    if d[0] < DATA_FROM or d[-1] > HOLDOUT_TO:
        raise PermissionError(f"数据范围 {d[0]}..{d[-1]} 越出 {DATA_FROM}..{HOLDOUT_TO}（不读 2026）")
    for y in YEARS:
        if not any(x[:4] == y for x in d):
            raise RuntimeError(f"数据里没有 {y} 年的交易日")
    return d


@contextlib.contextmanager
def patch_window(first=HOLDOUT_FROM, last=HOLDOUT_TO):
    """临时把 combo 的测试段换成封存段（combo.py 不改；训练从 TRAIN_FROM 起、purge + embargo 不变）。"""
    old = C.FIRST_TEST, C.LAST_TEST
    C.FIRST_TEST, C.LAST_TEST = first, last
    try:
        yield
    finally:
        C.FIRST_TEST, C.LAST_TEST = old


# ---------------- 计算 ----------------

def build_features(base, spec):
    from . import registry as R
    from . import library as L
    feats, cats = {}, []
    for f in spec["features"]:
        g = (R.get(f["source"]) if f["kind"] == "main" else L.LIB_REGISTRY[f["source"]]).compute(base)
        feats[f["name"]] = f["direction"] * g
        cats.append(f["category"])
    return feats, cats


def _max_dd(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return np.nan
    nav = np.cumprod(1 + r)
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def window_stats(cand, bench, dates, lo, hi):
    """[lo, hi] 内的累计收益与最大回撤（候选、基准）。"""
    d = np.asarray(C.E.norm_dates(dates), dtype=object)
    m = (d >= lo) & (d <= hi) & np.isfinite(cand) & np.isfinite(bench)
    c, b = np.asarray(cand, float)[m], np.asarray(bench, float)[m]
    return {"window": [lo, hi], "days": int(m.sum()),
            "cum_candidate": float(np.prod(1 + c) - 1) if len(c) else np.nan,
            "cum_benchmark": float(np.prod(1 + b) - 1) if len(b) else np.nan,
            "cum_excess": float(np.prod(1 + c) - np.prod(1 + b)) if len(c) else np.nan,
            "max_dd_candidate": _max_dd(c), "max_dd_benchmark": _max_dd(b)}


def verdict(ex, by_year):
    a, b, t = ex["candidate"]["ann_return"], ex["benchmark"]["ann_return"], ex["nw_t"]
    ys = [by_year.get(y, {}).get("excess") for y in YEARS]
    vals = [a, b, t] + ys
    if any(v is None or not np.isfinite(v) for v in vals):
        return {"verdict": "无法评估", "conditions": None}
    cond = {"ann_beats_benchmark": bool(a > b), "nw_t_ge_2": bool(t >= PASS_NW_T),
            "no_year_below_minus_10pct": bool(all(y >= YEAR_EXCESS_FLOOR for y in ys))}
    return {"verdict": "存活" if all(cond.values()) else "淘汰", "conditions": cond}


def _quarter(x):
    return f"{x[:4]}Q{(int(x[4:6]) - 1) // 3 + 1}"


def run(base, spec, *, trials_path=None, register=True):
    """在已读入的 base（20200102..20251231）上算 3 个候选；每个候选登记 1 次试验（family = combo_holdout_2425）。"""
    from . import trials
    from . import holdout_data as HD
    meta = HD.strip_meta(base)
    d = check_dates(base)
    out = {"family": FAMILY, "window": [HOLDOUT_FROM, HOLDOUT_TO], "data": [d[0], d[-1]], "T": int(base["T"]),
           "N": int(base["N"]), "N_before_universe": meta.get("_n_before_universe"),
           "code_basis": spec["code_basis"], "nw_lags": NW_LAGS, "candidates": {},
           "cost_model": C.cost_model(), "n_features": len(spec["features"])}
    with patch_window():
        U = C.E.default_universe(base)
        X, cats = HD.stream_tensor(base, spec, U)          # D-SO2-9：逐个特征转排名（与 build_tensor 逐元素相同）
        out["peak_gb_after_features"] = HD.peak_gb()
        Y = C.targets(base, U)
        fwd = {h: C.E.forward_returns(base, h, seal_to=C.LAST_TEST) for h in (1, 5, 10, 20)}
        s0, s1 = B.window_idx(base["dates"], C.FIRST_TEST, C.LAST_TEST)
        if s1 - s0 < 3:
            raise RuntimeError("封存段交易日不足")
        bench = B.benchmark_daily_open(base, U)          # D-SO2-8：开盘到开盘
        out["benchmark"] = B.stats(bench[s0 + 1:s1])
        out["benchmark_by_year"] = {y: v["benchmark"] for y, v in
                                    B.excess_by_period(bench, bench, base["dates"], s0, s1, lambda x: x[:4]).items()}
        rp = C.default_portfolio(base)
        for c in spec["candidates"]:
            cfg = C.Config(**c)
            nz = []
            score = C.score_config(cfg, X, cats, Y, U, base["dates"], None, diag=nz)
            r = C.evaluate_config(cfg, score, base, U, fwd, fwd[1], None, rp)
            daily, _, _ = B.portfolio_daily(base, score, cfg.H, cfg.K, s0, s1)
            ex = B.excess(daily, bench, s0, s1, NW_LAGS)
            if abs(ex["candidate"]["ann_return"] - r["portfolio"]["ann_return"]) >= 1e-9:
                raise RuntimeError(f"{cfg.cid}：逐日收益的年化与组合引擎的年化对不上：停下")
            ex["by_year"] = B.excess_by_period(daily, bench, base["dates"], s0, s1, lambda x: x[:4])
            ex["by_quarter"] = B.excess_by_period(daily, bench, base["dates"], s0, s1, _quarter)
            ex["janfeb_2024"] = window_stats(daily, bench, base["dates"], *JANFEB_2024)
            ex["portfolio"] = r["portfolio"]
            ex["rank_ic_mean"], ex["rank_ic_t"] = r["rank_ic_mean"], r["rank_ic_t"]
            ex["rank_ic_size_neutral"] = r["rank_ic_size_neutral"]
            ex["constant"] = C.constant_diag(cfg, score, U, nz)
            ex.update(verdict(ex, ex["by_year"]))
            out["candidates"][cfg.cid] = ex
            if register:
                trials.register(STUDY, FAMILY, cfg.cid, {**c, "code_basis": spec["code_basis"], "spec_sha256": SPEC_SHA256},
                                HOLDOUT_FROM, HOLDOUT_TO,
                                {"ann_return": ex["candidate"]["ann_return"],
                                 "benchmark_ann": ex["benchmark"]["ann_return"], "ann_excess": ex["ann_excess"],
                                 "nw_t": ex["nw_t"], "verdict": ex["verdict"]},
                                note="D-SO2-7 封存段一次性检验", n_configs=1, _fallback_path=trials_path)
    out["peak_gb"] = HD.peak_gb()
    return out


# ---------------- 报告 ----------------

def _p(v):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.2f}%"


def _f(v, k=2):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{k}f}"


def _check_line(out):
    x = out.get("dso210")
    if not x:
        return "2020–2023 一致性核对已通过（运行前核对）。"
    return (f"2020–2023 一致性核对没有通过（不一致的特征：{', '.join(x['features_differ'])}），按 D-SO2-10 以本机数据为准："
            f"审查方裁定 {x['ruling']}；2022–23 年影响评估三个候选都满足接受标准（" +
            "，".join(f"{c} 重合度 {v['overlap_mean'] * 100:.1f}%、年化差 {v['ann_diff'] * 100:.2f} 个百分点"
                     for c, v in x["candidates"].items()) + "）。")


def to_markdown(out):
    b = out["benchmark"]
    L = ["# 组合候选的封存段检验（2024–2025，family=combo_holdout_2425，D-SO2-7）", "",
         "- 预登记：docs/HOLDOUT_PREREG.md；冻结 SPEC：docs/HOLDOUT_SPEC.json（sha256 " + SPEC_SHA256 + "）；"
         f"计算代码与 {out['code_basis']} 的哈希一致（基准模块与 " + ADDED_BASIS + " 一致；运行前已核对）。",
         f"- 数据 {out['data'][0]}..{out['data'][1]}（T={out['T']}，N={out['N']}）；封存段 {out['window'][0]}..{out['window'][1]}；"
         "不读 2026 年。训练：季度滚动、扩展窗口从 20200102 起，purge + embargo 与第五阶段相同。",
         f"- 股票范围（D-SO2-9）：本机读入 {out.get('N_before_universe')} 只，按快照导出端的规则（主板、窗口内有过成交、含已退市）"
         f"保留 {out['N']} 只；" + _check_line(out) + "峰值内存 {_f(out.get('peak_gb'))} GB"
         f"（特征全部转成排名后 {_f(out.get('peak_gb_after_features'))} GB）。",
         "- 基准（D-SO2-8）：同一股票池（红线 7）的主板等权组合，开盘到开盘的后复权收益，股票池按入场前一交易日判定，"
         f"持有期内退市记 −1，不扣费。超额 NW t 滞后 {out['nw_lags']} 天。",
         "- 每个候选登记 1 次试验。判定只用“存活 / 淘汰 / 无法评估”；结论由审查方裁定。", "",
         "## 判定（三条都满足才“存活”）", "",
         "| 候选 | 扣费后年化 | 基准年化 | ① 年化 > 基准 | 超额 NW t | ② NW t ≥ 2.0 | 2024 超额 | 2025 超额 | ③ 两年都不低于 −10% | 判定 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    yn = {True: "是", False: "否", None: "—"}
    for cid, x in out["candidates"].items():
        c = x.get("conditions") or {}
        y = x["by_year"]
        L.append(f"| {cid} | {_p(x['candidate']['ann_return'])} | {_p(x['benchmark']['ann_return'])} | "
                 f"{yn[c.get('ann_beats_benchmark')]} | {_f(x['nw_t'])} | {yn[c.get('nw_t_ge_2')]} | "
                 f"{_p(y.get('2024', {}).get('excess'))} | {_p(y.get('2025', {}).get('excess'))} | "
                 f"{yn[c.get('no_year_below_minus_10pct')]} | **{x['verdict']}** |")
    L += ["", "## 基准（同期主板等权，开盘到开盘）", "", "| 年化收益 | 年化 Sharpe | 最大回撤 | 天数 |", "|---|---|---|---|",
          f"| {_p(b['ann_return'])} | {_f(b['sharpe'])} | {_p(b['max_dd'])} | {b['days']} |", "",
          "## 描述性输出（不参与判定）", "",
          "| 候选 | 年化 Sharpe | 最大回撤 | 年化超额 | 逐日超额均值（年化） | 换手 | 持仓市值分位 | rank IC | rank IC t | 市值中性 rank IC |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cid, x in out["candidates"].items():
        p = x["portfolio"]
        L.append(f"| {cid} | {_f(x['candidate']['sharpe'])} | {_p(x['candidate']['max_dd'])} | {_p(x['ann_excess'])} | "
                 f"{_p(x['daily_excess_mean_ann'])} | {_f(p.get('turnover'))} | {_f(p.get('size_pctl_mean'), 3)} | "
                 f"{_f(x['rank_ic_mean'], 4)} | {_f(x['rank_ic_t'])} | {_f(x['rank_ic_size_neutral'], 4)} |")
    L += ["", "### 分季度超额（季度内年化：候选 − 基准；累计收益）", "",
          "| 候选 | 季度 | 候选年化 | 基准年化 | 超额 | 候选累计 | 基准累计 | 天数 |", "|---|---|---|---|---|---|---|---|"]
    for cid, x in out["candidates"].items():
        for q, v in sorted(x["by_quarter"].items()):
            L.append(f"| {cid} | {q} | {_p(v['candidate'])} | {_p(v['benchmark'])} | {_p(v['excess'])} | "
                     f"{_p(v['cum_candidate'])} | {_p(v['cum_benchmark'])} | {v['days']} |")
    L += ["", f"### 2024 年 1–2 月微盘股崩盘期间（{JANFEB_2024[0]}..{JANFEB_2024[1]}）", "",
          "| 候选 | 候选累计 | 基准累计 | 累计超额 | 候选最大回撤 | 基准最大回撤 | 天数 |", "|---|---|---|---|---|---|---|"]
    for cid, x in out["candidates"].items():
        j = x["janfeb_2024"]
        L.append(f"| {cid} | {_p(j['cum_candidate'])} | {_p(j['cum_benchmark'])} | {_p(j['cum_excess'])} | "
                 f"{_p(j['max_dd_candidate'])} | {_p(j['max_dd_benchmark'])} | {j['days']} |")
    L += ["", "### 按 R3 状态分组", "",
          "- 不可用：regime 的窗口守卫（family_registry.read_window）拒绝没有 forward_start 的家族读 2023-12-29 以后的数据；"
          "守卫不改（红线 4），所以本检验不报 R3 分组。", "",
          "## 说明", "",
          "- 判定未通过的候选：归档，不调参、不重测；不读 2026 年 1–9 月。",
          "- 只报原始统计量；结论由审查方裁定。"]
    if any(x.get("constant", {}).get("constant_score") for x in out["candidates"].values()):
        L.append("- 注意：有候选在封存段分数恒定（D-SO2-6 机械标准），见 JSON 的 constant 字段。")
    if out.get("dso210"):
        L += [""] + dso210_disclosure(out["dso210"])
    return "\n".join(L) + "\n"


DSO210_AUTH = "AUTH:DSO210-PROCEED"


def dso210_disclosure(x):
    """“D-SO2-10 披露”小节（审查方 10-18 15:50 / 15:45，补充七第 2 条、补充八第 1 条）。只在走 D-SO2-10 放行路径时出现。"""
    c = x.get("candidates", {})
    rows = [f"| {cid} | {v['overlap_mean'] * 100:.1f}% | {v['ann_diff'] * 100:.2f} 个百分点 |" for cid, v in c.items()]
    return ["## D-SO2-10 披露", "",
            f"- **裁定编号 {x['ruling']}**；用户签发 `{DSO210_AUTH}`。",
            "- 2020–2023 一致性核对没有通过。D-SO2-10 接受标准第 2、3 条满足（下表）；**第 1 条（“差异归因于导出后的数据更新”）"
            "按原文不成立**：差异并不都来自导出后的更新。由用户裁定继续，理由是差异来源已查明、不是代码不一致、量级可以忽略。",
            f"- 不一致的特征：{', '.join(x.get('features_differ', [])) or '—'}。",
            "", "| 候选 | 2022–23 平均持仓重合度 | Top-K 扣费年化差 |", "|---|---|---|", *rows, "",
            "- **三类差异来源**：",
            "  1. **导出规则过滤**：快照导出时按“报告期 ≤ 20231231”剔除了前十大股东、股东户数的行，按“解禁日 ≤ 20231229”剔除了"
            "解禁行（解禁比例 202312 的 446 处差异）；本机 PIT 读取没有这两条过滤。",
            "  2. **源数据日期错误**：前十大股东和股东户数里有公告日早于报告期的行（报告期 20241130、20241208、20240104，"
            "2023 年 12 月就已生效）。",
            "  3. **导出后的更新**：快照导出以后，本机公告类表又有回补。",
            "- **轻微前视的可能**：PIT 读取没有拦截公告日早于报告期的行，2024–25 年可能存在同类轻微前视。冻结的计算代码不改；"
            "之后的研究由单独的 PR 在读取时剔除这类行（不进入本检验）。",
            f"- 运行前核对的数据指纹（四张公告类表）与影响评估报告一致：{', '.join(sorted((x.get('fingerprint') or {}).keys())) or '—'}。"]
