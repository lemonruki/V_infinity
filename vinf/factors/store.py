# -*- coding: utf-8 -*-
"""L2 平台自有因子库（REVIEW_033 §四.1）：只读 relay，逐日增量计算 A1016 的 7 个输入
因子，写入按年分区的 parquet store（不写 factor_daily_v2）。

布局：out/factor_store/a1016_inputs/year=YYYY/data.parquet + _meta.json
- 版本 relay_v1，公式=runner gpt286b_runner_p1.py L96-166 逐字（见 rebuild.py）；
- vol20=股、amount20=vol20×未复权 close、turn5=%（daily_basic 当日）；
- 已知算法缺陷（REVIEW_033 §三.4，记档不改）：ret63/ret21/rsi14 用不复权价；
- 行序=代码升序（composite 同值并列按此序；与 runner SQL rowid 序在并列时才可能不同，
  实测量级为零，黄金测试已过）。
"""
import json
import os
import time

import pandas as pd

from .rebuild import rebuild_a1016_inputs, FACT7

STORE_DIR = os.environ.get("VINF_FACTOR_STORE", r"D:\stockdb\vinf_factors\out\factor_store\a1016_inputs")
META = {
    "store": "a1016_inputs",
    "version": "relay_v1",
    "source": "tushare_relay.db daily/daily_basic/index_daily(399001.SZ) 只读",
    "formulas": "runner gpt286b_runner_p1.py L96-166 逐字（指数日历槽位、64 槽硬剔除）",
    "units": {"vol20": "股", "amount20": "元(=vol20×未复权close)", "turn5": "%(当日)"},
    "known_defect": "ret63/ret21/rsi14 用不复权 close（REVIEW_033 §三.4 记档，端口不改）",
}


def _year_path(year: str):
    d = os.path.join(STORE_DIR, f"year={year}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "data.parquet")


def _atomic_to_parquet(df, path):
    """R3：临时文件 + os.replace 原子替换（写一半崩溃不留半个文件）。"""
    import tempfile
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".parquet.tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _atomic_write_json(obj, path):
    """R3：_meta.json 原子写。"""
    import tempfile
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".json.tmp")
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def store_dates() -> set:
    """store 已覆盖的日期集合。"""
    out = set()
    if not os.path.isdir(STORE_DIR):
        return out
    for f in sorted(os.listdir(STORE_DIR)):
        if f.startswith("year="):
            p = os.path.join(STORE_DIR, f, "data.parquet")
            if os.path.exists(p):
                out.update(str(x) for x in pd.read_parquet(p, columns=["date"])["date"].unique())
    return out


_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ↑ vinf 包根目录（store.py 在 vinf/factors/ 下，上两级 = vinf/）


def _seal_check_store(start, end):
    """REVIEW_092 §4.2：因子仓守卫——score_v2/ret21/ret63 即策略产物。
    不带范围时默认截到 20200102-20251231；读 2026+ 需生产通道
    （调用栈含 planfill/jobs 模块豁免——unseal_registry 白名单同源）。
    日期非法或研究脚本读 2026+ 一律拒绝（失败即关闭）。"""
    _s = start if start is not None else "20200102"
    _e = end if end is not None else "20251231"
    for _x in (_s, _e):
        if not (isinstance(_x, str) and len(_x) == 8 and _x.isdigit()):
            raise ValueError(f"store 日期非法: {_x!r}（须 YYYYMMDD 字符串）")
    if _e >= "20260101":
        import inspect
        # REVIEW_099 二.1：改用解析后的绝对路径精确比对（不再子串匹配）
        # 2026-10-11 撤掉了违规加入的 q0_ 前缀白名单
        _PROD_MODS = {
            os.path.normpath(os.path.join(_PKG_ROOT, "bt", "planfill.py")),
            os.path.normpath(os.path.join(_PKG_ROOT, "ops", "jobs.py")),
            os.path.normpath(os.path.join(_PKG_ROOT, "factors", "rebuild.py")),
        }
        ok = any(os.path.normpath(os.path.abspath(f.filename or "")) in _PROD_MODS
                 for f in inspect.stack()[1:14])
        if not ok:
            from vinf.research.protocol import ResearchSealedError
            raise ResearchSealedError(
                f"因子仓读取 [{_s},{_e}] 触及 2026+ 封存段——score_v2 即策略"
                f"分数，研究读取须先登记；生产通道（planfill/jobs/rebuild）"
                f"豁免（REVIEW_092 §4.2；REVIEW_099 二.1 精确比对）")


def _s10_family_check(end, family):
    """S10 R5（REVIEW_101 一.3）：family=None 只有生产路径可放行。
    非 A1016 的 family 读 2024+ 须 guard_range 注册 purpose=holdout_2425。"""
    from vinf.research.protocol import is_production_caller
    if family is None:
        if is_production_caller():
            return end    # 生产（按调用栈路径判定）
        raise ValueError(
            "因子仓读取须显式传 family 参数（S10 R5）。"
            "family='A1016' → 现行规则；其他 → 截到 20231229")
    if family == "A1016" or family.startswith("A1016_"):
        return end
    from vinf.research.protocol import SEAL3_TO
    _e = str(end or "20251231")
    if _e > SEAL3_TO:
        from vinf.research.protocol import check_holdout_access
        check_holdout_access(str(family))
    return end


def load_store(start=None, end=None, family=None) -> pd.DataFrame:
    """读全库（可带范围；§4.2 守卫 + S10 holdout 切分）。"""
    _seal_check_store(start, end)
    start = start or "20200102"
    end = _s10_family_check(end or "20251231", family)
    frames = []
    if os.path.isdir(STORE_DIR):
        for f in sorted(os.listdir(STORE_DIR)):
            if f.startswith("year="):
                p = os.path.join(STORE_DIR, f, "data.parquet")
                if os.path.exists(p):
                    frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "code"] + FACT7)
    if start:
        df = df[df.date >= start]
    if end:
        df = df[df.date <= end]
    return df.sort_values(["date", "code"], kind="stable").reset_index(drop=True)


def upsert_dates(con, dates) -> dict:
    """对给定日期重算截面并写入 store（同日重算=替换）。返回写入统计。"""
    wrote = {}
    for d in dates:
        d = str(d)
        df, _, _ = rebuild_a1016_inputs(con, start=d, end=d)
        year = d[:4]
        p = _year_path(year)
        old = pd.read_parquet(p) if os.path.exists(p) else None
        if old is not None:
            old = old[old.date != d]
        new = pd.concat([old, df], ignore_index=True) if old is not None else df
        new = new.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
        _atomic_to_parquet(new, p)
        wrote[d] = len(df)
    _atomic_write_json({**META, "updated_at": time.strftime("%F %T"), "dates": sorted(store_dates())},
                       os.path.join(STORE_DIR, "_meta.json"))
    return wrote


def bootstrap_from_parquet(parquet_path) -> dict:
    """一次性导入全量重建 parquet（分区落盘）。"""
    df = pd.read_parquet(parquet_path)
    n = {}
    for year, g in df.groupby(df.date.str[:4]):
        p = _year_path(year)
        g = g.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
        _atomic_to_parquet(g, p)
        n[year] = len(g)
    _atomic_write_json({**META, "updated_at": time.strftime("%F %T"), "dates": sorted(store_dates())},
                       os.path.join(STORE_DIR, "_meta.json"))
    return n


# ===== v2 月度因子仓（用户 2026-10-08 任务 5：按月分区、float32、定义版本化）=====
# a1016_inputs（按年，float64，7 因子）保持不动；本节新增 a1016_v2：7 因子 + A1016
# composite score，month=YYYY-MM 分区，float32。日历规则：index_daily 399001.SZ 向前
# 用 trade_cal 补（已验证 idx ⊆ cal，差异仅 2019-12 前；20191202+ 段与逐年仓同轴）。
import bisect
import calendar as _cal

import numpy as np

STORE2_DIR = os.environ.get(
    "VINF_FACTOR_STORE2", r"D:\stockdb\vinf_factors\out\factor_store\a1016_v2")
WARMUP_SLOTS = 70            # 分块轴前置槽位（最大窗口 64 + 余量）

META2 = {
    "store": "a1016_v2",
    "version": "2.0.0",
    "partition": "month=YYYY-MM",
    "dtype": "float32（date/code 除外）",
    "columns": ["date", "code"] + FACT7 + ["score_runner", "score_v2"],
    "factors": "vinf/factors/rebuild.py rebuild_a1016_inputs（runner L96-166 逐字；"
               "同 a1016_inputs/relay_v1 公式）",
    "score_runner": "scores_from_grid 应用于本仓 7 因子（runner 逐字口径=raw 三因子；"
                    "与线上 gpt286b 因子任务同口径）——参考列",
    "score_v2": "权威分数（REVIEW_075 二.1）：ret63/ret21/rsi14 用 hfq=close×adj_factor"
                "重算后 composite（= t1b_grid.build_v2 口径）；B1/B2 前推账户与 G2 回溯"
                "一律用本列",
    "calendar": "index_daily 399001.SZ ∪ trade_cal（向前补 2015-06 起；构建时断言 "
                "idx⊆cal，20191202+ 与 index_daily 完全一致）",
    "warmup": f"分块轴前置 {WARMUP_SLOTS} 槽；relay daily 起点 20150601，首行实际 ≈2015-09",
    "known_defect": META["known_defect"],
}


def unified_calendar(con):
    """统一日历：index_daily 399001.SZ 全序列 + trade_cal 向前补到 daily 起点。
    返回升序日期列表。断言 idx ⊆ cal（否则拒绝，保证 20191202+ 段与旧逐年仓同轴）。"""
    idx = [str(r[0]) for r in con.execute(
        "SELECT trade_date FROM index_daily WHERE ts_code='399001.SZ' ORDER BY trade_date")]
    if not idx:
        raise RuntimeError("index_daily 399001.SZ 为空")
    dmin = con.execute("SELECT MIN(trade_date) FROM daily").fetchone()[0]
    cal = [str(r[0]) for r in con.execute(
        "SELECT cal_date FROM trade_cal WHERE is_open='1' AND cal_date>=? AND cal_date<=? "
        "ORDER BY cal_date", (dmin, idx[-1]))]
    extra = set(idx) - set(cal)
    if extra:
        raise RuntimeError(f"日历不一致：{len(extra)} 个指数日不在 trade_cal，"
                           f"如 {sorted(extra)[:3]}")
    return cal


def _hfq_trio_on_axis(con, axis, df):
    """月块轴上重算 hfq 三因子（ret63/ret21/rsi14，公式与 build_v2 逐字：
    hfq = close×adj_factor；不施 elig 掩码）。返回 {date: {col: np.ndarray}}，
    数组行序 = 当日 df 按代码升序后的顺序。"""
    a0, a1 = axis[0], axis[-1]
    px = pd.read_sql_query(
        "SELECT d.ts_code, d.trade_date, d.close, a.adj_factor FROM daily d LEFT JOIN adj_factor a ON d.ts_code=a.ts_code AND d.trade_date=a.trade_date WHERE d.ts_code IN (SELECT DISTINCT ts_code FROM daily WHERE ts_code NOT LIKE '%.BJ') AND d.ts_code NOT LIKE '%.BJ' AND d.trade_date>=? AND d.trade_date<=?",
        con, params=[a0, a1])
    if px.empty:
        return {}
    px["code"] = px.ts_code.str[:6]
    for c in ("close", "adj_factor"):
        px[c] = pd.to_numeric(px[c], errors="coerce")
    di = {d: t for t, d in enumerate(axis)}
    # 全窗口代码全集（REVIEW_075 验证教训：build_v2 的三因子对非 elig 股也有值，
    # 其 rank 池是全市场——score_v2 必须在全截面打分，否则百分位系统性偏移）
    codes = sorted(set(px.code.unique()) | set(df.code.unique()))
    ci = {c: j for j, c in enumerate(codes)}
    T, N = len(axis), len(codes)
    hfq = np.full((T, N), np.nan)
    ii = px.trade_date.astype(str).map(di).to_numpy()
    jj = px.code.map(ci).to_numpy()
    m = ~pd.isna(ii) & ~pd.isna(jj)
    hfq[ii[m].astype(int), jj[m].astype(int)] = (
        px.close.to_numpy()[m] * px.adj_factor.to_numpy()[m])
    cl = pd.DataFrame(hfq, index=axis)
    ret63 = (hfq / np.roll(hfq, 63, axis=0) - 1)
    ret63[:63] = np.nan
    ret21 = (hfq / np.roll(hfq, 21, axis=0) - 1)
    ret21[:21] = np.nan
    dif = cl.diff()
    up = dif.clip(lower=0).rolling(14, min_periods=14).sum()
    dn = (-dif.clip(upper=0)).rolling(14, min_periods=14).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi14 = (100 * up / (up + dn)).to_numpy().copy()
    rsi14[(up + dn).to_numpy() == 0] = 50.0
    days = {}
    for d in sorted(set(str(x) for x in df.date.unique())):
        t = di[d]
        days[d] = {"ret63": ret63[t], "ret21": ret21[t], "rsi14": rsi14[t]}
    return {"codes": codes, "days": days}


def build_month(con, ym):
    """构建单月分区（ym='YYYY-MM'）：因子 + score，float32。返回行数。
    分块轴 = 统一日历[月前 70 槽 .. 月末]；窗口全部相对位置 → 与全轴结果逐位一致。"""
    from .rebuild import rebuild_a1016_inputs
    from vinf.strategies.a1016_port import scores_from_grid
    cal = unified_calendar(con)
    y, m = int(ym[:4]), int(ym[5:7])
    first = f"{y:04d}{m:02d}01"
    last = f"{y:04d}{m:02d}{_cal.monthrange(y, m)[1]:02d}"
    i0 = bisect.bisect_left(cal, first)
    i1 = bisect.bisect_right(cal, last)
    if i0 >= i1:
        return 0
    axis = cal[max(0, i0 - WARMUP_SLOTS):i1]
    df, _, _ = rebuild_a1016_inputs(con, start=first, end=last, calendar_dates=axis)
    if df.empty:
        return 0
    # score_v2 的 hfq 三因子：月块轴上按相对窗口重算（≤64 槽，与全轴逐位一致）
    hfq3 = _hfq_trio_on_axis(con, axis, df)
    # 逐日截面（行序=代码升序，与 load_score 从仓重建的行序一致）
    parts = []
    for d, g in df.groupby("date", sort=True):
        g = g.sort_values("code", kind="stable").reset_index(drop=True)
        fr = g[FACT7].copy()
        fr.index = g.code.tolist()          # 代码做 index：is_bj 按代码判（runner 语义）
        s = scores_from_grid(fr)
        g["score_runner"] = np.nan
        if s is not None and len(s):
            g["score_runner"] = [s.get(c, np.nan) for c in g.code]
        g["score_v2"] = np.nan
        parts.append(g)
    # score_v2：build_v2 语义 = 全截面（该日全部有价代码，代码升序行序）打分。
    # 4 因子仅 elig 行有值（同 build_v2 从 store 载入），三因子来自 hfq 全集。
    full_codes = hfq3["codes"]
    ci_full = {c: j for j, c in enumerate(full_codes)}
    by_date = {str(d): gg for d, gg in df.groupby("date", sort=True)}
    for g in parts:
        d = str(g["date"].iloc[0])
        cols = hfq3["days"].get(d)
        if cols is None:
            continue
        N = len(full_codes)
        frame = pd.DataFrame(np.nan, index=full_codes, columns=FACT7)
        gg = by_date[d]
        for c in ("a101_6", "turn5", "vol20", "amount20"):
            frame.loc[list(gg.code), c] = gg[c].to_numpy()
        for c in ("ret63", "ret21", "rsi14"):
            frame[c] = cols[c]
        s2 = scores_from_grid(frame)
        if s2 is not None and len(s2):
            g["score_v2"] = [s2.get(c, np.nan) for c in g.code]
    out = pd.concat(parts, ignore_index=True)
    for c in FACT7 + ["score_runner", "score_v2"]:
        out[c] = out[c].astype("float32")
    out = out.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    d = os.path.join(STORE2_DIR, f"month={ym}")
    os.makedirs(d, exist_ok=True)
    _atomic_to_parquet(out, os.path.join(d, "data.parquet"))
    return len(out)


def build_range(con, start_ym="2015-06", end_ym="2026-09", rebuild_existing=False):
    """逐月构建（幂等：已有分区默认跳过）。返回 {ym: rows}。"""
    wrote = {}
    cy, cm = int(start_ym[:4]), int(start_ym[5:7])
    ey, em = int(end_ym[:4]), int(end_ym[5:7])
    while (cy, cm) <= (ey, em):
        ym = f"{cy:04d}-{cm:02d}"
        d = os.path.join(STORE2_DIR, f"month={ym}", "data.parquet")
        if os.path.exists(d) and not rebuild_existing:
            wrote[ym] = -1                          # 已存在
        else:
            wrote[ym] = build_month(con, ym)
            print(f"[store2] {ym}: {wrote[ym]} 行", flush=True)
        cm += 1
        if cm == 13:
            cy, cm = cy + 1, 1
    _atomic_write_json({**META2, "updated_at": time.strftime("%F %T"), "months": sorted(
        x for x in os.listdir(STORE2_DIR) if x.startswith("month="))},
        os.path.join(STORE2_DIR, "_meta.json"))
    return wrote


def load_store2(start=None, end=None, family=None) -> pd.DataFrame:
    """读 v2 月度仓（可带范围；§4.2 守卫 + S10 holdout 切分）。"""
    _seal_check_store(start, end)
    start = start or "20200102"
    end = _s10_family_check(end or "20251231", family)
    frames = []
    if os.path.isdir(STORE2_DIR):
        for f in sorted(os.listdir(STORE2_DIR)):
            if not f.startswith("month="):
                continue
            p = os.path.join(STORE2_DIR, f, "data.parquet")
            if os.path.exists(p):
                frames.append(pd.read_parquet(p))
    df = (pd.concat(frames, ignore_index=True) if frames
          else pd.DataFrame(columns=["date", "code"] + FACT7 + ["score_runner", "score_v2"]))
    if len(df) and "score" in df.columns and "score_runner" not in df.columns:
        df = df.rename(columns={"score": "score_runner"})
    if start:
        df = df[df.date >= start]
    if end:
        df = df[df.date <= end]
    return df.sort_values(["date", "code"], kind="stable").reset_index(drop=True)


def store2_months() -> list:
    if not os.path.isdir(STORE2_DIR):
        return []
    return sorted(x[6:] for x in os.listdir(STORE2_DIR) if x.startswith("month="))


def load_preferred(start=None, end=None, family=None) -> pd.DataFrame:
    """优先 v2 月度仓（含 2016-2019），否则回退逐年仓（S10 同步）。"""
    if store2_months():
        return load_store2(start, end, family=family)
    return load_store(start, end, family=family)
