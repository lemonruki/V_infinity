# -*- coding: utf-8 -*-
"""D1a：设计期研究快照的导出（Zcode 在本机运行；入口 scripts/export_research_snapshot.py）。

快照只含设计期（20200102..20231229）的数据，供云端会话做设计期研究；2024 年以后的检验仍然只在本机做。

内容（全部 parquet，zstd 压缩，单个文件 ≤ 90MB，超过就分片）：
- base_grids：load_base + augment_base 产出的 T×N 网格，长表（trade_date, ts_code, 各网格列）；
- dividends：除权事件（ts_code, ex_date, cash, bo, co）；
- codes：股票范围（窗口内有过成交的主板股票，含已退市），ts_code + board；
- trade_cal：交易日历（只到 20231229）；
- raw/<表名>：PITGrids 读的原始表，按 TABLE_SPECS 的日期规则过滤，只保留 PITGrids 用到的列；
- MANIFEST.json：每个文件的 sha256、行数、字节数、各日期列的最小值和最大值，以及导出代码的 commit。

封存硬约束（validate_frame / validate_dir；任何一条不满足就整体失败，临时目录整个删除，不留半成品）：
1. 所有文件里所有日期列（列名以 date 结尾，或 trade_date / ann_date / end_date 等）的最大值 ≤ 20231229；
2. 财报类表最早到 20170101，而且 ann_date、f_ann_date 都 ≤ 20231229（2024 年才公告的 2023 年年报不能进）；
3. 不导出任何“窗口之后才知道”的静态字段：delist_date、dl_map、list_status、is_new、name（当前名称）等列一律禁止；
   不导出 namechange、stock_basic 这类表；行业成分在窗口之后才退出的，out_date 置空（截至 20231229 的状态）；
   退市只以截至 20231229 的状态网格（base_grids.delist）导出；
4. 读取一律经过 S10 守卫，family = research_snapshot（load_base 带 family；原始表逐表过 pit_grids.s10_guard）。
窗口前的读取只有三类，都沿用已裁定的例外：财报类表最早到 20170101（C3c 裁定）；top10_holders 为判断“是否首次公告”
往前看 3 年，**只导出键和日期列，数值列置空**（C3a 裁定 3：窗口前只读日期，不读数值）；daily_basic 的 float_share
（D-R1b-8：窗口前公告、解禁日在窗口内的限售解禁，只导出公告日之前最近一个交易日的那一行，最早到 20170101，
**其他数值列置空**）。

可复现（D-D1-6 裁定）：工作区有未提交改动、或取不到 commit 时拒绝导出（清单里的 commit 必须能还原导出代码）。
"""
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

START, END = "20200102", "20231229"
FIN_FLOOR = "20170101"
PRE_KEYS_FROM = "20170102"                      # top10 窗口前 3 年（只导出键和日期）
FAMILY = "research_snapshot"
MAX_FILE_BYTES = 90 * 1024 * 1024
PILOT_BYTES = 50 * 1024 * 1024
COMPRESSION = "zstd"

FORBIDDEN_COLUMNS = {"delist_date", "dl_map", "list_status", "is_new", "name", "list_date",
                     "delist_src", "fullname", "enname"}
FORBIDDEN_TABLES = {"namechange", "stock_basic", "stock_basic_L", "stock_basic_D", "stock_basic_P"}
FIN_TABLES = ("income", "balancesheet", "cashflow")

# base 里的网格（load_base + augment_base）；dl_map 是未来静态字段，dividends / codes / board 另存
GRID_FLOAT = ("ohfq", "chfq", "dn_h", "raw_open", "raw_close", "amount", "total_mv")
GRID_BOOL = ("one_word_up", "one_word_dn", "close_lu", "close_ld", "traded", "delist", "st", "s_prefix",
             "limit_up_open", "open_le_dn")
GRID_UINT8 = ("st_kind",)
BASE_NOT_EXPORTED = {"dl_map"}

# 原始表：(列, 规则)。规则：
#   trade：trade_date ∈ [START, END]
#   ann：  ann_date ∈ [START, END]；pre_keys=True 时另导出 [PRE_KEYS_FROM, START) 的键和日期（数值置空）
#   fin：  COALESCE(f_ann_date, ann_date) ∈ [FIN_FLOOR, END] 且 ann_date ≤ END 且 f_ann_date ≤ END
#   其余见 _select
TABLE_SPECS = {
    "daily": (("ts_code", "trade_date", "open", "high", "low", "close"), "trade"),
    "stk_limit": (("ts_code", "trade_date", "up_limit", "down_limit"), "trade"),
    "daily_basic": (("ts_code", "trade_date", "turnover_rate", "volume_ratio", "pe_ttm", "pb", "circ_mv",
                     "total_mv", "float_share"), "trade"),
    "moneyflow": (("ts_code", "trade_date", "buy_sm_amount", "sell_sm_amount", "buy_md_amount",
                   "sell_md_amount", "buy_lg_amount", "sell_lg_amount", "buy_elg_amount",
                   "sell_elg_amount", "net_mf_amount"), "trade"),
    "margin_detail": (("ts_code", "trade_date", "rzye", "rzmre"), "trade"),
    "limit_list_d": (("ts_code", "trade_date", "limit", "fd_amount"), "trade"),
    "top_inst": (("ts_code", "trade_date", "exalter", "buy", "sell", "net_buy"), "trade"),
    "block_trade": (("ts_code", "trade_date", "price", "amount"), "trade"),
    "cyq_perf": (("ts_code", "trade_date", "winner_rate", "weight_avg", "cost_15pct", "cost_50pct",
                  "cost_85pct"), "trade"),
    "top10_holders": (("ts_code", "ann_date", "end_date", "hold_ratio"), "ann_pre_keys"),
    "forecast": (("ts_code", "ann_date", "end_date", "type", "p_change_min", "p_change_max"), "ann"),
    "express": (("ts_code", "ann_date", "end_date", "yoy_net_profit"), "ann"),
    "stk_holdertrade": (("ts_code", "ann_date", "holder_type", "in_de", "change_ratio"), "ann"),
    "repurchase": (("ts_code", "ann_date", "proc", "amount", "vol", "high_limit"), "ann"),
    "stk_holdernumber": (("ts_code", "ann_date", "end_date", "holder_num"), "ann"),
    "income": (("ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p",
                "revenue"), "fin"),
    "index_member_all": (("ts_code", "l1_code", "in_date", "out_date"), "sw"),
    "share_float": (("ts_code", "ann_date", "float_date", "float_share"), "float"),
    "pledge_stat": (("ts_code", "end_date", "pledge_ratio"), "end"),
    "stk_surv": (("ts_code", "surv_date", "rece_org"), "surv"),
}
KEY_COLS = {"ts_code", "ann_date", "end_date", "trade_date", "f_ann_date", "in_date", "out_date",
            "float_date", "surv_date", "report_type"}


class SnapshotError(RuntimeError):
    """违反封存硬约束：整次导出失败。"""


# ---------------- 守卫与校验 ----------------

def is_date_col(c):
    return c == "date" or c.endswith("_date") or c in ("cal_date",)


def _dates(s):
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    bad = v[~v.str.fullmatch(r"\d{8}")]
    if len(bad):
        raise SnapshotError(f"日期列含非 YYYYMMDD 的值：{sorted(set(bad))[:3]}")
    return v


PRE_ALLOWED = {                                    # 窗口前允许的行：表 → (日期列, 最早日期, 可以有值的非键列)
    "top10_holders": ("ann_date", PRE_KEYS_FROM, ()),
    "daily_basic": ("trade_date", FIN_FLOOR, ("float_share",)),
}


def validate_frame(table, df, universe=None):
    """单个表的封存检查；返回 {日期列: [min, max]}。"""
    if table in FORBIDDEN_TABLES or table.split("/")[-1] in FORBIDDEN_TABLES:
        raise SnapshotError(f"禁止导出表 {table}（含窗口之后的改名、退市等静态信息）")
    bad_cols = sorted(set(df.columns) & FORBIDDEN_COLUMNS)
    if bad_cols:
        raise SnapshotError(f"{table} 含禁止导出的未来静态字段 {bad_cols}")
    ranges = {}
    for c in df.columns:
        if not is_date_col(c):
            continue
        v = _dates(df[c])
        if len(v):
            lo, hi = v.min(), v.max()
            if hi > END:
                raise SnapshotError(f"{table}.{c} 最大值 {hi} 晚于封存线 {END}")
            ranges[c] = [lo, hi]
    name = table.split("/")[-1]
    if name in FIN_TABLES:
        for c in ("ann_date", "f_ann_date"):
            if c in ranges and ranges[c][0] < FIN_FLOOR:
                raise SnapshotError(f"{table}.{c} 最小值 {ranges[c][0]} 早于 {FIN_FLOOR}")
    elif name in TABLE_SPECS or table == "base_grids":
        # 窗口前的行：只有 PRE_ALLOWED 里的表允许（top10_holders 只能有键和日期列、不早于 PRE_KEYS_FROM；
        # daily_basic 只能有 float_share、不早于 FIN_FLOOR）；share_float 的公告日可以早于窗口
        # （解禁安排，D-R1b-7），按 float_date 选行
        checks = ("trade_date",) if name == "share_float" else ("trade_date", "ann_date")
        for c in checks:
            if c not in df.columns:
                continue
            d = df[c].astype("string").fillna("").str.strip()
            pre = (d != "") & (d < START)
            if not pre.any():
                continue
            rule = PRE_ALLOWED.get(name)
            num = [x for x in df.columns if x not in KEY_COLS and (rule is None or x not in rule[2])]
            if rule is None or rule[0] != c or df.loc[pre, num].notna().any().any() \
                    or (d[pre] < rule[1]).any():
                raise SnapshotError(f"{table}.{c} 有早于窗口 {START} 的行（只有 top10_holders 允许键和日期列、"
                                    f"不早于 {PRE_KEYS_FROM}；daily_basic 只允许 float_share、不早于 {FIN_FLOOR}）")
    if universe is not None and "ts_code" in df.columns:
        out = set(df["ts_code"].astype(str).str[:6]) - set(universe)
        if out:
            raise SnapshotError(f"{table} 含股票范围以外的代码 {sorted(out)[:3]}")
    return ranges


# ---------------- 读取 ----------------

def _guard(family):
    from vinf.data.pit_grids import s10_guard
    s10_guard(family, START, END)                 # family 必填；窗口在设计期内


def _columns(con, table):
    return [r[1] for r in con.execute(f"PRAGMA table_info([{table}])")]


def _select(con, table, cols, rule, family):
    """按规则读一张原始表（只读需要的列）。缺表返回 None；缺列直接报错（与 PITGrids 一致）。"""
    _guard(family)
    have = _columns(con, table)
    if not have:
        return None
    use = [c for c in cols if c in have]
    if table == "income" and "f_ann_date" not in have:
        use = [c for c in use if c != "f_ann_date"]
    miss = [c for c in cols if c not in have and not (c == "f_ann_date" and table in FIN_TABLES)]
    if miss:
        raise KeyError(f"{table} 缺少列 {miss}")
    sel = ", ".join(f"[{c}]" for c in use)
    q = lambda where, params: pd.read_sql_query(f"SELECT {sel} FROM [{table}] WHERE {where}", con,  # noqa: E731
                                                params=params)
    if rule == "trade":
        return q("trade_date>=? AND trade_date<=?", (START, END))
    if rule in ("ann", "ann_pre_keys"):
        df = q("ann_date>=? AND ann_date<=?", (START, END))
        if rule == "ann_pre_keys":
            keys = [c for c in use if c in KEY_COLS]
            pre = pd.read_sql_query(f"SELECT DISTINCT {', '.join(keys)} FROM [{table}] "
                                    "WHERE ann_date>=? AND ann_date<?", con, params=(PRE_KEYS_FROM, START))
            for c in use:
                if c not in keys:
                    pre[c] = None                 # 窗口前只导出键和日期，数值列置空
            df = pd.concat([pre[use], df], ignore_index=True)
        return df
    if rule == "fin":
        has_f = "f_ann_date" in use
        ann = "COALESCE(NULLIF(f_ann_date,''), ann_date)" if has_f else "ann_date"
        extra = " AND (f_ann_date IS NULL OR f_ann_date='' OR f_ann_date<=?)" if has_f else ""
        params = (FIN_FLOOR, END, END) + ((END,) if has_f else ())
        return q(f"{ann}>=? AND {ann}<=? AND ann_date<=?{extra}", params)
    if rule == "sw":
        df = q("in_date<=?", (END,))
        out = df["out_date"].astype("string").fillna("").str.strip()
        df["out_date"] = out.where((out != "") & (out <= END), None)      # 窗口之后才退出 → 截至 END 仍在册
        return df
    if rule == "float":
        lo = (pd.Timestamp(START) - pd.Timedelta(days=7)).strftime("%Y%m%d")
        return q("float_date>=? AND float_date<=? AND ann_date<=?", (lo, END, END))
    if rule == "end":
        return q("end_date>=? AND end_date<=?", (START, END))
    if rule == "surv":
        return q("surv_date>=? AND surv_date<=?", (START, END))
    raise ValueError(rule)


def float_base_pre(con, family, share_float):
    """D-R1b-8：窗口前公告、解禁日在窗口内的限售解禁，各导出公告日之前最近一个（float_share 有值的）交易日的
    daily_basic 行，只有 ts_code、trade_date、float_share 三列有值，trade_date ∈ [FIN_FLOOR, START)。
    PITGrids.float_events 在快照上取到的分母与本机完全相同（它取的就是公告日之前最近的有值行）。"""
    _guard(family)
    if share_float is None or not len(share_float):
        return pd.DataFrame(columns=["ts_code", "trade_date", "float_share"])
    ann = share_float["ann_date"].astype(str).str.strip()
    need = share_float.loc[(ann < START) & (ann > FIN_FLOOR), ["ts_code"]].assign(ann=ann)
    rows = []
    for code, a in need.drop_duplicates().itertuples(index=False):
        r = con.execute("SELECT ts_code, trade_date, float_share FROM daily_basic WHERE ts_code=? "
                        "AND trade_date>=? AND trade_date<? AND float_share IS NOT NULL AND float_share<>'' "
                        "ORDER BY trade_date DESC LIMIT 1", (code, FIN_FLOOR, a)).fetchone()
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows, columns=["ts_code", "trade_date", "float_share"]).drop_duplicates()


def default_loader(con, family):
    """真实数据：research_engine.load_base（带 family 守卫，截到 END）+ engine2.augment_base。"""
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(root, "scripts"))
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    return augment_base(load_base(con, start=START, end=END, family=family), con)


# ---------------- 组装 ----------------

def universe_mask(base):
    """窗口内有过成交的主板股票（含已退市）。"""
    board = np.asarray(base["board"])
    return (board == 2) & np.asarray(base["traded"], bool).any(axis=0)


def base_frames(base):
    dates = [str(d) for d in base["dates"]]
    if dates and dates[-1] > END:
        raise SnapshotError(f"base 的最后一个交易日 {dates[-1]} 晚于封存线 {END}")
    extra = set(base) - set(GRID_FLOAT) - set(GRID_BOOL) - set(GRID_UINT8) - BASE_NOT_EXPORTED \
        - {"dates", "codes", "T", "N", "dividends", "board"}
    if extra:
        raise SnapshotError(f"base 含未登记的键 {sorted(extra)}（新增网格要先登记导出口径）")
    keep = np.flatnonzero(universe_mask(base))
    codes = np.asarray(base["codes"]).astype(str)[keep]
    T = len(dates)
    cols = {}
    for k in GRID_FLOAT:
        cols[k] = np.asarray(base[k], float)[:, keep]
    for k in GRID_BOOL:
        cols[k] = np.asarray(base[k], bool)[:, keep]
    for k in GRID_UINT8:
        cols[k] = np.asarray(base[k], np.uint8)[:, keep]
    any_val = np.zeros((T, len(keep)), bool)
    for k, v in cols.items():
        any_val |= np.isfinite(v) if v.dtype.kind == "f" else (v != 0)
    tt, jj = np.nonzero(any_val)
    suf = np.array([c + (".SH" if c.startswith(("6", "9")) else ".SZ") for c in codes], dtype=object)
    g = pd.DataFrame({"trade_date": np.asarray(dates, dtype=object)[tt], "ts_code": suf[jj]})
    for k, v in cols.items():
        g[k] = v[tt, jj]
    kpos = {int(j): n for n, j in enumerate(keep)}
    div = [(suf[kpos[j]], dates[t], c, bo, co) for j, t, c, bo, co in base["dividends"] if int(j) in kpos]
    frames = {"base_grids": g,
              "dividends": pd.DataFrame(div, columns=["ts_code", "ex_date", "cash", "bo", "co"]),
              "codes": pd.DataFrame({"ts_code": suf, "board": np.asarray(base["board"])[keep].astype(int)}),
              "trade_cal": pd.DataFrame({"cal_date": dates})}
    return frames, [c for c in codes]


def raw_frames(con, family, universe, tables=None):
    out, missing = {}, []
    suf = set(c + (".SH" if c.startswith(("6", "9")) else ".SZ") for c in universe)
    for t in (tables or TABLE_SPECS):
        cols, rule = TABLE_SPECS[t]
        df = _select(con, t, cols, rule, family)
        if df is None:
            missing.append(t)
            continue
        out[f"raw/{t}"] = df[df["ts_code"].astype(str).isin(suf)].reset_index(drop=True)
    if "raw/daily_basic" in out and "raw/share_float" in out:
        pre = float_base_pre(con, family, out["raw/share_float"])
        if len(pre):
            db = out["raw/daily_basic"]
            pre = pre.reindex(columns=db.columns)            # 其他数值列置空
            out["raw/daily_basic"] = pd.concat([pre, db], ignore_index=True)
    return out, missing


# ---------------- 写出 ----------------

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_parquet(df, path):
    df.to_parquet(path, compression=COMPRESSION, index=False)
    return os.path.getsize(path)


def write_table(df, out_dir, name, max_bytes=MAX_FILE_BYTES):
    """写一张表；超过 max_bytes 就按行等分成多片（name.part000.parquet …）。返回写出的相对路径列表。"""
    rel = f"{name}.parquet"
    path = os.path.join(out_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = _write_parquet(df, path)
    if size <= max_bytes:
        return [rel]
    os.remove(path)
    k = int(np.ceil(size / (max_bytes * 0.85)))
    while True:
        rels = []
        for i, part in enumerate(np.array_split(np.arange(len(df)), k)):
            r = f"{name}.part{i:03d}.parquet"
            s = _write_parquet(df.iloc[part], os.path.join(out_dir, r))
            rels.append((r, s))
        if all(s <= max_bytes for _, s in rels):
            return [r for r, _ in rels]
        for r, _ in rels:
            os.remove(os.path.join(out_dir, r))
        k += 1


def git_commit():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root, timeout=10)
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=root, timeout=10)
        return c.stdout.strip() or None, bool(d.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def validate_dir(out_dir, manifest):
    """写完以后逐个文件重读复核：sha256、行数、日期上限、禁止字段。"""
    for f in manifest["files"]:
        p = os.path.join(out_dir, f["path"])
        if _sha256(p) != f["sha256"]:
            raise SnapshotError(f"{f['path']} 的 sha256 与清单不符")
        df = pd.read_parquet(p)
        if len(df) != f["rows"]:
            raise SnapshotError(f"{f['path']} 行数与清单不符")
        validate_frame(f["table"], df, manifest.get("universe"))


def export(con, out_dir, *, family=FAMILY, loader=None, pilot=False, max_bytes=MAX_FILE_BYTES,
           pilot_bytes=PILOT_BYTES, tables=None):
    """导出快照到 out_dir（不能已存在）。先在 out_dir.partial 里写，全部校验通过后改名；任何失败都删掉临时目录。"""
    from vinf.timeutil import now_cn                 # 统一的北京时间时钟（禁裸 datetime.now）
    if not family:
        raise ValueError("export 需要显式传 family（S10）")
    if os.path.exists(out_dir):
        raise FileExistsError(f"{out_dir} 已存在：快照目录只写一次，不覆盖")
    commit, dirty = git_commit()
    if not commit or dirty is not False:
        raise SnapshotError("工作区有未提交的改动（或取不到 commit）：先提交再导出，保证快照可由清单里的 commit 复现"
                            "（D-D1-6）")
    tmp = out_dir + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    try:
        _guard(family)
        base = (loader or default_loader)(con, family)
        frames, universe = base_frames(base)
        missing = []
        if pilot:
            g = frames["base_grids"].sort_values(["trade_date", "ts_code"], kind="stable")
            probe = g.head(min(len(g), 200_000))
            os.makedirs(tmp, exist_ok=True)
            bpr = _write_parquet(probe, os.path.join(tmp, "_probe.parquet")) / max(len(probe), 1)
            os.remove(os.path.join(tmp, "_probe.parquet"))
            frames = {"base_grids": g.head(int(pilot_bytes / max(bpr, 1e-9)))}
        else:
            raw, missing = raw_frames(con, family, universe, tables)
            frames.update(raw)
        for name, df in frames.items():                     # 写之前先查一遍
            validate_frame(name, df, universe)
        os.makedirs(tmp, exist_ok=True)
        files = []
        for name, df in frames.items():
            for rel in write_table(df, tmp, name, max_bytes=max_bytes):
                p = os.path.join(tmp, rel)
                part = pd.read_parquet(p)
                files.append({"path": rel, "table": name, "rows": int(len(part)),
                              "bytes": os.path.getsize(p), "sha256": _sha256(p),
                              "date_ranges": validate_frame(name, part, universe)})
        manifest = {"kind": "V_infinity research snapshot", "family": family, "start": START, "end": END,
                    "fin_floor": FIN_FLOOR, "pilot": bool(pilot), "commit": commit, "dirty": dirty,
                    "created_at": now_cn().strftime("%Y-%m-%d %H:%M:%S"),
                    "n_dates": int(len(frames.get("trade_cal", pd.DataFrame()))) or None,
                    "universe": universe, "missing_tables": missing,
                    "max_file_bytes": max_bytes, "files": files}
        with open(os.path.join(tmp, "MANIFEST.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
        validate_dir(tmp, manifest)
        os.rename(tmp, out_dir)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def manifest_date_max(manifest):
    """清单里所有文件、所有日期列的最大值。"""
    return max((r[1] for f in manifest["files"] for r in f["date_ranges"].values()), default=None)

