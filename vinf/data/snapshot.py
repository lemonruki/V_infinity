# -*- coding: utf-8 -*-
"""D1b：设计期研究快照的云端加载器（快照由 scripts/export_research_snapshot.py 在本机导出，
放在私有数据仓库 lemonruki/V_infinity_data；代码仓库不放任何数据文件）。

接口与本机一致，research_run.py 不改研究代码就能切换数据源：
- load_base(path, family) → 与 research_engine.load_base + engine2.augment_base 同样的 base dict
  （dates、codes、T、N、各网格、dividends、board；不含未来静态字段 dl_map）；
- connect(path) → 一个临时 sqlite 连接，里面是快照的原始表（全部 TEXT 列，与本机库一致），直接交给 PITGrids。

加载前先按 MANIFEST.json 校验，任何一项不通过就拒绝加载（SnapshotRejected）：
1. 清单里的每个文件都在，sha256 一致，行数一致；
2. 清单记录的、以及实际读出来的日期列最大值：观测日期 ≤ 20231229，期间标签（报告期）≤ 20231231
   （D-D1-9；重读时复用导出端的 validate_frame，
   禁止字段、窗口前规则一并复核）；
3. 清单的 end 不晚于 S10 设计期终点；试点快照（pilot）默认拒绝用于研究。

快照只用于设计期研究；2024 年以后的检验仍然只在本机做（CLAUDE.md）。
"""
import hashlib
import json
import os
import sqlite3

import numpy as np
import pandas as pd

from . import snapshot_export as X


class SnapshotRejected(RuntimeError):
    """快照校验不通过，拒绝加载。"""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    p = os.path.join(path, "MANIFEST.json")
    if not os.path.exists(p):
        raise SnapshotRejected(f"{path} 没有 MANIFEST.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def verify(path, *, allow_pilot=False):
    """校验快照目录；通过则返回清单，否则 SnapshotRejected。"""
    from vinf.research.protocol import SEAL3_TO
    m = read_manifest(path)
    if str(m.get("end", "")) > SEAL3_TO or str(m.get("end", "")) > X.END:
        raise SnapshotRejected(f"快照终点 {m.get('end')} 晚于设计期终点 {X.END}")
    if m.get("pilot") and not allow_pilot:
        raise SnapshotRejected("这是试点快照（--pilot），只用于试通上传下载，不能用于研究")
    hi = X.manifest_date_max(m)
    if hi is not None and hi > X.END:
        raise SnapshotRejected(f"清单记录的日期上限 {hi} 晚于 {X.END}")
    pe = X.manifest_period_max(m)
    if pe is not None and pe > X.PERIOD_END:
        raise SnapshotRejected(f"清单记录的期间标签上限 {pe} 晚于 {X.PERIOD_END}")
    for f in m["files"]:
        p = os.path.join(path, f["path"])
        if not os.path.exists(p):
            raise SnapshotRejected(f"缺少文件 {f['path']}")
        if _sha256(p) != f["sha256"]:
            raise SnapshotRejected(f"{f['path']} 的 sha256 与清单不符")
        df = pd.read_parquet(p)
        if len(df) != f["rows"]:
            raise SnapshotRejected(f"{f['path']} 行数与清单不符")
        try:
            X.validate_frame(f["table"], df, m.get("universe"))
        except X.SnapshotError as e:
            raise SnapshotRejected(f"{f['path']}：{e}") from e
    return m


def _table(path, m, name):
    parts = [os.path.join(path, f["path"]) for f in m["files"] if f["table"] == name]
    if not parts:
        return None
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def _check_family(family):
    if not family:
        raise ValueError("需要显式传 family（S10）")


def load_base(path, family, *, manifest=None):
    """快照 → base dict（与本机 load_base + augment_base 的键一致，不含 dl_map）。"""
    _check_family(family)
    m = manifest or verify(path)
    dates = [str(d) for d in _table(path, m, "trade_cal")["cal_date"]]
    codes_df = _table(path, m, "codes")
    codes = codes_df["ts_code"].astype(str).str[:6].to_numpy()
    T, N = len(dates), len(codes)
    di = {d: t for t, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    g = _table(path, m, "base_grids")
    tt = g["trade_date"].astype(str).map(di).to_numpy()
    jj = g["ts_code"].astype(str).str[:6].map(ci).to_numpy()
    if pd.isna(tt).any() or pd.isna(jj).any():
        raise SnapshotRejected("base_grids 里有日历或股票范围以外的行")
    tt, jj = tt.astype(int), jj.astype(int)
    base = {"dates": dates, "codes": codes, "T": T, "N": N,
            "board": codes_df["board"].to_numpy(int)}
    for k in X.GRID_FLOAT:
        a = np.full((T, N), np.nan)
        a[tt, jj] = g[k].to_numpy(float)
        base[k] = a
    for k in X.GRID_BOOL:
        a = np.zeros((T, N), bool)
        a[tt, jj] = g[k].to_numpy(bool)
        base[k] = a
    for k in X.GRID_UINT8:
        a = np.zeros((T, N), np.uint8)
        a[tt, jj] = g[k].to_numpy(np.uint8)
        base[k] = a
    dv = _table(path, m, "dividends")
    base["dividends"] = sorted(
        (ci[str(r.ts_code)[:6]], di[str(r.ex_date)], float(r.cash), float(r.bo), float(r.co))
        for r in dv.itertuples() if str(r.ts_code)[:6] in ci and str(r.ex_date) in di)
    base["dividends"] = sorted(base["dividends"], key=lambda x: (x[1], x[0]))
    return base


def connect(path, *, manifest=None):
    """快照的原始表 → 内存 sqlite（全部 TEXT 列，与本机库一致）。调用方负责 close()。"""
    m = manifest or verify(path)
    con = sqlite3.connect(":memory:")
    try:
        names = sorted({f["table"] for f in m["files"] if f["table"].startswith("raw/")})
        for name in names:
            df = _table(path, m, name)
            t = name.split("/", 1)[1]
            cols = ", ".join(f"[{c}] TEXT" for c in df.columns)
            con.execute(f"CREATE TABLE [{t}] ({cols})")
            rows = df.astype(object).where(df.notna(), None).to_numpy(dtype=object)
            con.executemany(f"INSERT INTO [{t}] VALUES ({','.join('?' * len(df.columns))})", map(tuple, rows))
        con.commit()
    except BaseException:
        con.close()
        raise
    return con


def parse_source(spec):
    """'snapshot:<路径>' → 路径；'local' → None。"""
    if spec in (None, "", "local"):
        return None
    if not str(spec).startswith("snapshot:") or not str(spec)[9:]:
        raise ValueError(f"--data 只能是 local 或 snapshot:<路径>：{spec!r}")
    return str(spec)[9:]
