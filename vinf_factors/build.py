# -*- coding: utf-8 -*-
"""全市场构建：按股票分块流式计算 74 指标，按年写出 out/ta_<口径>_<年份>.parquet。"""
import sys, io, time, threading
import numpy as np
import pandas as pd
import os
import pyarrow as pa
import pyarrow.parquet as pq

_STDOUT = None
if hasattr(sys.stdout, "buffer"):
    _STDOUT = sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

from . import data as D
from .ta.ops import BarPanel
from .ta.indicators import compute_factors
from .ta.columns import STEM_COLS

# 每指标热身窗口（与 scripts/07_validate.warmup_bars 一致）；sidecar 输出 out/ta_warmup_windows.csv
import math as _math
_WARMUP_TABLE = {
    "bbi": 24, "boll_upper": 20, "boll_mid": 20, "boll_lower": 20,
    "macd_dif": 250, "macd_dea": 320, "macd": 320,
    "kdj_k": 60, "kdj_d": 80, "kdj": 80,
    "rsi_6": 56, "rsi_12": 111, "rsi_24": 221,
    "bias1": 6, "bias2": 12, "bias3": 24,
    "wr": 10, "wr1": 6, "atr": 20, "cci": 30,
    "dmi_pdi": 20, "dmi_mdi": 20, "dmi_adx": 30, "dmi_adxr": 40,
    "mtm": 12, "mtmma": 18, "roc": 12, "maroc": 18,
    "trix": 220, "trma": 240, "dpo": 40, "madpo": 46,
    "dfma_dif": 50, "dfma_difma": 60,
    "psy": 12, "psyma": 18, "vr": 26, "mfi": 14,
    "emv": 30, "maemv": 39, "mass": 40, "ma_mass": 49,
    "brar_ar": 26, "brar_br": 26, "cr": 21,
    "asi": None, "asit": None, "obv": None,
    "ktn_mid": 120, "ktn_upper": 120, "ktn_down": 120,
    "taq_up": 20, "taq_mid": 20, "taq_down": 20,
    "xsii_td1": 5, "xsii_td2": 5, "xsii_td3": 300, "xsii_td4": 300,
}


def _warmup_of(stem):
    if stem in _WARMUP_TABLE:
        return _WARMUP_TABLE[stem] or 0
    try:
        n = int(stem.rsplit("_", 1)[1])
    except ValueError:
        return 0
    if stem.startswith("ma_"):
        return n
    if stem.startswith(("ema_", "expma_")):
        return _math.ceil(4.6 * (n + 1))
    return 0


_WARMUP_MAX = max([_warmup_of(st) for st in list(_WARMUP_TABLE) +
                 [f"ma_{n}" for n in (5,10,20,30,60,90,250)] +
                 [f"ema_{n}" for n in (5,10,20,30,60,90,250)] +
                 [f"expma_{n}" for n in (12,50)]] or [0])


def factor_columns(base):
    return [STEM_COLS[s][base] for s in sorted(STEM_COLS)]


class PeakMemoryTracker:
    def __init__(self, interval=0.5):
        import psutil
        self.ps = psutil
        self.proc = self.ps.Process()
        self.peak = 0
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop:
            try:
                rss = self.proc.memory_info().rss
                if rss > self.peak:
                    self.peak = rss
            except Exception:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join(timeout=2)


def build(start="20191202", end="20260930", base="hfq", out_dir="out",
          db_path=D.RELAY, codes=None, chunk_size=600, qfq_ref_date="20260930",
          float_dtype="float32", verbose=True):
    t0 = time.time()
    con = D.connect_ro(db_path)
    all_codes = codes or D.all_codes(con)
    all_codes = [c for c in all_codes if not c.endswith(".BJ")]  # 北交所排除（用户指令）
    cal = D.load_calendar(con)
    open_days = cal[(cal.is_open == "1") & (cal.cal_date >= start) & (cal.cal_date <= end)]["cal_date"].tolist()
    years = sorted({d[:4] for d in open_days})
    cols = factor_columns(base)

    os.makedirs(out_dir, exist_ok=True)
    writers = {}
    schemas = {}
    try:
        with PeakMemoryTracker() as mem:
            for ci in range(0, len(all_codes), chunk_size):
                chunk = all_codes[ci:ci + chunk_size]
                t1 = time.time()
                long_df = D.load_daily_adj(con, chunk)
                if long_df.empty:
                    continue
                adj_all = pd.read_sql_query(
                    "SELECT ts_code, trade_date, adj_factor FROM adj_factor WHERE ts_code IN ({})".format(
                        ",".join("?" * len(chunk))), con, params=chunk)
                adj_all["adj_factor"] = pd.to_numeric(adj_all["adj_factor"], errors="coerce")
                qref = D.qfq_ref_factors(adj_all, qfq_ref_date)
                long_df = long_df[(long_df.trade_date >= start) & (long_df.trade_date <= end)].reset_index(drop=True)
                if long_df.empty:
                    continue
                P = BarPanel(long_df["ts_code"].to_numpy())
                F = D.basis_fields(long_df, base, qref)
                outs = compute_factors(P, F, base, None)
                td = long_df["trade_date"].to_numpy()
                tcs = long_df["ts_code"].to_numpy()
                data = {"ts_code": tcs, "trade_date": td,
                        "bar_pos": P.pos.astype(np.int32)}
                # warmup：逐指标布尔列 warmup_<stem>（bar_pos < 该指标热身窗口）
                for stem in sorted(STEM_COLS):
                    w = _warmup_of(stem)
                    if w:
                        data[f"warmup_{stem}"] = P.pos < w
                for cname in cols:
                    arr = np.asarray(outs[cname], float)
                    data[cname] = arr.astype(float_dtype)
                df = pd.DataFrame(data)
                for y in years:
                    sub = df[df.trade_date.str.startswith(y)]
                    if sub.empty:
                        continue
                    table = pa.Table.from_pandas(sub, preserve_index=False)
                    path = f"{out_dir}/ta_{base}_{y}.parquet"
                    if y not in writers:
                        writers[y] = pq.ParquetWriter(path, table.schema,
                                                      compression="zstd")
                        schemas[y] = table.schema
                    writers[y].write_table(table)
                if verbose:
                    print(f"[{ci//chunk_size+1}/{(len(all_codes)+chunk_size-1)//chunk_size}] "
                          f"{chunk[0]}..{chunk[-1]} rows={len(long_df)} {time.time()-t1:.1f}s "
                          f"peak={mem.peak/1e6:.0f}MB total={time.time()-t0:.0f}s", flush=True)
        peak = mem.peak
    finally:
        for w in writers.values():
            w.close()
    con.close()
    return {"wall_s": time.time() - t0, "peak_mb": peak / 1e6, "n_codes": len(all_codes),
            "base": base, "years": years}
