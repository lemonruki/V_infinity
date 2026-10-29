# -*- coding: utf-8 -*-
"""盘中 5 分钟线自建：快照解析 → 合成 → 质检 → 入库（DESIGN_5MIN_BARS.md 实现，任务 2）。

三源解析（字段口径按 R36 probe 样本定死）：
- em_snapshot（东财全市场快照，单股 dict）：f2=最新价, f5=**当日累计量(手)**,
  f6=**当日累计额(元)**, f12=代码, f15=当日高, f17=当日低, f18=昨收 → **累计口径**；
- qq_batch（腾讯批量，行式 `v_sh000001="1~名称~代码~现价~昨收~今开~累计量(手)~…"`）→ 累计口径；
- sina_batch（新浪批量，CSV `名称,今开,昨收,现价,最高,最低,…,累计量(股),累计额(元),…,日期,时间`）→ 累计口径。

**合成规则（累计口径定死）**：slot 的量/额 = 该 slot 末快照累计值 − 上一 slot 末快照累计值
（负值→NaN=日界重置）；OHLC：open=slot 首快照价、close=末快照价、high/low=slot 内快照
极值（东财另有当日累计高低可交叉校验）；日 open=首 slot 首价。
单位统一：vol=股（东财/腾讯手→×100）、amount=元；价格不复权（与 relay daily 同口径）。
PIT：slot 线可用时刻=slot 结束后（快照 snap_ts 记录）。
"""
import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

STORE_DIR = r"D:\stockdb\vinf_factors\out\bars5m"


# ---------------- 解析器（纯函数，样本可测） ----------------

def parse_em_snapshot(payload) -> dict:
    """东财全市场快照 → {code: {px, cum_vol_hand, cum_amount, day_high, day_low, pre}}。
    payload: JSON 文本或已解码 list[dict]（data:{diff:{}} 或裸数组）。"""
    if isinstance(payload, (bytes, str)):
        payload = json.loads(payload)
    if isinstance(payload, dict):
        payload = payload.get("data", {}).get("diff") or payload.get("data") or []
    out = {}
    for r in payload:
        code = str(r.get("f12", "")).zfill(6)
        if not code or code.startswith(("4", "8", "92")):
            continue                                   # 北交所排除
        px = r.get("f2")
        if not isinstance(px, (int, float)):
            continue                                   # "-" 停牌
        out[code] = {"px": float(px),
                     "cum_vol_hand": float(r.get("f5") or 0),
                     "cum_amount": float(r.get("f6") or 0),
                     "day_high": float(r.get("f15") or px),
                     "day_low": float(r.get("f17") or px),
                     "pre": float(r.get("f18") or 0)}
    return out


_QQ_RE = re.compile(r'v_(s[hz])(\d{6})="([^\r\n]*)', re.IGNORECASE)  # 容缺闭合引号（截断响应）


def parse_qq_batch(text) -> dict:
    """腾讯批量 → {code: {...}}。字段位置（3~ 现价, 4 昨收, 5 今开, 6 累计量手,
    37 累计额(万元)——以样本位置为准）。"""
    out = {}
    for m in _QQ_RE.finditer(text):
        code = m.group(2)
        if code.startswith(("4", "8", "92")):
            continue
        body = m.group(3).rstrip().rstrip('";').rstrip('"')
        f = body.split("~")
        if len(f) < 38:
            continue
        try:
            out[code] = {"px": float(f[3]), "pre": float(f[4]), "open": float(f[5]),
                         "cum_vol_hand": float(f[6]), "cum_amount": float(f[37]) * 1e4}
        except (ValueError, IndexError):
            continue
    return out


_SINA_RE = re.compile(r'hq_str_(s[hz])(\d{6})="([^"]*)"', re.IGNORECASE)


def parse_sina_batch(text) -> dict:
    """新浪批量 → {code: {...}}。CSV：0名称,1今开,2昨收,3现价,4最高,5最低,
    8 累计量(股), 9 累计额(元), 30 日期, 31 时间。"""
    out = {}
    for m in _SINA_RE.finditer(text):
        code = m.group(2)
        if code.startswith(("4", "8", "92")):
            continue
        f = m.group(3).split(",")
        if len(f) < 32:
            continue
        try:
            out[code] = {"px": float(f[3]), "open": float(f[1]), "pre": float(f[2]),
                         "day_high": float(f[4]), "day_low": float(f[5]),
                         "cum_vol_share": float(f[8]), "cum_amount": float(f[9])}
        except (ValueError, IndexError):
            continue
    return out


# ---------------- 合成（累计差分） ----------------

def build_bars(snaps, day) -> pd.DataFrame:
    """snaps: [(slot_hhmm, snap_ts, {code: {...}})，按时间升序；竞价快照 slot 名 '0925'。

    REVIEW_042 三处裁定 + REVIEW_092 §7 修正：
    - **竞价 slot**：'0925' 单独作为竞价 slot（竞价价/量，§7.3 终点标签）；
      后续 5 分钟 bar 从竞价差分；当日缺竞价快照 → 首 slot 标
      `auction_mixed=1`（量额混入竞价）。
    - **prev_cum/prev_ext 逐只 update（§7.1）**：股票在某轮快照缺席时保留
      上次累计，差分不放大为全天量。
    - **px<=0 过滤（§7.5）**：停牌/无成交的价格为 0，直接跳过。
    - **高低价**：快照的当日累计最高/最低若在 slot 内抬高（降低），slot 高（低）=
      新的当日极值；否则用采样极值并标 `hl_sampled=1`（比真实窄，回测注意）。
    返回列：date, code, slot, open, high, low, vol, amount, hl_sampled,
    auction_mixed, src, snap_ts。
    """
    rows = []
    prev_cum = {}                                       # code → (cum_vol_股, cum_amt)
    prev_ext = {}                                       # code → (day_high, day_low)
    first_slot_seen = False
    has_auction = any(s[0] == "0925" for s in snaps)
    for slot, snap_ts, snap in snaps:
        is_auction = slot == "0925"
        cur = {}
        for code, v in snap.items():
            # §7.5：停牌/无成交股票价格为 0 —— 过滤
            px = v.get("px")
            if px is None or px <= 0:
                continue
            vol_sh = v.get("cum_vol_share", v.get("cum_vol_hand", 0.0) *
                           (1.0 if "cum_vol_share" in v else 100.0))
            cur[code] = {"vol": vol_sh, "amt": v["cum_amount"], "px": px,
                         "hi": v.get("day_high", px),
                         "lo": v.get("day_low", px),
                         "src": v.get("src", "snap")}
        # slot 聚合：首/末价、当日累计极值的推移、采样极值
        agg = {}
        for code, v in cur.items():
            a = agg.setdefault(code, {"pxs": [], "hi_ext": -1e18, "lo_ext": 1e18,
                                      "hi_smp": -1e18, "lo_smp": 1e18, "src": v["src"]})
            a["pxs"].append(v["px"])
            a["hi_ext"] = max(a["hi_ext"], v["hi"])     # 当日累计高（单调不减）
            a["lo_ext"] = min(a["lo_ext"], v["lo"])     # 当日累计低（单调不增）
            a["hi_smp"] = max(a["hi_smp"], v["px"])     # 采样极值（窄）
            a["lo_smp"] = min(a["lo_smp"], v["px"])
        for code, a in agg.items():
            v = cur[code]
            p0 = prev_cum.get(code)
            if p0 is None:                               # 当日首 slot
                if is_auction or has_auction:
                    dvol, damt = v["vol"], v["amt"]      # 竞价 slot：竞价量额
                else:
                    dvol, damt = v["vol"], v["amt"]      # 缺 9:26：混入竞价，标 auction_mixed
            elif v["vol"] >= p0[0] and v["amt"] >= p0[1]:
                dvol, damt = v["vol"] - p0[0], v["amt"] - p0[1]
            else:
                dvol = damt = np.nan
            # 高低价（R042 二）：当日累计极值推移 → 用新极值；否则采样极值 + hl_sampled
            pe = prev_ext.get(code)
            if pe is None or a["hi_ext"] > pe[0]:
                hi = a["hi_ext"]
            else:
                hi = a["hi_smp"]
            if pe is None or a["lo_ext"] < pe[1]:
                lo = a["lo_ext"]
            else:
                lo = a["lo_smp"]
            hl_sampled = int(hi == a["hi_smp"] and (pe is None or a["hi_ext"] <= pe[0])) or \
                int(lo == a["lo_smp"] and (pe is None or a["lo_ext"] >= pe[1]))
            auction_mixed = int((not has_auction) and p0 is None)   # 缺 9:26 的首 slot
            rows.append({"code": code, "slot": slot,
                         "open": a["pxs"][0], "close": a["pxs"][-1],
                         "high": hi, "low": lo,
                         "vol": dvol, "amount": damt,
                         "hl_sampled": int(bool(hl_sampled)),
                         "auction_mixed": auction_mixed,
                         "src": a["src"], "snap_ts": snap_ts})
        # REVIEW_092 §7.1：逐只 update（原为整表替换）——某只股票在某轮
        # 快照缺席（批次出错）时，整表替换会丢掉它的上次累计，下一轮差分
        # 变成全天累计量、极值变全天极值（审查代理合成数据复现过放大）。
        # update 保留缺席股票的上次值，差分仍正确。
        prev_cum.update({c: (v["vol"], v["amt"]) for c, v in cur.items()})
        prev_ext.update({c: (a["hi_ext"], a["lo_ext"]) for c, a in agg.items()})
        first_slot_seen = True
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(0, "date", day)
    return df


# ---------------- 入库 / 读取 ----------------

def store_day(df: pd.DataFrame, day: str, src="mixed"):
    d = os.path.join(STORE_DIR, f"year={day[:4]}")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"bars5m_{day}.parquet")
    df.to_parquet(p, index=False)
    meta_p = os.path.join(STORE_DIR, "_meta.json")
    meta = {}
    if os.path.exists(meta_p):
        import json as _j
        meta = _j.load(open(meta_p, encoding="utf-8"))
    meta.update({"version": "bars5m_v1", "semantics": "cumulative-diff（东财f5/f6、腾讯f6/f37、"
                "新浪f8/f9 均为当日累计，slot=差分）", "units": {"vol": "股", "amount": "元"},
                 "updated_at": datetime.now().isoformat(timespec="seconds"), "last_day": day,
                 "src": src})
    json.dump(meta, open(meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return p


def read_bars5m(day, codes=None):
    p = os.path.join(STORE_DIR, f"year={day[:4]}", f"bars5m_{day}.parquet")
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_parquet(p)
    if codes:
        df = df[df.code.isin(set(codes))]
    return df


# ---------------- 质检：聚合对拍 relay daily ----------------

def qa_vs_daily(df: pd.DataFrame, relay_con, day: str, vol_rel_tol=0.01):
    """5 分钟线聚合到日 vs relay daily（REVIEW_042 + SELF_CHECK_PROTOCOL 三.1）。

    修正：
    - **比对全部股票**（去掉 [:200] 截断）；
    - **n_cmp < 95% 的股票数 → 判为失败**（SELF_CHECK 三.1）；
    - **补上成交额比对**（相对差 ≤1%）；
    - code 格式统一为 6 位数字（SELF_CHECK 二：sh600000 → 600000）。
    """
    # 统一 code 为 6 位数字（可能来自 sh600000/sz000001 或 600000/000001）
    def _bare(c):
        c = str(c)
        return c[2:] if c[:2] in ("sh", "sz") else c[:6]
    df = df.copy()
    df["code"] = df["code"].apply(_bare)

    codes = sorted(df.code.unique())          # 全部，不截断
    ph = ",".join("?" * len(codes))
    from .core import to_suffix
    daily = pd.read_sql_query(
        f"SELECT ts_code, close, vol, amount FROM daily WHERE trade_date=? "
        f"AND ts_code IN ({ph})", relay_con, params=[day] + [to_suffix(c) for c in codes])
    daily["code"] = daily.ts_code.str[:6]
    daily = daily.set_index("code")
    agg = df.groupby("code").agg(close5=("close", "last"), vol5=("vol", "sum"),
                                 amount5=("amount", "sum"))
    n_cmp = n_px_bad = n_vol_bad = n_amt_bad = 0
    worst = {"px": 0.0, "vol_rel": 0.0, "amt_rel": 0.0}
    for c in agg.index:
        if c not in daily.index:
            continue
        n_cmp += 1
        dc = float(daily.loc[c, "close"])
        dv = float(daily.loc[c, "vol"]) * 100   # 手→股
        da = float(daily.loc[c, "amount"]) * 1000  # 千元→元
        if abs(agg.loc[c, "close5"] - dc) > 0.011:
            n_px_bad += 1
        worst["px"] = max(worst["px"], abs(agg.loc[c, "close5"] - dc))
        if dv > 0:
            rel = abs((agg.loc[c, "vol5"] or 0) - dv) / dv
            worst["vol_rel"] = max(worst["vol_rel"], rel)
            if rel > vol_rel_tol:
                n_vol_bad += 1
        if da > 0:
            rel_a = abs((agg.loc[c, "amount5"] or 0) - da) / da
            worst["amt_rel"] = max(worst["amt_rel"], rel_a)
            if rel_a > vol_rel_tol:
                n_amt_bad += 1
    n_slots = df.slot.nunique() if len(df) else 0
    n_hl_sampled = int(df.get("hl_sampled", pd.Series(dtype=int)).fillna(0).sum()) if len(df) else 0
    n_auction_mixed = int(df.get("auction_mixed", pd.Series(dtype=int)).fillna(0).sum()) if len(df) else 0
    # R82: distinguish zero-comparison causes without scanning other business dates.
    empty_reason = None
    if n_cmp == 0:
        present = relay_con.execute("SELECT 1 FROM daily WHERE trade_date=? LIMIT 1", (day,)).fetchone()
        empty_reason = "source_missing_for_date" if present is None else "code_key_mismatch"
    # SELF_CHECK 三.1：比对覆盖 < 95% → 判为失败
    n_total = int(df.code.nunique())
    coverage = n_cmp / n_total if n_total else 0
    return {"date": day, "n_codes": n_total, "n_slots": n_slots,
            "n_cmp": n_cmp, "coverage_pct": round(coverage * 100, 1),
            "n_px_bad": n_px_bad, "n_vol_bad": n_vol_bad, "n_amt_bad": n_amt_bad,
            "worst_px_diff": round(worst["px"], 4), "worst_vol_rel": round(worst["vol_rel"], 5),
            "worst_amt_rel": round(worst["amt_rel"], 5),
            "n_hl_sampled": n_hl_sampled, "n_auction_mixed": n_auction_mixed,
            "qa_status": "not_executed" if n_cmp == 0 else "executed",
            "qa_reason": empty_reason,
            "pass": None if n_cmp == 0 else (n_px_bad == 0 and n_vol_bad == 0 and n_amt_bad == 0
                     and coverage >= 0.95)}
