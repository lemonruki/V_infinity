# -*- coding: utf-8 -*-
"""bars5m 前向采集 + 看门狗（AUTH:BARS5M-FWD；REVIEW 23:30 重写——用 vinf/data/bars5m.py）。

采集：保存新浪快照的现价/当日高低/累计量额/昨收 + 时间戳 → CSV。
合成：收盘后调用 vinf.data.bars5m.build_bars()（累计差分 + REVIEW_042 规则）。
质检：调用 vinf.data.bars5m.qa_vs_daily()（收盘/量/额 vs relay daily，全部股票）。
"""
import csv as _csv
import os
import time as _t

import pandas as pd

# 路径（用正斜杠避免 \v 垂直制表符 bug）
PROJECT_OUT = "D:/stockdb/vinf_factors/out"


def _step(name, ok, **kw):
    d = {"name": name, "ok": bool(ok)}
    d.update(kw)
    return d


# ---------- 采集 ----------

def _main_board_syms():
    """主板（600/601/603/605 + 000/001/002/003）的新浪代码列表。"""
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        codes = [r[0] for r in con.execute(
            "SELECT ts_code FROM stock_basic_L WHERE list_status='L'")]
    finally:
        con.close()
    main_board = [c for c in codes
                  if c[:2] == "60" or c[:3] in ("000", "001", "002", "003")]
    return [("sh" if c.startswith("6") else "sz") + c[:6] for c in main_board]


def job_bars5m_collect(rec):
    """09:25–15:01 盘中主板快照采集（60 秒/轮，新浪 hq 4 批）→ CSV。
    收盘后调用 build_bars 合成 5 分钟线 + qa_vs_daily 质检 + 归档。"""
    from vinf.timeutil import now_cn
    import urllib.request
    import ssl
    import certifi

    now = now_cn()
    if (now.hour, now.minute) < (9, 25):
        return {"steps": [_step("window", True, note="未到 09:25，跳过")],
                "metrics": {"skipped": "before_open"}}

    # 写自己的 create_time 到 info 文件（看门狗用）
    import psutil
    from .runner import OPS_ROOT
    info_path = os.path.join(OPS_ROOT, "locks", "bars5m_collect.info")
    try:
        os.makedirs(os.path.dirname(info_path), exist_ok=True)
        with open(info_path, "w", encoding="utf-8") as _fh:
            _fh.write(
                f"{os.getpid()} {psutil.Process().create_time()}")
    except Exception:
        pass

    OUT_DIR = os.path.join(PROJECT_OUT, "bars5m")
    os.makedirs(OUT_DIR, exist_ok=True)
    today = now.strftime("%Y%m%d")
    syms = _main_board_syms()

    # CSV 列：时间戳 + 新浪原始字段（REVIEW 23:30 修正口径）
    # f[2]=昨收, f[3]=现价, f[4]=当日高, f[5]=当日低, f[8]=累计量(股), f[9]=累计额(元)
    snap_file = os.path.join(OUT_DIR, f"snapshots_{today}.csv")
    new_file = not os.path.isfile(snap_file)
    csvf = open(snap_file, "a", newline="", encoding="utf-8")
    w = _csv.writer(csvf)
    if new_file:
        # REVIEW_092 §7.4：保存新浪时间字段 f30(日期)/f31(时刻)——收盘竞价
        # 完整性判断用（最后一轮快照的 f31 必须 ≥ 15:00:00）
        w.writerow(["ts", "code", "prev_close", "price",
                    "day_high", "day_low", "cum_vol", "cum_amount",
                    "sina_date", "sina_time"])

    n_req, n_err, n_rows = 0, 0, 0
    ctx = ssl.create_default_context(cafile=certifi.where())

    while True:
        # REVIEW_092 §7.4：采到 15:03（原 15:01）——每轮 60s + 抓取耗时，
        # 15:01 就退出可能整轮错过收盘集合竞价的终盘；多采 2 分钟保 15:00 终盘。
        now = now_cn()
        if (now.hour, now.minute) >= (15, 3):
            break
        for i in range(0, len(syms), 800):
            batch = syms[i:i + 800]
            url = "https://hq.sinajs.cn/list=" + ",".join(batch)
            try:
                req = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": "https://finance.sina.com.cn"})
                raw = urllib.request.urlopen(req, timeout=20, context=ctx).read()
                txt = raw.decode("gbk", errors="replace")
                n_req += 1
                ts = now.isoformat()
                for line in txt.strip().split("\n"):
                    if '="' not in line:
                        continue
                    var = line.split("=")[0].split("_")[-1]
                    f = line.split('="')[1].rstrip('";\r\n').split(",")
                    if len(f) > 9:
                        try:
                            # 保存 REVIEW 23:30 要求的字段 + §7.4 的时间字段
                            w.writerow([ts, var,
                                        float(f[2]),   # 昨收
                                        float(f[3]),   # 现价
                                        float(f[4]),   # 当日高
                                        float(f[5]),   # 当日低
                                        int(f[8]),     # 累计量（股）
                                        float(f[9]),   # 累计额（元）
                                        f[30] if len(f) > 30 else "",  # 新浪日期
                                        f[31] if len(f) > 31 else ""])  # 新浪时刻
                            n_rows += 1
                        except (ValueError, IndexError):
                            n_err += 1
            except Exception as e:
                n_err += 1
                if n_err <= 3:
                    print(f"[bars5m] batch {i//800} fail: {repr(e)[:80]}", flush=True)
        csvf.flush()
        _t.sleep(60)

    csvf.close()

    # ---- 收盘后：合成 + 质检 + 归档 ----
    synth = _synthesize(snap_file, today)
    steps = [
        _step("collect", n_rows > 0, rows=n_rows, requests=n_req,
              errors=n_err, stocks=len(syms)),
        _step("synthesize", synth.get("ok", False),
              **{k: v for k, v in synth.items() if k != "ok"})]
    return {"steps": steps,
            "metrics": {"rows": n_rows, "requests": n_req,
                        "errors": n_err, "stocks": len(syms), **synth}}


# ---------- 合成（调用 vinf.data.bars5m.build_bars）----------

def _synthesize(snap_csv, today):
    """解析 CSV → build_bars（逐快照累计差分）→ 5 分钟聚合 → qa_vs_daily。"""
    from vinf.data.bars5m import build_bars, qa_vs_daily, store_day
    from vinf.data.core import connect_ro

    if not os.path.isfile(snap_csv):
        return {"ok": False, "error": "no_snapshot"}
    df = pd.read_csv(snap_csv)
    if df.empty:
        return {"ok": False, "error": "empty_snapshot"}

    # REVIEW_092 §7.4：收盘竞价完整性——最后一轮快照的新浪时刻须 ≥15:00:00，
    # 否则 '1500' 终盘 bar 不可信（旧 CSV 无该列 → None，不设门）
    close_complete = _close_complete(df)

    df["ts_dt"] = pd.to_datetime(df["ts"])
    df["slot"] = df["ts_dt"].dt.strftime("%H%M").apply(_to_5min_slot)
    # 过滤掉午休和收盘后的快照（slot=None）
    df = df[df["slot"].notna()]
    if df.empty:
        return {"ok": False, "error": "no_valid_slots_after_filter"}

    # 统一 code 为 6 位数字（SELF_CHECK 三.1：sh600000 → 600000）
    df["code_bare"] = df["code"].apply(
        lambda c: c[2:] if str(c)[:2] in ("sh", "sz") else str(c)[:6])

    # 构造 build_bars 输入：每个快照一条（build_bars 做逐条累计差分）
    snaps = []
    for ts_val, g_ts in df.groupby("ts", sort=True):
        snap_dict = {}
        slot = g_ts["slot"].iloc[0]
        for _, row in g_ts.iterrows():
            snap_dict[str(row["code_bare"])] = {
                "px": float(row["price"]),
                "day_high": float(row["day_high"]),
                "day_low": float(row["day_low"]),
                "cum_vol_share": float(row["cum_vol"]),
                "cum_amount": float(row["cum_amount"]),
                "pre": float(row["prev_close"]),
            }
        snaps.append((slot, str(ts_val), snap_dict))

    # build_bars 做逐快照累计差分 → 得到每分钟的 vol/amount 增量
    minute_bars = build_bars(snaps, today)
    if minute_bars.empty:
        return {"ok": False, "error": "no_bars", "n_snaps": len(snaps)}

    # 聚合为 5 分钟 bar（open=首条 open, close=末条 close, high=max, low=min）
    bars = minute_bars.groupby(["code", "slot"]).agg(
        open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"),
        vol=("vol", "sum"), amount=("amount", "sum"),
        hl_sampled=("hl_sampled", "max"),
        auction_mixed=("auction_mixed", "max"),
        snap_ts=("snap_ts", "last"),
    ).reset_index()
    bars["date"] = today
    bars["src"] = "sina_hq"

    # 入库（parquet）
    path = store_day(bars, today, src="sina_hq")

    # 质检（收盘/量/额 vs daily，全部股票）
    con = connect_ro()
    qa = qa_vs_daily(bars, con, today)
    con.close()

    # 归档原始 CSV（压缩成功 + 行数一致才删）
    archive_ok = _archive_csv(snap_csv)

    ok = qa.get("pass", False) and (close_complete is not False)
    return {"ok": ok,
            "bars": len(bars), "stocks": int(bars["code"].nunique()),
            "slots": int(bars["slot"].nunique()),
            "parquet": os.path.basename(path),
            "close_complete": close_complete,
            "qa": qa, "archive_ok": archive_ok}


def _to_5min_slot(hhmm):
    """REVIEW_092 §7.3：统一为**终点标签**（与 BaoStock/Wind 约定一致）。

    - 0925–0929 → '0925'（竞价单独一根）
    - 0930–1130 → 该时刻所在 5 分钟 bar 的**终点**：0935…1130（上午 24 根）
    - 1131–1259 → None（午休）
    - 1300–1459 → 1305…1500（下午 24 根）
    - 1500–1503 → '1500'（收盘竞价终盘）
    - 1504+ → None（盘后推送，累计不再变化）
    合计 48 根连续竞价 bar + 1 根竞价。旧起点标签（0930…1455，51 槽含
    1130/1500 残段）自 2026-10-12 首个正式采集日起废止。
    """
    h, m = int(hhmm[:2]), int(hhmm[2:4])
    mins = h * 60 + m
    if 565 <= mins <= 569:                    # 09:25–09:29 竞价
        return "0925"
    if 570 <= mins <= 690:                    # 09:30–11:30 上午
        end = mins if mins % 5 == 0 else (mins // 5 + 1) * 5
        if end == 570:
            end = 575                         # 09:30:00 属 0935 这根
        return f"{end // 60:02d}{end % 60:02d}"
    if 691 <= mins <= 779:                    # 午休
        return None
    if 780 <= mins <= 903:                    # 13:00–15:03 下午（含收盘竞价窗口）
        end = mins if mins % 5 == 0 else (mins // 5 + 1) * 5
        if end == 780:
            end = 785                         # 13:00:00 属 1305 这根
        if end > 900:
            end = 900                         # 15:01–15:03 → 收盘终盘 '1500'
        return f"{end // 60:02d}{end % 60:02d}"
    return None


def _archive_csv(snap_csv):
    """压缩原始 CSV，验证行数一致后删除原文件。失败保留原文件 + ALERTS。"""
    import zipfile
    try:
        zip_path = snap_csv.replace(".csv", ".zip")
        with open(snap_csv, encoding="utf-8") as _fh:
            n_lines = sum(1 for _ in _fh)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(snap_csv, os.path.basename(snap_csv))
        # 验证解压后行数
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(os.path.basename(snap_csv)) as f:
                n_unzip = sum(1 for _ in f)
        if n_unzip == n_lines:
            os.remove(snap_csv)
            return True
        else:
            from vinf.timeutil import iso_cn
            alerts = os.path.join(os.environ.get(
                "VINF_OPS_ROOT", "D:/stockdb/ops"), "status", "ALERTS.md")
            with open(alerts, "a", encoding="utf-8") as f:
                f.write(f"{iso_cn()}\tbars5m\t一般\tCSV归档行数不一致"
                        f"（{n_lines} vs {n_unzip}），原文件保留\n")
            return False
    except Exception:
        return False


# ---------- 看门狗 ----------

def _lock_pid(lock_path):
    try:
        with open(lock_path, encoding="utf-8") as _fh:
            parts = _fh.read().strip().split()
        return int(parts[0]) if parts else None
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid, lock_path=None):
    if pid is None:
        return False
    try:
        import psutil
        proc = psutil.Process(pid)
        try:
            cmdline = " ".join(proc.cmdline())
        except Exception:
            cmdline = ""
        if "bars5m_collect" not in cmdline:
            return False
        info_path = os.path.join(os.path.dirname(lock_path or ""),
                                 "bars5m_collect.info")
        if os.path.exists(info_path):
            try:
                with open(info_path, encoding="utf-8") as _fh:
                    parts = _fh.read().strip().split()
                recorded_ct = float(parts[1]) if len(parts) > 1 else None
                if recorded_ct is not None:
                    if abs(proc.create_time() - recorded_ct) > 1.0:
                        return False
            except (ValueError, OSError, IndexError):
                pass
        return True
    except Exception:
        return False


def job_bars5m_wd(rec):
    """看门狗：PID 死→清锁+重启（10 分钟互斥）；PID 活+快照过期→卡死告警。"""
    from vinf.timeutil import now_cn
    from .runner import OPS_ROOT

    lock_path = os.path.join(OPS_ROOT, "locks", "bars5m_collect.lock")
    pid = _lock_pid(lock_path)
    alive = _pid_alive(pid, lock_path)

    OUT_DIR = os.path.join(PROJECT_OUT, "bars5m")
    today = now_cn().strftime("%Y%m%d")
    snap = os.path.join(OUT_DIR, f"snapshots_{today}.csv")
    snap_fresh = False
    if os.path.isfile(snap):
        snap_fresh = (_t.time() - os.path.getmtime(snap)) < 180

    if alive and snap_fresh:
        return {"steps": [_step("check", True, pid=pid, snap_fresh=True,
                                note="主进程正常")],
                "metrics": {"action": "no_restart"}}

    if not alive:
        if os.path.exists(lock_path):
            try:
                os.remove(lock_path)
            except OSError:
                pass
        wd_flag = os.path.join(OPS_ROOT, "locks", "bars5m_collect.wd_restart")
        if os.path.exists(wd_flag):
            try:
                with open(wd_flag, encoding="utf-8") as _fh:
                    last_ts = float(_fh.read().strip())
                if _t.time() - last_ts < 600:
                    return {"steps": [_step("check", True,
                                            note="10 分钟内已重启过")],
                            "metrics": {"action": "no_restart_recent"}}
            except (ValueError, OSError):
                pass
        try:
            os.makedirs(os.path.dirname(wd_flag), exist_ok=True)
            with open(wd_flag, "w", encoding="utf-8") as _fh:
                _fh.write(str(_t.time()))
        except Exception:
            pass
        import subprocess
        import sys
        subprocess.Popen(
            [sys.executable, "-m", "vinf.ops", "run", "bars5m_collect"],
            cwd="D:/stockdb/vinf_factors",
            creationflags=0x00000008, close_fds=True)
        return {"steps": [_step("restart", True, pid=pid,
                                note="PID 死亡，清锁后脱离重启")],
                "metrics": {"action": "restarted"}}

    if alive and not snap_fresh:
        alerts = os.path.join(OPS_ROOT, "status", "ALERTS.md")
        try:
            from vinf.timeutil import iso_cn
            os.makedirs(os.path.dirname(alerts), exist_ok=True)
            with open(alerts, "a", encoding="utf-8") as f:
                f.write(f"{iso_cn()}\tbars5m_wd\t一般\t主进程 PID={pid} "
                        f"卡死（快照超3分钟未更新），不重启\n")
        except Exception:
            pass
        return {"steps": [_step("stuck", True, pid=pid,
                                note="卡死：不重启，已写ALERTS")],
                "metrics": {"action": "stuck_alerted"}}

    return {"steps": [_step("unknown", False)], "metrics": {"action": "unknown"}}


def _close_complete(df):
    """REVIEW_092 §7.4：是否存在新浪时刻 ≥15:00:00 的快照（收盘竞价终盘）。
    旧 CSV 无 sina_time 列 → None（不设门）。"""
    if "sina_time" not in df.columns:
        return None
    st = df["sina_time"].dropna().astype(str).str.strip()
    if not len(st):
        return None
    return bool((st >= "15:00:00").any())
