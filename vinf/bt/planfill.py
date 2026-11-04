# -*- coding: utf-8 -*-
"""B1 plan/fill：冻结模拟账户的计划与成交（REVIEW_077 一.6；周六 G3 注册）。

plan（21:35 交易日）：读因子仓 score_v2 → Engine2 plan_day（默认候补 2K）→
    写冻结账本 plans.jsonl（含 score_v2 版本号 + trial_seq）。
fill_am（09:27 交易日）：读 09:26 auction_full CSV → 候补名单规则（一字涨停
    跳过→递补、停牌跳过、递补后仍 ≤K）→ 写 fills.jsonl。
fill_pm（16:55 交易日）：按收盘价对未成交部分记账 → 写 fills.jsonl。
"""
import csv
import json
import os

def _text_lines(path):
    with open(path, encoding="utf-8") as stream:
        yield from stream
import sys
from datetime import timedelta

import numpy as np

from .frozen import FrozenLedger
from vinf.ops.prod_reliability import read_retry, bounded_connection

LEDGER_DIR = r"D:\stockdb\vinf_factors\accounts"
# REVIEW_092 §2.4 / REVIEW_093 三.1：生产执行层（复用 Engine2 的等价实现）
# 通过 2025H2 等价测试以前，fill 一律写 _dryrun 账本，正式账本一个字节不动。
# 2026-10-11 07:xx 改回 True：REVIEW_098 三预授权条件全部满足——
# ① v3.1=11.4486% 已入账（S 前缀影响 -2.2bp）；
# ② Engine2(含 S 前缀过滤) 20261009 plan_day 与冻结计划**前 10 完全一致**
#   （证据 review/evidence/098/Q0_20261009_run.log）；
# ③ 周一 08:30 前完成。
# 前推账户起始日 = 2026-10-12（周一）。
EXECUTION_LAYER_READY = True
DRYRUN_LEDGER_DIR = os.path.join(LEDGER_DIR, "_dryrun")
# REVIEW_094 一.4：_dryrun 只能由 fill_am 写。计时、实测、实验性运行
# 的账本根目录一律用 _scratch（隔离于生产 dryrun 之外）。
SCRATCH_LEDGER_DIR = os.path.join(LEDGER_DIR, "_scratch")


def _window_start(con, decision_date, n_days=120):
    """决策日往前数 n_days 个开市日的日期（trade_cal）。日历不可用回退
    20200102（完整网格，慢但正确）。"""
    import sqlite3
    try:
        con2 = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
        rows = con2.execute(
            "SELECT cal_date FROM trade_cal WHERE CAST(is_open AS INTEGER)=1 "
            "AND cal_date<=? ORDER BY cal_date DESC LIMIT ?",
            (str(decision_date), int(n_days))).fetchall()
        con2.close()
        if rows:
            return rows[-1][0]
    except Exception:
        pass
    return "20200102"


def _mirror_plan_to_dryrun(account, decision_date, real_root=None, dryrun_root=None,
                           dst_account=None):
    """把正式账本里 decision_date 的计划行**原样字节**复制到 dryrun 账本。

    - 幂等（REVIEW_094 一.2 改为 hash 比对）：dryrun 已有该日计划时，
      **hash 相同**才算幂等直接返回；hash 不同 → 报错（dryrun 被别的
      运行污染过），绝不静默返回（曾因 C3 计时写入同日不同 ts 的计划
      导致周二起镜像天天断链——REVIEW_094 一）。
    - 链一致：复制行的 prev 必须等于 dryrun 链尾哈希，否则拒绝（防分叉）。
    - 原样复制保证 append_fill 的 R5 校验（计划存在/时间戳/前一交易日）
      在 dryrun 账本内同样成立。
    - dst_account：目标账户名（默认同名）——REVIEW_092 §2 第 3 条用它把
      main_300k 的计划按字节同步给 main_500k（同相位、目标相同，资金在
      执行层按各账户 capital 区分）。
    返回计划 dict；正式账本无该日计划返回 None。
    """
    from .frozen import FrozenLedger
    real = FrozenLedger(account, root=real_root or LEDGER_DIR)
    plan = real.get_plan(decision_date)
    if plan is None:
        return None
    dry = FrozenLedger(dst_account or account, root=dryrun_root or DRYRUN_LEDGER_DIR)
    existing = dry.get_plan(decision_date)
    if existing is not None:
        if existing.get("hash") != plan.get("hash"):
            raise ValueError(
                f"dryrun 账本已含 {decision_date} 的**不同**计划"
                f"（dryrun hash={str(existing.get('hash'))[:8]}… ≠ "
                f"正式 {str(plan.get('hash'))[:8]}…，ts={existing.get('ts')}）——"
                f"dryrun 被污染（REVIEW_094 一.2），拒绝镜像，需人工隔离")
        return plan
    raw = None
    for ln in _text_lines(real.plan_file):
        try:
            if json.loads(ln.strip()).get("date") == decision_date:
                raw = ln if ln.endswith("\n") else ln + "\n"
        except json.JSONDecodeError:
            continue
    if raw is None:
        return None
    prev = dry._last_hash(dry.plan_file)
    if json.loads(raw.strip()).get("prev") != prev:
        raise ValueError(
            f"dryrun 计划链与正式账本不同步（链尾 {prev[:8]}… ≠ 复制行 prev），"
            f"拒绝复制（R5）")
    with open(dry.plan_file, "a", encoding="utf-8") as f:
        f.write(raw)
    return plan


def plan_next_day(account_name, capital, board_permission=None, decision_date=None,
                  ledger_root=None):
    """生成次日计划 → 冻结账本。返回 (plan, account)。

    account_name: "main_30w" / "main_50w" / "chinext_obs" 等
    board_permission: 可交易板块集合（默认从账本配置读）
    decision_date: 决策日 YYYYMMDD（默认=今天；测试时可传具体日期）
    ledger_root: 账本根目录（默认 LEDGER_DIR；C3 计时实测等场景写 _dryrun 用）
    plan["timing"]: 各阶段秒数 {load_base_s, augment_s, load_store2_s, plan_day_s}
    """
    from vinf.timeutil import now_cn
    from vinf.factors.store import load_store2
    from vinf.bt.engine2 import Engine2, ExecConfig, augment_base  # plan_day 是方法
    # REVIEW_092 2.7（C4 证据确认）：runner 只把 vinf_factors 放进 sys.path，
    # scripts/（research_engine 所在地）不在——不补的话计划任务在导入处崩。
    _scripts = os.path.abspath(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "scripts"))
    if _scripts not in sys.path:
        sys.path.insert(0, _scripts)
    from research_engine import load_base
    from vinf.data.core import connect_ro

    if decision_date is None:
        today = now_cn()
        decision_date = today.strftime("%Y%m%d")
    import time as _time
    timing = {}                              # REVIEW_093 三.2（C3）：各阶段用时
    t0 = _time.time()
    # Q7.1 完整性门禁：四表一致 + 行数 ≥97% + index_daily（决策日前置检查）
    from vinf.data.integrity import integrity_gate
    def read_integrity():
        with bounded_connection(connect_ro()) as con:
            return integrity_gate(con, str(decision_date))
    ok_gate, gate_detail = read_retry(read_integrity, label="plan.integrity")
    if not ok_gate:
        raise ValueError(f"完整性门禁未过（Q7.1）: {gate_detail.get('fail', '')}")
    timing["integrity_gate_s"] = round(_time.time() - t0, 1)
    ledger = FrozenLedger(account_name, root=ledger_root or LEDGER_DIR,
                          board_permission=board_permission)

    # REVIEW_093 三.2（C3=867s 超 600s 任务超时）：生产计划不需要 2020 年起的
    # 完整网格——plan_day 默认口径只用 t 日截面（ST/板块/价格/市值/停牌/退市
    # 全部是 t 日值）。只加载最近 120 个开市日（等价性验证见
    # review/evidence/093/C3_plan_timing.txt 的等效对照部分）。
    def read_plan_base():
        with bounded_connection(connect_ro()) as con:
            start = _window_start(con, decision_date, n_days=120)
            base = load_base(con, start=start, end=decision_date,
                             seal_study="production_planfill", seal_purpose="forward_execution")
            return augment_base(base, con)
    base = read_retry(read_plan_base, label="plan.base")
    timing["load_base_s"] = round(_time.time() - t0, 1)
    timing["augment_s"] = None  # included in bounded read preparation
    dates = base["dates"]
    if decision_date not in dates:
        return None, ledger
    t = dates.index(decision_date)

    # 读 score_v2（因子仓权威列）
    _t1 = _time.time()
    st = read_retry(lambda: load_store2(start=decision_date, end=decision_date), label="plan.score")
    timing["load_store2_s"] = round(_time.time() - _t1, 1)
    if st.empty:
        return None, ledger
    scores = dict(zip(st.code.astype(str), st.score_v2))

    # 构建当日截面分数 → 对齐 base 日期轴的 2D 矩阵
    # （plan_day 按 score[t] 取行并做布尔掩码赋值，1D 向量会在
    #   sc[st_k > 0] = np.nan 处炸 TypeError——2026-10-10 实测）
    _t1 = _time.time()
    codes = list(base["codes"])
    sc_vec = np.full(len(codes), np.nan)
    for j, c in enumerate(codes):
        if c in scores and np.isfinite(scores[c]):
            sc_vec[j] = scores[c]
    sc = np.full((t + 1, len(codes)), np.nan)
    sc[t] = sc_vec

    # Engine2 plan_day（默认 bench_mult=2 → 候补 2K）
    cfg = ExecConfig(capital=capital)
    eng = _make_engine(base, cfg)
    targets = eng.plan_day(sc, t, K=10, pool="main")
    timing["plan_day_s"] = round(_time.time() - _t1, 1)

    # 按板块权限过滤（REVIEW_090 修复）
    # filter 返回 (allowed_codes, flags)，不是 (tradable, observation_codes)
    target_codes = [codes[j] for j in targets]

    # S 前缀剔除（生产通道，2026-10-10 实测 S佳通 600182 入选）：
    # 未股改股票涨跌停为 5%，结构与正常股不同，生产不买。
    # 只在生产层过滤——研究网格 st_kind 口径不动（A1016 基线不受影响）。
    names = _code_names(target_codes)
    s_excluded = [c for c in target_codes
                  if str(names.get(str(c), "")).startswith("S")]
    if s_excluded:
        target_codes = [c for c in target_codes
                        if str(c) not in s_excluded]

    target_boards = []
    for c in target_codes:
        b = str(c)
        if b[:2] == "60" or b[:3] in ("000", "001", "002", "003"):
            target_boards.append("main")
        elif b[:3] == "300":
            target_boards.append("chinext")
        elif b[:3] == "688":
            target_boards.append("star")
        else:
            target_boards.append("other")
    allowed, flags = ledger.filter_targets_by_permission(target_codes, target_boards)
    tradable = allowed  # 可交易的目标
    observation = [c for c, f in zip(target_codes, flags)
                   if f == "observation_only"]  # 仅观察

    # R3（REVIEW_099 三）：plan 写账本带上前 2K 只的分数（=Engine2 候补池
    # bench_mult=2 口径），供事后核对候补递补顺序与当日全截面分布
    _finite = [(c, float(s)) for c, s in scores.items() if np.isfinite(s)]
    _finite.sort(key=lambda x: -x[1])
    top2k_scores = [[c, round(s, 6)] for c, s in _finite[:2000]]

    plan = {
        "decision_date": decision_date,
        "execution_date": _next_trade_date(decision_date),
        "targets": [{"code": c, "rank": i + 1, "tradable": True}
                    for i, c in enumerate(tradable)],
        "candidates": [{"code": c, "rank": i + 1 + len(tradable), "tradable": False}
                       for i, c in enumerate(observation)],
        "score_version": "score_v2",
        "engine": "Engine2 bench_mult=2",
        "K": 10,
        "capital": capital,
        "timing": timing,
    }
    ledger.append_plan(decision_date, [c["code"] for c in plan["targets"]],
                       metadata={"score_version": "score_v2",
                                 "candidates": [c["code"] for c in plan["candidates"]],
                                 "K": 10,
                                 "s_prefix_excluded": s_excluded,
                                 "top2k_scores": top2k_scores})
    return plan, ledger


class DataNotReadyError(Exception):
    """执行日数据尚未入库（如 16:55 日线未到）——调用方按'稍后再试'处理。"""


def _am_exec_line_exists(ledger, date8):
    """账本最后一条 = 当日上午换仓行（rebalance=True 且 nav_pending=True）。"""
    import json as _j
    if not os.path.isfile(ledger.fill_file):
        return False
    last = None
    for ln in _text_lines(ledger.fill_file):
        try:
            last = _j.loads(ln)
        except Exception:
            continue
    if not last or last.get("date") != str(date8):
        return False
    st = last.get("state") or {}
    return bool(st.get("rebalance") or st.get("am_events_applied")) and bool(st.get("nav_pending"))


def _day_already_marked(ledger, date8, mode):
    """幂等守卫（REVIEW_095 二）。

    - mode="execute"（fill_am 09:27）：当日已有换仓行（state.rebalance，
      nav_pending 可为 True）或完结行 → True（防重复执行/重复买入）；
    - mode="nav_only"（收盘记账）：当日已有**完结**（非 nav_pending）行才
      True——上午换仓行（pending）不挡收盘记账，收盘行写完后晚间的
      job_plan 补记会因完结而跳过。
    """
    import json as _j
    if not os.path.isfile(ledger.fill_file):
        return False
    last = None
    for ln in _text_lines(ledger.fill_file):
        try:
            last = _j.loads(ln)
        except Exception:
            continue
    if not last or last.get("date") != str(date8):
        return False
    st = last.get("state") or {}
    if mode == "execute":
        return bool(st.get("rebalance") or st.get("am_events_applied")) or not st.get("nav_pending", False)
    return not st.get("nav_pending", False)


def execute_day_for_account(account, capital, decision_date, exec_date, quotes,
                            base=None, ledger_root=None, K=10, H=30,
                            plan_required=True, close_px_available=True,
                            now=None, nav_only=False, quote_context=None):
    """生产执行层：一个账户一个交易日的完整执行（REVIEW_092 §2.2；
    REVIEW_095 一/二/三 修正版）。

    - **执行模式**（fill_am 09:27）：网格只加载到**决策日**（09:27 时
      daily 还没有执行日行），执行日用竞价报价补一行
      （executor.append_execution_day：raw_open=竞价价、traded=非停牌、
      涨/跌停旗标来自竞价、delist/st_kind 沿用决策日、其余 NaN）。
      当日 nav 记 null+pending（不提前写收盘价）。
    - **nav_only 模式**（收盘记账）：网格加载到执行日（需 daily 已含该日，
      否则抛 DataNotReadyError——交给 21:35 job_plan 补记）。
    - 相位（REVIEW_095 三）：换仓日按 trade_cal 从账本首份计划决策日数
      第 30k 个开市日，**不依赖网格窗口**。
    - 幂等（REVIEW_095 二）：当天已有完结行 → 返回 ({"skipped": True}, None)。
    - 先卖后买/费用/整手/现金约束/顺延全部复用 Engine2.fill_day。
    返回 (rec, plan_hash)。
    """
    from .frozen import FrozenLedger
    from .engine2 import ExecConfig, augment_base
    from .executor import ProductionExecutor
    from vinf.data.core import connect_ro

    ledger = FrozenLedger(account, root=ledger_root or LEDGER_DIR)
    if _day_already_marked(ledger, exec_date,
                           "nav_only" if nav_only else "execute"):
        return {"skipped": True, "date": str(exec_date)}, None
    plan = ledger.get_plan(decision_date)
    inception = _first_plan_date(ledger)

    if base is None:
        # research_engine 在 scripts/ 下（C4 修复同款路径注入）
        _scripts = os.path.abspath(os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "scripts"))
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        from research_engine import load_base
        def read_execution_base():
            with bounded_connection(connect_ro()) as con:
                start = _window_start(con, exec_date, n_days=130)
                grid_end = exec_date if nav_only else decision_date
                return augment_base(load_base(con, start=start, end=grid_end,
                                              seal_study="production_planfill",
                                              seal_purpose="forward_execution"), con)
        base = read_retry(read_execution_base, label="close.base")
    dates = list(base["dates"])
    ex = ProductionExecutor(base, ExecConfig(capital=capital), ledger,
                            K=K, H=H, inception_date=inception,
                            code_index={str(c): j
                                        for j, c in enumerate(base["codes"])})
    ex.restore_from_ledger({d: i for i, d in enumerate(dates)})
    if quote_context is not None:
        ex.quote_context = quote_context

    # R81: phase and restored holdings, not yesterday's plan, drive non-rebalance marks.
    phase = ex.cal_offset(exec_date)
    if phase is None:
        raise ValueError("phase_unavailable: inception or exchange calendar missing")
    if phase % H == 1 and plan is None and plan_required and not _am_exec_line_exists(ledger, exec_date):
        raise ValueError(f"{account} 换仓日账本无 {decision_date} 计划")
    if nav_only:
        # 收盘记账：需执行日日线已入库
        if exec_date not in dates:
            raise DataNotReadyError(
                f"daily 尚无 {exec_date}（{dates[-1]} 截止）——数据到后补记")
        t = dates.index(exec_date)
        # 同日已有上午换仓行（rebalance+pending）→ 分红/退市已在上午计过，
        # 补记只算净值（apply_events=False，防分红双算）
        am_done = _am_exec_line_exists(ledger, exec_date)
        rec = ex.day(t, plan_codes=None, close_px_available=True,
                     apply_events=not am_done)
        ex.write_day(rec, plan_hash=None, now=now)
        return rec, None

    # 执行模式（上午）：网格到决策日 + 竞价补执行日行
    if decision_date not in dates:
        raise ValueError(
            f"决策日 {decision_date} 不在网格（{dates[0]}..{dates[-1]}）")
    if not ex.is_exec_date(exec_date) and not ex.has_due_deferred(exec_date):
        # 非换仓执行日：上午无事可做
        return None, None
    t = ex.append_execution_day(exec_date, quotes)
    plan_codes = ([str(c) for c in plan.get("targets", [])]
                  if plan is not None else None)
    rebalance = ex.is_exec_date(exec_date)
    rec = ex.day(t, plan_codes=plan_codes if rebalance else None, close_px_available=False)
    ph = plan.get("hash") if plan is not None and rebalance else None
    ex.write_day(rec, plan_hash=ph, now=now)
    return rec, ph


def _first_plan_date(ledger):
    """账本首份计划的决策日（相位锚）。无计划返回 None。"""
    first = None
    if ledger.plan_file and os.path.isfile(ledger.plan_file):
        for ln in _text_lines(ledger.plan_file):
            try:
                d = json.loads(ln.strip()).get("date")
                if d and (first is None or d < first):
                    first = d
            except json.JSONDecodeError:
                continue
    return first


def _code_names(codes):
    """查股票名称（只读 relay 库 stock_basic_L）。查不到的名字返回空串。"""
    import sqlite3
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    out = {}
    for c in codes:
        bare = str(c)[:6]
        ts = bare + (".SH" if bare[:2] == "60" else ".SZ")
        row = con.execute("SELECT name FROM stock_basic_L WHERE ts_code=?",
                          (ts,)).fetchone()
        out[str(c)] = row[0] if row else ""
    con.close()
    return out


def _make_engine(base, cfg):
    from vinf.bt.engine2 import Engine2
    return Engine2(base, cfg)


def _next_trade_date(d):
    """下一交易日（简化：跳过周末；交易日历在运行器守卫层把关）。"""
    from datetime import datetime
    dt = datetime.strptime(d, "%Y%m%d")
    nxt = dt + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.strftime("%Y%m%d")


def fill_from_auction(account_name, decision_date, auction_csv, root=None):
    """09:27 fill：读竞价 CSV 执行候补名单规则。

    返回 (fills, stats)——fills 含每只的实际撮合价/量/动作。
    """
    ledger = FrozenLedger(account_name, root=root or LEDGER_DIR)
    plan = ledger.get_plan(decision_date)
    if plan is None:
        return None, {"error": "no_plan"}

    # 读竞价 CSV
    if not os.path.isfile(auction_csv):
        return None, {"error": "no_auction_csv", "path": auction_csv}
    quotes = {}
    for row in csv.DictReader(_text_lines(auction_csv)):
        quotes[row["code"]] = {
            "auction_px": float(row["auction_px"] or 0),
            "auction_vol": int(row["auction_vol"] or 0),
            "suspended": row.get("suspended") == "1",
            "at_limit_up": row.get("at_limit_up") == "1",
            "at_limit_down": row.get("at_limit_down") == "1",
            "limit_up": float(row.get("limit_up") or 0),
        }

    meta = plan.get("metadata", {})
    K = meta.get("K", 10)
    targets = plan.get("targets", [])
    candidates = meta.get("candidates", [])
    fills = []
    bought = 0
    for c in list(targets) + list(candidates):
        if bought >= K:
            break
        q = quotes.get(c)
        if q is None:
            fills.append({"code": c, "action": "NO_QUOTE"})
            continue
        if q["suspended"]:
            fills.append({"code": c, "action": "SKIP_SUSPENDED"})
            continue
        if q["at_limit_up"]:
            fills.append({"code": c, "action": "SKIP_LIMIT_UP"})
            continue
        if q["auction_px"] <= 0:
            fills.append({"code": c, "action": "SKIP_NO_AUCTION"})
            continue
        fills.append({
            "code": c, "action": "BUY",
            "auction_px": q["auction_px"],
            "auction_vol": q["auction_vol"],
        })
        bought += 1

    stats = {"n_target": len(targets), "n_bought": bought,
             "n_skipped": sum(1 for f in fills if f["action"].startswith("SKIP")),
             "execution_date": meta.get("execution_date")}
    exec_date = plan.get("metadata", {}).get("execution_date") or _next_trade_date(decision_date)
    ledger.append_fill(exec_date, fills, nav=1.0, positions=[],
                       plan_hash=plan.get("hash"))
    return fills, stats
