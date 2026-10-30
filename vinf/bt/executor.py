# -*- coding: utf-8 -*-
"""生产执行层（REVIEW_092 §2 第 2 条；REVIEW_095 一/三 修正）：复用 Engine2。

设计（不另写撮合）：
- 唯一记账大脑 = Engine2（fill_day/_dividends_at/_close_delisted/nav_at 原样
  调用）。本类只做四件事：
  1) **喂价（REVIEW_095 一）**：上午 09:27 执行时 daily 表里还没有执行日
     行（16:50 才拉）——网格只加载到**决策日**，执行日用竞价报价**补一行**：
     raw_open=竞价价、traded=非停牌、one_word_up=竞价≥涨停（买侧跳过）、
     one_word_dn=竞价≤跌停（卖侧顺延）、delist/st_kind 沿用决策日、其余
     NaN（09:27 不知道最高/最低，不用一字板网格）。
  2) **相位（REVIEW_095 三）**：换仓日按 trade_cal 从**起始决策日**（账本
     元数据）数第 30k 个交易日，不依赖网格窗口（窗口 ~130 日会滑出锚点）。
  3) **状态持久化**：每日 现金/持仓(含 px_in、cost、buy_date)/rebalance/
     nav_pending/inception 写入 fills.jsonl 的 state 字段；每日新进程恢复。
  4) **无未来数据**：上午行 nav=null+nav_pending，收盘净值由晚间任务补
     （09:27 不把当日收盘价写进账本）。

等价性：2025H2 全量回放（含"执行日无日线、只有竞价"的真实形态）对照
Engine2.run —— tests/test_executor_equiv.py + scripts/executor_equiv_2025h2.py
+ tests/test_executor_p0.py。
"""
import json
import os

def _text_lines(path):
    with open(path, encoding="utf-8") as stream:
        yield from stream

import numpy as np


def _cal_offset(con, inception, d):
    """d 相对 inception 的开市日序号（inception 当日=0；inception<d）。
    trade_cal 不可用或 d<inception 返回 None。"""
    if not inception or not d or d < inception:
        return None
    try:
        row = con.execute(
            "SELECT COUNT(*) FROM trade_cal "
            "WHERE CAST(is_open AS INTEGER)=1 AND cal_date>? AND cal_date<=?",
            (inception, str(d))).fetchone()
        return row[0]
    except Exception:
        return None


def _cal_con():
    import sqlite3
    return sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)


class ProductionExecutor:
    """账户 = 一个 Engine2 + 冻结账本 + trade_cal 相位。"""

    def __init__(self, base, cfg, ledger, K=10, H=30, inception_date=None,
                 code_index=None):
        """
        base/cfg   : Engine2 的网格与配置（capital=账户资金）
        ledger     : FrozenLedger（计划与成交都写这里）
        K/H        : 每期股票数 / 换仓周期（开市日）
        inception_date : 起始**决策日** YYYYMMDD（相位锚点；账本首份计划的
                     决策日。None=尚未启动）
        code_index : {bare_code: j}；None 时由 base["codes"] 构建
        """
        from vinf.bt.engine2 import Engine2
        self.eng = Engine2(base, cfg)
        self.base = base
        self.cfg = cfg
        self.ledger = ledger
        self.K, self.H = K, H
        self.inception_date = str(inception_date) if inception_date else None
        self.ci = code_index or {str(c): j for j, c in enumerate(base["codes"])}
        self._trades_mark = 0          # 已写入账本的 trades 水位
        self._executions_mark = 0
        self.r89_deferred_book = {}
        self.quote_statuses = {}
        self.quote_context = None

    # ---------- 相位（trade_cal 数开市日，不依赖网格窗口；REVIEW_095 三） ----------

    def cal_offset(self, d):
        con = _cal_con()
        try:
            return _cal_offset(con, self.inception_date, d)
        finally:
            con.close()

    def is_decision_date(self, d):
        """决策日：从起始决策日起第 30k 个开市日（晚间出计划）。"""
        off = self.cal_offset(d)
        return off is not None and off % self.H == 0

    def is_exec_date(self, d):
        """执行日：决策日次一开市日（09:27 先卖后买）。"""
        off = self.cal_offset(d)
        return off is not None and off % self.H == 1

    def is_decision_day(self, t):
        return self.is_decision_date(str(self.base["dates"][t]))

    def is_exec_day(self, t):
        return self.is_exec_date(str(self.base["dates"][t]))

    # ---------- 执行日补行（REVIEW_095 一） ----------

    def append_execution_day(self, exec_date, quotes):
        """网格末尾用竞价报价补一个执行日行（上午 09:27 形态）。

        - raw_open = 竞价价（>0 才写，停牌/无竞价 NaN+traded=False）
        - traded = 非停牌且 px>0
        - one_word_up = 竞价≥涨停（买侧跳过递补；fill_day 语义）
        - one_word_dn = 竞价≤跌停（卖侧顺延）
        - delist / st_kind 沿用最后一行（决策日）——REVIEW_095 一.1
        - raw_close/高低/市值/额 全 NaN（09:27 不可知；不用一字板网格）
        返回执行日的行号 t（= 原 T）。
        """
        b = self.base
        T, N = b["T"], b["N"]
        pad = lambda g, fill: np.vstack([g, np.full((1, N), fill)])  # noqa: E731
        b["raw_open"] = pad(b["raw_open"], np.nan)
        if "raw_close" in b:
            b["raw_close"] = pad(b["raw_close"], np.nan)
        for k in ("amount", "total_mv"):
            if k in b:
                b[k] = pad(b[k], np.nan)
        b["traded"] = np.vstack([b["traded"], np.zeros((1, N), bool)])
        b["one_word_up"] = np.vstack([b["one_word_up"], np.zeros((1, N), bool)])
        b["one_word_dn"] = np.vstack([b["one_word_dn"], np.zeros((1, N), bool)])
        for flag, old in (("limit_up_open", "one_word_up"), ("open_le_dn", "one_word_dn")):
            b[flag] = np.vstack([b[flag], np.zeros((1, N), bool)]) if flag in b else b[old].copy()
        if "delist" in b:
            b["delist"] = np.vstack([b["delist"], b["delist"][-1:, :].copy()])
        if "st_kind" in b:
            b["st_kind"] = np.vstack([b["st_kind"], b["st_kind"][-1:, :].copy()])
        for k in ("ohfq", "chfq"):
            if k in b:
                b[k] = pad(b[k], np.nan)
        b["dates"] = list(b["dates"]) + [str(exec_date)]
        b["T"] = T + 1
        t = T
        from . import auction as A
        self.quote_statuses = {str(code): A.classify(q, q.get("official_suspended"))
                               for code, q in (quotes or {}).items()}
        for code, q in (quotes or {}).items():
            j = self.ci.get(str(code))
            if j is None:
                continue
            if self.quote_statuses[str(code)]["status"] != "matched_quote":
                continue
            px = float(q["px"])
            b["raw_open"][t, j] = px
            b["traded"][t, j] = True
            b["one_word_up"][t, j] = bool(q.get("at_limit_up"))
            b["one_word_dn"][t, j] = bool(q.get("at_limit_down"))
            b["limit_up_open"][t, j] = b["one_word_up"][t, j]
            b["open_le_dn"][t, j] = b["one_word_dn"][t, j]
        return t

    def has_due_deferred(self, date):
        return any(v["next_attempt_date"] <= str(date) and v["last_attempt_date"] != str(date)
                   for v in self.r89_deferred_book.values())

    def next_exchange_date(self, date):
        from .auction import next_exchange_date
        con = _cal_con()
        try:
            return next_exchange_date(con, date)
        finally:
            con.close()

    # ---------- 每日驱动 ----------

    def day(self, t, plan_codes=None, quotes=None, now=None,
            close_px_available=True, apply_events=True):
        """一个交易日。与 Engine2.run 的日序完全一致：
        dividends → close_delisted →（执行日）fill_day → nav。

        plan_codes: 执行日对应的决策日计划目标（bare code 列表，含候补；
                    None 且非执行日 → 只记净值）。
        quotes: 仅在网格**未含**执行日行时由 append_execution_day 使用；
                网格已含执行日（收盘记账形态）传 None。
        close_px_available: False = 上午执行，nav 记 null + nav_pending
                    （收盘后由晚间任务补真实净值）。
        apply_events: 换仓日的**收盘补记**（同日第二次进入）必须传 False
                    ——分红/退市平仓已在上午执行时计过，重复计会把分红
                    双算（2025H2 回放曾差出 +96/首日）。
        返回 dict 日结。
        """
        eng, b = self.eng, self.base
        from . import auction as A
        date = str(b["dates"][t])
        rebalance = self.is_exec_day(t)
        targets = [self.ci[c] for c in (plan_codes or []) if c in self.ci]
        if not close_px_available and self.quote_statuses:
            relevant = (list(plan_codes or []) + [str(b["codes"][p["j"]]) for p in eng.positions]
                        if rebalance else [v["code"] for v in self.r89_deferred_book.values()
                                           if v["next_attempt_date"] <= date and v["last_attempt_date"] != date])
            A.check_missing(relevant, self.quote_statuses, False)
        if apply_events:
            eng._dividends_at(t)
            eng._close_delisted(t)
        live = {A.key(eng, p) for p in eng.positions}
        for identity in list(self.r89_deferred_book):
            if identity not in live:
                self.r89_deferred_book.pop(identity)
        deferred_events = []
        if rebalance and plan_codes is not None:
            if not close_px_available and self.quote_statuses:
                needs_next = any(self.quote_statuses.get(str(b["codes"][p["j"]]), {}).get("status") == "no_auction_match" for p in eng.positions)
                A.fill(eng, t, targets, self.K, self.quote_statuses, self.r89_deferred_book,
                       self.next_exchange_date(date) if needs_next else None)
            else:
                eng.fill_day(targets, t - 1, K=self.K)
        elif not close_px_available and self.has_due_deferred(date):
            deferred_events = A.retry_next_day(eng, t, self.quote_statuses, self.r89_deferred_book,
                                               self.next_exchange_date(date))
        nav = eng.nav_at(t) if close_px_available else None
        executions = [dict(x) for x in eng.executions[self._executions_mark:]]
        self._executions_mark = len(eng.executions)
        import hashlib
        for seq, fill in enumerate(executions):
            identity = json.dumps([self.ledger.account, b["dates"][t], seq, fill], sort_keys=True)
            fill["execution_id"] = hashlib.sha256(identity.encode()).hexdigest()
        new_trades = eng.trades[self._trades_mark:]
        self._trades_mark = len(eng.trades)
        rec = {
            "date": b["dates"][t], "nav": float(nav) if nav is not None else None,
            "nav_status": "final" if close_px_available else "pending_close",
            "executions": executions,
            "nav_pending": not close_px_available,
            "cash": float(eng.cash),
            "positions": A.marked_positions(eng, t, close_px_available),
            "r89_deferred_book": self.r89_deferred_book,
            "deferred_events": deferred_events,
            "am_events_applied": bool(apply_events and not close_px_available),
            "auction_observation": self.quote_context,
            "rebalance": bool(rebalance),
            "inception_dec": self.inception_date,
            "trades": [dict(code=tr["code"], shares=tr["shares"],
                            kind=tr["kind"],
                            ret=float(tr["ret"]) if np.isfinite(tr["ret"]) else None,
                            buy_t=b["dates"][tr["buy_t"]], sell_t=b["dates"][tr["sell_t"]])
                       for tr in new_trades],
        }
        return rec

    def write_day(self, rec, plan_hash=None, now=None):
        """日结写入冻结账本（fills.jsonl 追加一行，state 随行）。"""
        self.ledger.append_fill(
            rec["date"], rec["trades"], nav=rec["nav"],
            positions=rec["positions"], plan_hash=plan_hash, now=now,
            nav_status=rec.get("nav_status"), executions=rec.get("executions", []),
            state={"cash": rec["cash"], "positions": rec["positions"],
                   "rebalance": rec["rebalance"],
                   "nav_pending": rec.get("nav_pending", False),
                   "inception_dec": rec.get("inception_dec"),
                   "r89_deferred_book": rec.get("r89_deferred_book", {}),
                   "am_events_applied": rec.get("am_events_applied", False),
                   "auction_observation": rec.get("auction_observation")})

    # ---------- 状态恢复 ----------

    def restore_from_ledger(self, dates_idx):
        """从账本最后一带 state 的 fills 行恢复 现金/持仓/起始决策日。
        dates_idx: {date_str: t}（网格内日期）。无快照 → 初始资金。
        快照有 inception_dec 且与当前不一致时以账本为准（账本是权威）。"""
        last = None
        import json as _j
        if os.path.isfile(self.ledger.fill_file):
            for ln in _text_lines(self.ledger.fill_file):
                try:
                    rec = _j.loads(ln)
                    if rec.get("state"):
                        last = rec
                except Exception:
                    continue
        if not last:
            return
        st = last["state"]
        if st.get("inception_dec"):
            self.inception_date = str(st["inception_dec"])
        self.eng.cash = float(st["cash"])
        self.r89_deferred_book = st.get("r89_deferred_book", {})
        if not isinstance(self.r89_deferred_book, dict):
            raise ValueError("invalid_persisted_r89_deferred_book")
        self.quote_context = st.get("auction_observation")
        pos = []
        for p in st.get("positions", []):
            j = self.ci.get(str(p.get("code")))
            t = dates_idx.get(str(p.get("buy_date")))
            if j is None or t is None:
                raise ValueError("persisted_holding_axis_missing_no_silent_drop:" + str(p.get("code")))
            pos.append(dict(j=j, shares=int(p["shares"]),
                            px_in=float(p["px_in"]), cost=float(p["cost"]),
                            buy_t=t, buy_date=str(p["buy_date"])))
        self.eng.positions = pos
