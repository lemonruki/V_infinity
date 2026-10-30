# -*- coding: utf-8 -*-
"""B1 plan/fill 冻结账本（SYSTEM_GAPS_ALPHA_READY）。

每日流程：
1. 决策时刻（数据全部入库并通过质检之后，约 21:30）：生成次日计划
   → 计算哈希 → 写入只追加的账本
2. 次日：按 Engine2 的规则模拟成交 → 成交与持仓逐日写入并哈希
3. 账本形成哈希链（每条含前一条哈希）

多账户支持：主板 30 万/50 万（可交易）+ 创业板（观察账户）。
"""
import hashlib
import json
import os

def _text_lines(path):
    with open(path, encoding="utf-8") as stream:
        yield from stream
from datetime import datetime

from vinf.timeutil import now_cn

LEDGER_ROOT_DEFAULT = r"D:\stockdb\vinf_factors\out\frozen"



def _prev_trade_date(date8):
    """查 trade_cal 取 date8 的前一个交易日（REVIEW_083 二.2）。"""
    import sqlite3
    con = sqlite3.connect(r"file:D:/stockdb/tushare_relay.db?mode=ro", uri=True)
    try:
        r = con.execute(
            "SELECT MAX(cal_date) FROM trade_cal WHERE is_open='1' AND cal_date<?",
            (date8,)).fetchone()
        return r[0] if r and r[0] else None
    finally:
        con.close()


class FrozenLedger:
    """只追加的冻结账本（哈希链）。R5：支持板块权限过滤。"""

    # 板块权限：可交易账户只允许主板，观察账户另记
    TRADABLE_BOARDS = {"main"}       # 用户当前只可交易主板
    OBSERVATION_BOARDS = {"chinext", "star"}  # 无权限，仅观察

    def __init__(self, account_name: str, root=None, board_permission=None):
        self.account = account_name
        _root = root or os.environ.get("VINF_LEDGER_ROOT", LEDGER_ROOT_DEFAULT)
        self.dir = os.path.join(_root, account_name)
        os.makedirs(self.dir, exist_ok=True)
        self.plan_file = os.path.join(self.dir, "plans.jsonl")
        self.fill_file = os.path.join(self.dir, "fills.jsonl")
        # R5：板块权限（None=不限，用于研究回放；生产账户必须指定）
        self.board_permission = board_permission

    def filter_targets_by_permission(self, targets, boards):
        """R5：按板块权限过滤目标列表。boards 是与 targets 等长的板块标签列表。
        可交易账户只保留主板标的；观察账户保留全部但标记。"""
        if self.board_permission is None:
            return targets, ["tradable"] * len(targets)
        filtered = []
        flags = []
        for tgt, bd in zip(targets, boards):
            if bd in self.board_permission:
                filtered.append(tgt)
                flags.append("tradable")
            else:
                flags.append("observation_only")
        return filtered, flags

    def _last_hash(self, path):
        """读最后一行的哈希。"""
        if not os.path.isfile(path):
            return "genesis"
        try:
            with open(path, encoding="utf-8") as stream:
                last = stream.readlines()[-1].strip()
            return json.loads(last).get("hash", "genesis")
        except (IndexError, json.JSONDecodeError):
            return "genesis"

    def _make_hash(self, prev_hash, payload):
        content = prev_hash + json.dumps(payload, ensure_ascii=False,
                                         sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def append_plan(self, date, targets, metadata=None, now=None):
        """写入一条计划（决策时刻生成）。
        R5：同一天重复写入拒绝；计划带生成时刻；targets 必须含板块信息。
        now 可注入时钟（历史回放用，如 2025H2 等价测试）。"""
        # R5：防重复——同一天不允许写两条计划
        if os.path.isfile(self.plan_file):
            for ln in _text_lines(self.plan_file):
                try:
                    entry = json.loads(ln.strip())
                    if entry.get("date") == date:
                        raise ValueError(
                            f"计划 {date} 已存在（hash={entry.get('hash', '?')[:8]}…），"
                            f"拒绝重复写入（R5）")
                except json.JSONDecodeError:
                    continue
        prev = self._last_hash(self.plan_file)
        payload = {
            "ts": (now or now_cn()).isoformat(),   # R5：生成时刻（哈希内）
            "date": date,
            "targets": targets,
            "metadata": metadata or {},
        }
        h = self._make_hash(prev, payload)
        entry = {**payload, "prev": prev, "hash": h}
        with open(self.plan_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return h

    def get_plan(self, date):
        """读指定日期的最新计划（无则 None）。"""
        path = self.plan_file
        if not os.path.isfile(path):
            return None
        latest = None
        for ln in _text_lines(path):
            try:
                rec = json.loads(ln)
                if rec.get('date') == date and 'targets' in rec:
                    latest = rec
            except Exception:
                continue
        return latest

    def append_fill(self, date, trades, nav, positions, plan_hash=None, now=None,
                    state=None, nav_status=None, executions=None):
        """写入一条成交记录（次日模拟成交后）。
        R5（REVIEW_083 二修正）：
        1. 截止时刻按传进来的成交日 date 算（不按 _now），回放/补跑判对；
        2. 计划的 date 必须等于成交日的前一个交易日（trade_cal 查），旧/未来都拒绝；
        3. ts 缺失或解析失败 → 拒绝（不放行）。
        now 参数可注入时钟。
        state（REVIEW_092 §2.2）：执行层完整账户状态（cash + 持仓含
        px_in/cost/buy_date + rebalance + nav_pending）——次日进程恢复用；
        旧行没有该字段（向后兼容）。"""
        _now = now or now_cn()
        if plan_hash:
            plan_found = False
            if os.path.isfile(self.plan_file):
                for ln in _text_lines(self.plan_file):
                    try:
                        entry = json.loads(ln.strip())
                        if entry.get("hash") == plan_hash:
                            plan_found = True
                            plan_ts = entry.get("ts", "")
                            plan_date = entry.get("date", "")
                            # 校验 1：计划日期 = 成交日前一交易日
                            prev_trade = _prev_trade_date(date)
                            if plan_date != prev_trade:
                                raise ValueError(
                                    f"计划 {plan_hash[:8]} 的日期 {plan_date} ≠ "
                                    f"前一交易日 {prev_trade}（R5）")
                            # 校验 2：ts 必须存在且可解析，且 < 成交日 09:15
                            if not plan_ts:
                                raise ValueError(
                                    f"计划 {plan_hash[:8]} 无时间戳（R5）")
                            from datetime import datetime as _dt
                            try:
                                from vinf.timeutil import to_cn
                                pt = to_cn(_dt.fromisoformat(plan_ts))
                            except (ValueError, TypeError):
                                raise ValueError(
                                    f"计划 {plan_hash[:8]} 的时间戳 {plan_ts!r} "
                                    f"无法解析（R5）")
                            # 截止按 date（成交日）算，不按 _now
                            cutoff = _dt(int(date[:4]), int(date[4:6]), int(date[6:8]),
                                         9, 15, 0, tzinfo=_now.tzinfo)
                            if pt >= cutoff:
                                raise ValueError(
                                    f"计划 {plan_hash[:8]} 生成于 {pt:%m-%d %H:%M}，"
                                    f"晚于成交日 {date} 09:15（R5）")
                            break
                    except json.JSONDecodeError:
                        continue
            if not plan_found:
                raise ValueError(f"计划哈希 {plan_hash[:8]} 不存在（R5）")
        prev = self._last_hash(self.fill_file)
        payload = {
            "ts": _now.isoformat(),
            "date": date,
            "trades": trades,
            "nav": round(nav, 2) if nav is not None else None,
            "nav_status": nav_status or ("final" if nav is not None else "pending_close"),
            "n_positions": len(positions),
            "positions": [{"code": p.get("code", ""), "shares": p.get("shares", 0),
                           **{k: p[k] for k in ("valuation_price", "valuation_source") if k in p}}
                          for p in positions],
        }
        if executions is not None:
            payload["executions"] = executions
        if state is not None:
            payload["state"] = state
        h = self._make_hash(prev, payload)
        entry = {**payload, "prev": prev, "hash": h}
        with open(self.fill_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return h

    def verify_chain(self, which="plans"):
        """验证哈希链完整性。返回 (ok, break_at_line)。"""
        path = self.plan_file if which == "plans" else self.fill_file
        if not os.path.isfile(path):
            return True, 0
        prev = "genesis"
        for i, ln in enumerate(_text_lines(path), 1):
            try:
                entry = json.loads(ln.strip())
            except json.JSONDecodeError:
                return False, i
            if entry.get("prev") != prev:
                return False, i
            # 重算哈希
            payload = {k: v for k, v in entry.items() if k not in ("prev", "hash")}
            expected = self._make_hash(prev, payload)
            if entry.get("hash") != expected:
                return False, i
            prev = entry["hash"]
        return True, 0


def generate_plan(eng, score, date_t, K, pool):
    """用 Engine2 的 plan_day 生成次日计划（纯决策，不执行）。"""
    targets = eng.plan_day(score, date_t, K, pool)
    return targets


def simulate_fill(eng, targets, dec_t):
    """用 Engine2 的 fill_day 模拟次日成交。返回 (trades, nav, positions)。"""
    eng.fill_day(targets, dec_t)
    return eng.trades, eng.nav_at(dec_t + 1), eng.positions
