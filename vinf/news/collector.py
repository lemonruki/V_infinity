# -*- coding: utf-8 -*-
"""采集编排（TASK_405N1 S4）：一个采集器、四个时段（0830/1135/2100/0005，另 manual）。

- 抓取窗口 = 上次运行的 window_to 至今，再前移 30 分钟重叠；
- 单个来源失败不影响其他来源，失败写 runs.errors；
- 每条：id（sha256(source:dedup_key)）→ 同来源 INSERT OR IGNORE 去重 → 北京时间换算
  → session/trade_date → 分类/实体/重要度 → 入库；最后跨来源标题相似归 dup_group。

REVIEW_059 防挂起：
- faulthandler 每 120s 自动打印全部线程调用栈（挂起时留现场）；
- 每渠道 fetch 在 daemon 线程中执行、join(硬超时)——含 DNS 解析在内的任何阻塞都被
  该超时兜底；超时只记该渠道为 timeout，其余渠道继续；
- 整次运行 10 分钟看门狗：超时用独立连接写 runs.status='timeout' 后以非零码退出；
- 采集阶段（fetch 期间）不持有数据库写锁：runs 行落库即 commit，逐源 commit；
  connect_db 设 busy_timeout=5000。
"""
import faulthandler
import hashlib
import json
import os
import socket
import sqlite3
import threading
from datetime import datetime, timedelta

from .schema import connect_db, NEWS_DB_DEFAULT
from .sessions import to_beijing_detail, session_and_trade_date, TradeCalendar
from .classify import classify_all, extract_entities, importance_v1
from .dedup import assign_dup_groups


def item_id(source: str, dedup_key: str) -> str:
    return hashlib.sha256(f"{source}:{dedup_key}".encode("utf-8")).hexdigest()


def _fetch_one(src, win_from, win_to, timeout_s):
    """daemon 线程执行 src.fetch 并 join(timeout)。返回 (items, error)。
    超时线程不杀（Python 无法杀线程），进程退出时 daemon 线程随之结束。"""
    box = {}

    def _worker():
        try:
            box["items"] = src.fetch(win_from, win_to) or []
        except Exception as e:                          # noqa: BLE001 单源失败隔离
            box["error"] = e

    th = threading.Thread(target=_worker, daemon=True, name=f"fetch-{getattr(src, 'name', '?')}")
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        return None, TimeoutError(f"timeout({timeout_s:.0f}s)")
    return box.get("items", []), box.get("error")


class Collector:
    def __init__(self, db_path=NEWS_DB_DEFAULT, cal_con: sqlite3.Connection = None):
        self.db_path = db_path
        self.con = connect_db(db_path)
        self.cal = TradeCalendar(cal_con) if cal_con is not None else None

    def _last_window_to(self):
        r = self.con.execute(
            "SELECT window_to FROM runs WHERE ended_at IS NOT NULL "
            "ORDER BY started_at DESC LIMIT 1").fetchone()
        return datetime.fromisoformat(r[0]) if r and r[0] else None

    def _default_window(self, now=None):
        now = now or datetime.now()
        last = self._last_window_to()
        frm = (last or now - timedelta(hours=6)) - timedelta(minutes=30)  # 30 分钟重叠
        return frm, now

    def run(self, sources, slot="manual", window=None, now=None,
            ch_timeout_s=120.0, watchdog_s=600.0, _exit_hook=None):
        """执行一次采集。sources: list[BaseSource]（enabled=False 的跳过并记 disabled）。
        ch_timeout_s: 单渠道硬超时；watchdog_s: 整次运行看门狗（None=停用）；
        _exit_hook: 看门狗触发后的退出钩子（默认 os._exit(3)，测试可注入）。返回 run_id。"""
        started = now or datetime.now()
        win_from, win_to = window or self._default_window(started)
        run_id = hashlib.sha256(
            f"{slot}:{started.isoformat()}".encode()).hexdigest()[:16]
        socket.setdefaulttimeout(30)                    # 任何遗漏 timeout 的 socket 操作兜底
        faulthandler.dump_traceback_later(120, repeat=True)
        # 看门狗：独立连接写 status='timeout'（不依赖主连接，主线程可能卡在任意位置）
        wd_fired = threading.Event()

        def _watchdog():
            if wd_fired.is_set():
                return
            wd_fired.set()
            try:
                wc = sqlite3.connect(self.db_path, timeout=5.0)
                wc.execute("PRAGMA busy_timeout=5000")
                wc.execute("UPDATE runs SET status='timeout' WHERE run_id=?", (run_id,))
                wc.commit()
                wc.close()
            except Exception:                           # noqa: BLE001 看门狗尽力写
                pass
            finally:
                (_exit_hook or (lambda: os._exit(3)))()

        wd = threading.Timer(watchdog_s, _watchdog) if watchdog_s else None
        if wd:
            wd.daemon = True
            wd.start()
        def time_monotonic():
            import time as _t
            return _t.monotonic()

        # fetch 截止线：给看门狗留处理余量（大定时 60s、小定时按 10%），之后未开始的
        # 渠道记 skipped_deadline
        _margin = min(60.0, watchdog_s * 0.1) if watchdog_s else 0.0
        deadline = (time_monotonic() + watchdog_s - _margin) if watchdog_s else None

        try:
            from vinf.timeutil import to_cn as _to_cn   # SYSTEM_SPEC v1.7：+08:00
            self.con.execute(
                "INSERT INTO runs(run_id, slot, started_at, status, window_from, window_to) "
                "VALUES (?,?,?,?,?,?)",
                (run_id, slot, _to_cn(started).isoformat(timespec="seconds"), "running",
                 _to_cn(win_from).isoformat(timespec="seconds"),
                 _to_cn(win_to).isoformat(timespec="seconds")))
            self.con.commit()                           # 立即落库：看门狗/外部可查运行中状态
            n_by_source, errors, inserted = {}, [], []
            coverage = {}                               # 按来源覆盖率
            for src in sources:
                name = getattr(src, "name", "?")
                if not getattr(src, "enabled", True):
                    n_by_source[name] = 0
                    coverage[name] = {"disabled": True}
                    continue
                alloc = ch_timeout_s
                if deadline is not None:
                    remain = deadline - time_monotonic()
                    if remain <= _margin / 2:
                        errors.append({"source": name, "error": "skipped_deadline"})
                        n_by_source[name] = 0
                        coverage[name] = {"coverage": 0, "hit_page_limit": False}
                        continue
                    alloc = min(alloc, remain)
                items, err = _fetch_one(src, win_from, win_to, alloc)
                if err is not None:
                    errors.append({"source": name, "error":
                                   "timeout" if isinstance(err, TimeoutError) else repr(err)})
                    n_by_source[name] = 0
                    coverage[name] = {"coverage": 0, "hit_page_limit": False}
                    continue
                # 覆盖率：min((window_to − 最早发布时间)/窗口跨度, 1)
                if items:
                    try:
                        oldest_pt = min(
                            it.publish_time for it in items if it.publish_time)
                        oldest_dt = datetime.fromisoformat(oldest_pt)
                        span_min = (win_to - win_from).total_seconds() / 60
                        covered_min = (win_to - oldest_dt.replace(tzinfo=None)).total_seconds() / 60
                        cov = max(0.0, min(covered_min / max(span_min, 1), 1.0))
                    except (ValueError, TypeError):
                        cov = 0.0
                    pf = int(getattr(src, "_pages_fetched", 0) or 0)
                    from .channels import MAX_PAGES
                    hit_limit = pf >= MAX_PAGES
                else:
                    cov = 0.0
                    hit_limit = False
                coverage[name] = {"coverage": round(cov, 3), "hit_page_limit": hit_limit}
                n = 0
                for it in items:
                    if not it.title:
                        continue
                    iid = item_id(it.source, it.dedup_key())
                    if self.con.execute("SELECT 1 FROM items WHERE id=?", (iid,)).fetchone():
                        continue                        # 同来源按原始 id 去重
                    bj, tstat = to_beijing_detail(it.publish_time, it.publish_tz or None)
                    no_pt = 1 if tstat == "missing" else 0
                    tpe = 1 if tstat == "parse_error" else 0  # 解析失败独立标记
                    sess, td = (None, None)
                    if bj and self.cal is not None:
                        sess, td = session_and_trade_date(bj, self.cal)
                    region, l1, l2, hits = classify_all(
                        {"title": it.title, "summary": it.summary, "channel": it.channel},
                        source_region=getattr(src, "region", None))
                    ents = extract_entities({"title": it.title, "summary": it.summary})
                    imp = importance_v1({"title": it.title, "summary": it.summary},
                                        source_weight=getattr(src, "source_weight", 2))
                    self.con.execute(
                        "INSERT OR IGNORE INTO items(id,source,channel,url,title,summary,content,"
                        "publish_time,publish_tz,publish_time_bj,no_publish_time,time_parse_error,"
                        "collect_time,lang,region,cat_l1,cat_l2,cats_all,entities,importance,"
                        "dup_group,session,trade_date,raw,run_id) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (iid, it.source, it.channel, it.url, it.title, it.summary, it.content,
                         it.publish_time, it.publish_tz,
                         bj.isoformat(timespec="seconds") if bj else None,
                         no_pt, tpe,
                         started.isoformat(timespec="seconds"), it.lang,
                         region, l1, l2, json.dumps(hits, ensure_ascii=False),
                         json.dumps(ents, ensure_ascii=False), imp,
                         None, sess, td, json.dumps(it.raw, ensure_ascii=False), run_id))
                    inserted.append({"id": iid, "title": it.title, "source": it.source,
                                      "cd": started.strftime("%Y-%m-%d")})   # 归组用收集日桶
                    n += 1
                n_by_source[name] = n
                self.con.commit()                       # 逐源提交：fetch 期间不持写锁
            # 跨来源归组：新条目 + 近 24h 已入库条目一起，组号=连通分量最小 id
            cutoff = (started - timedelta(hours=24)).isoformat(timespec="seconds")
            pool = [{"id": r["id"], "title": r["title"], "cd": r["cd"] or ""}
                    for r in self.con.execute(
                        "SELECT id, title, substr(collect_time,1,10) AS cd FROM items "
                        "WHERE collect_time>=?", (cutoff,))]
            pool += inserted
            # REVIEW_072 〇：dedup 池上限（O(n²) 的 difflib 在大池上会卡死——
            # 2026-10-07 15:30 起 8 小时停摆的根因）。保留最新的 400 条，
            # 超出部分跳过归组（下次运行时新池内自然归组）。
            DEDUP_POOL_CAP = 400
            overflow = 0
            if len(pool) > DEDUP_POOL_CAP:
                overflow = len(pool) - DEDUP_POOL_CAP
                pool = pool[-DEDUP_POOL_CAP:]
            if pool:
                grp = assign_dup_groups(pool, day_key=lambda r: r["cd"])
                for r_ in pool:                         # 全池更新（新条目入旧组时，旧行组号同步）
                    self.con.execute("UPDATE items SET dup_group=? WHERE id=?",
                                     (grp[r_["id"]], r_["id"]))
            if overflow:
                print(f"[dedup] 池超限：{overflow} 条跳过归组（上限{DEDUP_POOL_CAP}）",
                      flush=True)
            ended = datetime.now()
            # status='timeout' 为看门狗终态标记，正常收尾不得覆盖
            self.con.execute(
                "UPDATE runs SET ended_at=?, "
                "status=CASE WHEN status='timeout' THEN 'timeout' ELSE 'ok' END, "
                "n_by_source=?, errors=?, coverage=? WHERE run_id=?",
                (ended.isoformat(timespec="seconds"),
                 json.dumps(n_by_source, ensure_ascii=False),
                 json.dumps(errors, ensure_ascii=False),
                 json.dumps(coverage, ensure_ascii=False), run_id))
            self.con.commit()
            return run_id
        finally:
            if wd:
                wd.cancel()
            faulthandler.cancel_dump_traceback_later()


def run_slot(slot, sources, db_path=NEWS_DB_DEFAULT, cal_con=None, now=None, window=None,
             ch_timeout_s=120.0, watchdog_s=600.0):
    """便捷入口：slot ∈ 0830/1135/2100/0005/manual。window=(from,to) 可显式覆盖。"""
    c = Collector(db_path=db_path, cal_con=cal_con)
    try:
        return c.run(sources, slot=slot, now=now, window=window,
                     ch_timeout_s=ch_timeout_s, watchdog_s=watchdog_s)
    finally:
        c.con.close()                                   # 一次性入口：用完即关

