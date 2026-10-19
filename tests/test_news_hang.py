# -*- coding: utf-8 -*-
"""REVIEW_059 防挂起单元测试：渠道永不返回 / 看门狗 / 停用渠道 / cninfo 窗口参数。
全部离线（不发起网络请求）。"""
import json
import sqlite3
import threading
from datetime import datetime, timedelta

import pytest

from vinf.news.collector import Collector
from vinf.news.channels import CninfoSource, SecEdgarSource
from vinf.news.sources import BaseSource, RawItem

# C0：本模块写死读 D:/stockdb/tushare_relay.db 的路径一律走合成临时库（tests/fake_relay.py）
pytestmark = pytest.mark.usefixtures("fake_relay")


class _NeverReturnSource(BaseSource):
    """fetch 永不返回（模拟网络/DNS/解析挂起）。"""
    name = "never_return"

    def __init__(self):
        self._ev = threading.Event()

    def fetch(self, window_from, window_to):
        self._ev.wait(3600)
        return []


class _GoodSource(BaseSource):
    name = "good_src"

    def fetch(self, window_from, window_to):
        now = datetime.now().isoformat(timespec="seconds")
        return [RawItem(source="good_src", title="正常新闻一条", summary="s",
                        publish_time=now, publish_tz="+08:00", orig_id="g1")]


_OPEN_CONS = []   # _run 返回给测试继续用的连接，每个测试结束统一关闭


@pytest.fixture(autouse=True)
def _close_collector_cons():
    yield
    while _OPEN_CONS:
        _OPEN_CONS.pop().close()


def _run(tmp_path, sources, **kw):
    db = str(tmp_path / "news_test.db")
    c = Collector(db_path=db)
    _OPEN_CONS.append(c.con)
    rid = c.run(sources, slot="manual", now=kw.pop("now", datetime.now()), **kw)
    row = c.con.execute("SELECT * FROM runs WHERE run_id=?", (rid,)).fetchone()
    return rid, row, c.con


def test_channel_never_returns_times_out_and_others_continue(tmp_path):
    """永不返回的渠道：单渠道硬超时后记 timeout，好渠道正常入库，run 正常结束。"""
    rid, row, con = _run(tmp_path, [_GoodSource(), _NeverReturnSource()],
                         ch_timeout_s=0.5, watchdog_s=None)
    assert row["status"] == "ok" and row["ended_at"]
    errs = json.loads(row["errors"])
    assert any(e["source"] == "never_return" and "timeout" in e["error"] for e in errs)
    assert json.loads(row["n_by_source"])["good_src"] == 1
    assert json.loads(row["n_by_source"])["never_return"] == 0
    assert con.execute("SELECT COUNT(*) FROM items WHERE source='good_src'").fetchone()[0] == 1


def test_watchdog_marks_timeout_and_exits_nonzero(tmp_path):
    """整次运行超时：看门狗写 runs.status='timeout' 并调用退出钩子（生产为 os._exit(3)）。
    挂起位置选在 items 处理阶段（title 访问阻塞）——fetch 阶段已有单渠道硬超时兜底，
    看门狗防的是 fetch 之外的卡死。"""
    import time as _time

    class _StuckItem:
        source = "stuck_src"
        url, channel, summary, content = "", "", "", ""
        publish_time, publish_tz, lang, orig_id, raw = "", "", "zh", "s1", {}

        def __init__(self, delay):
            self._delay = delay
            self._stuck = True

        @property
        def title(self):
            if self._stuck:                             # 只在首次访问时卡住（后续访问放行）
                self._stuck = False
                _time.sleep(self._delay)                # 模拟处理阶段卡住
            return "卡住后恢复的标题"

        def dedup_key(self):
            return self.orig_id

    class _StuckTitleSource(BaseSource):
        name = "stuck_title"

        def fetch(self, window_from, window_to):
            return [_StuckItem(5.0)]

    fired = []
    db = str(tmp_path / "wd.db")

    def _target():                                      # Collector 必须与 run 同线程（SQLite 限制）
        c = Collector(db_path=db)
        c.run([_StuckTitleSource()], slot="manual", now=datetime.now(),
              ch_timeout_s=5.0, watchdog_s=2.0,
              _exit_hook=lambda: fired.append("exit"))
        c.con.close()

    t = threading.Thread(target=_target)
    t.start()
    t.join(timeout=15.0)
    assert not t.is_alive()
    assert fired == ["exit"]                            # 看门狗触发并调用退出钩子
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT status FROM runs ORDER BY started_at DESC").fetchone()
    assert row["status"] == "timeout"                   # 独立连接写入，且正常收尾不覆盖
    con.close()


def test_disabled_source_skipped(tmp_path):
    """enabled=False 的渠道（sec_edgar）跳过采集并记 disabled。"""
    rid, row, con = _run(tmp_path, [SecEdgarSource(), _GoodSource()],
                         ch_timeout_s=5.0, watchdog_s=None)
    assert json.loads(row["coverage"])["sec_edgar"] == {"disabled": True}
    assert json.loads(row["n_by_source"])["sec_edgar"] == 0
    errs = json.loads(row["errors"])
    assert not any(e["source"] == "sec_edgar" for e in errs)   # 停用不算错误
    assert row["status"] == "ok"


def test_cninfo_sedate_covers_whole_window(monkeypatch):
    """cninfo seDate 必须覆盖整个窗口（旧实现只查 window_to 单日属漏抓）。"""
    captured = {}

    def fake_query(page_num, se_date, column="szse"):
        captured["se"] = se_date
        captured["page"] = page_num
        captured.setdefault("columns", []).append(column)
        return {"announcements": []}

    monkeypatch.setattr(CninfoSource, "_query", staticmethod(fake_query))
    wf = datetime(2026, 9, 30, 15, 0, 0)
    wt = datetime(2026, 10, 6, 21, 0, 0)
    items = CninfoSource().fetch(wf, wt)
    assert items == []
    assert captured["se"] == "2026-09-30~2026-10-06"
    assert set(captured["columns"]) == {"szse", "sse"}   # 两市都要查（替代旧公告时间戳任务）


def test_no_db_write_lock_held_during_fetch(tmp_path):
    """fetch 期间主连接不得持有写锁：挂起渠道 join 中，外部连接应能立即写入。"""
    class _SlowThenGood(BaseSource):
        name = "slow_src"

        def fetch(self, window_from, window_to):
            # 模拟采集慢：外部在此期间尝试写库
            ext = sqlite3.connect(str(tmp_path / "news_test.db"), timeout=2.0)
            ext.execute("PRAGMA busy_timeout=2000")
            ext.execute("CREATE TABLE IF NOT EXISTS probe(x)")
            ext.execute("INSERT INTO probe VALUES (1)")   # 拿不到锁会抛 SQLITE_BUSY
            ext.commit()
            ext.close()
            return []

    rid, row, con = _run(tmp_path, [_SlowThenGood()], ch_timeout_s=10.0, watchdog_s=None)
    assert row["status"] == "ok"


def test_covers_window_handles_tz_suffix():
    """带时区后缀的 publish_time 必须换算后与 naive 窗口比较（REVIEW_059 根因：
    TypeError 被吞成 False → 每渠道翻满 30 页 → 去重爆炸）。"""
    from datetime import datetime, timezone, timedelta
    from vinf.news.channels import _covers_window
    from vinf.news.sources import RawItem

    wf = datetime(2026, 10, 7, 3, 0, 0)                       # naive 北京时间
    bj_old = RawItem(source="x", title="t",
                     publish_time="2026-10-07T01:00:00+08:00")   # 早于窗口 → 覆盖
    bj_new = RawItem(source="x", title="t",
                     publish_time="2026-10-07T05:00:00+08:00")   # 晚于窗口 → 未覆盖
    utc_old = RawItem(source="x", title="t",
                      publish_time="2026-10-06T17:00:00+00:00")  # =北京 07日01:00 → 覆盖
    naive_old = RawItem(source="x", title="t",
                        publish_time="2026-10-07 01:00:00")      # naive 旧格式 → 覆盖
    assert _covers_window([bj_old], wf) is True
    assert _covers_window([bj_new], wf) is False
    assert _covers_window([utc_old], wf) is True
    assert _covers_window([naive_old], wf) is True
    assert _covers_window([], wf) is False
