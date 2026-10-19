# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest


# ---------- CLOUD_REPO_FIX §三.4：needs_db 标记（无本机数据库时跳过，不失败） ----------
RELAY_DB = r"D:\stockdb\tushare_relay.db"


# ---------- 补充十二第 3 条：只测本仓库的代码 ----------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _origin_guard  # noqa: E402
import _registry_guard  # noqa: E402


def _check_origin(when):
    bad = _origin_guard.foreign_modules(sys.modules)
    if bad:
        pytest.exit(f"[{when}] " + _origin_guard.message(bad), returncode=3)


# ---------- R-20261018-01 第 4 条（补充十三）：测试不读写真实的 unseal_registry.json ----------
def _check_registry(when):
    bad = _registry_guard.check()
    if bad:
        pytest.exit(f"[{when}] " + _registry_guard.message(bad), returncode=3)


def pytest_sessionstart(session):
    _check_origin("会话开始")
    _registry_guard.install()                   # 注册表、日志、试验登记指向临时目录，并拦截写真实目录


def pytest_sessionfinish(session, exitstatus):
    _registry_guard.uninstall()


def pytest_collection_finish(session):
    _check_origin("收集完成")                     # 测试文件顶层的导入


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    yield                                         # 夹具（monkeypatch）拆完以后再查
    _check_origin(f"测试 {item.nodeid} 之后")      # 测试函数体内的导入
    _check_registry(f"测试 {item.nodeid} 之后")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_db: 需要本机 tushare_relay.db；数据库不存在时自动跳过")
    config.addinivalue_line(
        "markers", "slow: 运行较慢的测试（可用 -m 'not slow' 排除）")


def _db_available():
    # VINF_TEST_ASSUME_NO_DB=1：本机有库也要演示云端跳过行为（CI/自检用）
    import os as _os
    if _os.environ.get("VINF_TEST_ASSUME_NO_DB") == "1":
        return False
    return os.path.exists(RELAY_DB)


def pytest_collection_modifyitems(config, items):
    if _db_available():
        return
    skip = pytest.mark.skip(reason=f"本机数据库不存在（{RELAY_DB}）——云端环境跳过")
    for item in items:
        if "needs_db" in item.keywords:
            item.add_marker(skip)


def _clear_relay_caches():
    """进程内按 relay 路径缓存的读取（lru_cache）——夹具前后都要清，
    否则合成数据会泄漏给后续用真实库的测试（或反过来）。"""
    from vinf.data import lastpull
    from vinf.news import classify
    for fn in (lastpull._open_days, classify._stock_names,
               classify._industry_map, classify._sw_l1_names):
        clear = getattr(fn, "cache_clear", None)    # 测试可能已把它 monkeypatch 成普通函数
        if clear:
            clear()


@pytest.fixture
def fake_relay(tmp_path, monkeypatch):
    """C0：临时 sqlite 冒充 D:/stockdb/tushare_relay.db（合成数据见 tests/fake_relay.py）。

    生产代码写死了 relay 路径；本夹具把指向它的 sqlite3.connect 重定向到
    tmp_path 下的合成库（保留 mode=ro 等 URI 参数），其余连接原样放行。
    云端与本机行为一致：用了本夹具的测试**不再读真实库**。返回合成库路径。"""
    import sqlite3
    import fake_relay as FR
    d = tmp_path / "fake_relay"
    d.mkdir(exist_ok=True)
    path = FR.build(str(d / FR.RELAY_NAME))
    real_connect = sqlite3.connect

    def _connect(database, *args, **kwargs):
        if FR.is_relay_target(database):
            database = FR.redirect(database, path)
        return real_connect(database, *args, **kwargs)

    _clear_relay_caches()
    monkeypatch.setattr(sqlite3, "connect", _connect)
    yield path
    _clear_relay_caches()


@pytest.fixture
def panel2():
    """两只股票共 10 根 bar 的小面板（手工可算）。"""
    ts = np.array(["A"] * 6 + ["B"] * 4)
    o = np.array([10.0, 10.2, 10.4, 10.3, 10.5, 10.6, 20.0, 20.1, 20.2, 20.3])
    h = np.array([10.5, 10.6, 10.8, 10.7, 10.9, 10.8, 20.5, 20.6, 20.4, 20.5])
    l = np.array([9.9, 10.0, 10.1, 10.2, 10.3, 10.4, 19.8, 19.9, 20.0, 20.1])
    c = np.array([10.2, 10.5, 10.6, 10.4, 10.8, 10.7, 20.2, 20.4, 20.3, 20.4])
    v = np.array([100.0, 200.0, 150.0, 300.0, 250.0, 180.0, 400.0, 350.0, 500.0, 450.0])
    from vinf_factors.ta.ops import BarPanel
    P = BarPanel(ts)
    return P, dict(open=o, high=h, low=l, close=c, vol=v,
                   amount=v * c)


@pytest.fixture(autouse=True)
def _isolate_ops_paths(tmp_path, monkeypatch):
    """REVIEW_073 0.1：所有测试的 ops 路径指向 tmp_path，不碰生产文件。
    notify 的 ALERTS_FILE 在导入时从环境变量取值——必须同时替换环境变量
    和模块属性，否则测试写入生产 ALERTS.md。"""
    tmp_ops = tmp_path / "ops"
    (tmp_ops / "status").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VINF_OPS_ROOT", str(tmp_ops))
    # job 函数里 os.environ.setdefault("VINF_NOTIFY","prod") 会跨测试残留，
    # 曾把后面的邮件闸门子进程测试污染成 prod——每个测试开始先清掉
    monkeypatch.delenv("VINF_NOTIFY", raising=False)
    # 子进程也必须继承（REVIEW_084 三.1）
    import os as _os
    _os.environ["VINF_OPS_ROOT"] = str(tmp_ops)
    monkeypatch.setenv("VINF_ALERTS", str(tmp_ops / "status" / "ALERTS.md"))
    import vinf.ops.notify as _notify
    monkeypatch.setattr(_notify, "ALERTS_FILE",
                        str(tmp_ops / "status" / "ALERTS.md"))
    monkeypatch.setattr(_notify, "NOTIFY_STATUS",
                        str(tmp_ops / "status" / "notify"))


@pytest.fixture(autouse=True)
def _block_real_email(monkeypatch):
    """REVIEW_072 三：拦截所有真实邮件发送。"""
    import vinf.ops.notify as _n
    monkeypatch.setattr(_n, "_send_email",
                        lambda *a, **kw: (False, "blocked_by_conftest"))


# ---------- REVIEW_084 三.3：会话级生产文件保护 ----------

@pytest.fixture(scope="session", autouse=True)
def _production_alerts_unchanged(request):
    """跑完整套测试后，生产 ALERTS.md 不能被测试修改。

    2026-10-10 修正：生产调度器与测试并跑时，调度任务（如 news_collect）
    会并发追加告警，size/mtime 必然变化（曾误报一次：新增行全是
    news_collect exit 4）。改为**逐行归属**：原有内容必须原封不动；
    新增行必须全部来自已知生产任务名，出现其他来源即测试写入 → 失败。"""
    import os
    ALERTS = r"D:\stockdb\ops\status\ALERTS.md"
    # jobs.py JobSpec 白名单（新增生产任务时同步维护）
    _PROD_JOBS = {
        "pull_1650", "pull_2040", "factor_1705", "factor_2100",
        "news_collect", "health_check", "holdings_snapshot",
        "notify_morning", "db_maintenance", "data_qc", "bars5m_collect",
        "bars5m_wd", "factor_store_update", "backup_daily",
        "notify_evening", "plan", "fill_am", "fill_pm", "close_report",
        "auction_snapshot", "auction_full", "sector_snapshot", "shadow",
    }

    def _lines():
        if not os.path.isfile(ALERTS):
            return []
        with open(ALERTS, encoding="utf-8") as f:
            return f.read().splitlines()

    before = _lines()
    yield
    after = _lines()
    assert after[:len(before)] == before, "生产 ALERTS.md 原有内容被改写！"
    bad = []
    for ln in after[len(before):]:
        parts = ln.split("\t")
        job = parts[1] if len(parts) >= 2 else "(no_job_field)"
        if job not in _PROD_JOBS:
            bad.append(ln)
    assert not bad, (
        f"生产 ALERTS.md 出现非生产任务的新增行（疑似测试写入）：{bad[:3]}")
