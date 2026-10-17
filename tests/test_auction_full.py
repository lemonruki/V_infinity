# -*- coding: utf-8 -*-
"""auction_full（09:26 全市场竞价采集，ZCODE_BRIEF_AUCTION926）离线测试：
字段解析、北交所排除、持仓并入、时间窗守卫、自检阈值、涨跌停对照/推算、
spot_check 补核流、原子落盘。全部离线（伪造新浪 hq 响应，不打真请求）。"""
import csv as csvmod
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.ops import jobs
from vinf.ops.jobs import (_parse_sina_hq, _limit_est, _limit_pct, _CURRENT_NAME,
                           _auction_symbol, job_auction_full, _auction_universe)

CN_TZ = datetime.now().astimezone().tzinfo        # 仅构造 aware 用

pytestmark = pytest.mark.needs_db   # CLOUD_REPO_FIX 三.4：无本机库时跳过


def _at(hh, mm, ss=0):
    return datetime(2026, 10, 8, hh, mm, ss, tzinfo=CN_TZ)


def _hq_line(bare, name="X股", open_=10.0, prev=9.9, price=10.0, high=10.1, low=9.8,
             bid=9.99, ask=10.01, vol=12300, amt=123000.0, bid1_vol=100, ask1_vol=200):
    f = [name, f"{open_:.3f}", f"{prev:.3f}", f"{price:.3f}", f"{high:.3f}", f"{low:.3f}",
         f"{bid:.3f}", f"{ask:.3f}", str(vol), f"{amt:.2f}", str(bid1_vol)]
    f += ["0.000"] * 9                       # 位次 11..19（买二~买五量价）
    f += [str(ask1_vol)]                     # 位次 20 卖一量
    f += ["0.000"] * 9                       # 卖二~卖五量价
    f += ["2026-10-08", "09:26:01", "00"]    # 位次 30 日期 31 时间 32 状态
    return f'var hq_str_{_auction_symbol(bare)}="{",".join(f)}";'


# ---------- 字段解析 ----------

def test_parse_sina_hq_fields():
    q = _parse_sina_hq(_hq_line("600000", name="浦发银行"))
    assert set(q) == {"600000"}
    r = q["600000"]
    assert r["name"] == "浦发银行"
    assert (r["open"], r["prev_close"], r["price"]) == (10.0, 9.9, 10.0)
    assert (r["bid1_px"], r["ask1_px"]) == (9.99, 10.01)
    assert (r["vol"], r["amt"]) == (12300.0, 123000.0)
    assert (r["bid1_vol"], r["ask1_vol"]) == (100.0, 200.0)   # 位次 10 / 20


def test_parse_skips_malformed_lines():
    txt = "\n".join(["garbage", _hq_line("000001")[:40], _hq_line("000002")])
    assert set(_parse_sina_hq(txt)) == {"000002"}


def test_symbol_prefix():
    assert _auction_symbol("600000") == "sh600000"
    assert _auction_symbol("688001") == "sh688001"
    assert _auction_symbol("000001") == "sz000001"
    assert _auction_symbol("300001") == "sz300001"


# ---------- 涨跌停（era 比例表 + 兜底推算） ----------

def test_limit_pct_era_table():
    _CURRENT_NAME.update({"600001": "ST某某", "600002": "正常股"})
    assert _limit_pct("600002", "20261008") == 0.10        # 主板
    assert _limit_pct("600001", "20261008") == 0.05        # 主板 ST（era 表内 ST 规则）
    assert _limit_pct("300001", "20261008") == 0.20        # 创业板（2020-08-24 后）
    assert _limit_pct("300001", "20190601") == 0.10        # 创业板（改革前）
    assert _limit_pct("688001", "20190901") == 0.20        # 科创板
    assert _limit_pct("600002", "20160101") == 0.10
    _CURRENT_NAME.clear()


def test_limit_est_fallback():
    _CURRENT_NAME.update({"600001": "ST某某"})
    assert _limit_est("600001", 10.0, "20261008") == (10.5, 9.5, "est:5%")
    assert _limit_est("600000", 10.0, "20261008") == (11.0, 9.0, "est:10%")
    assert _limit_est("300001", 10.0, "20261008") == (12.0, 8.0, "est:20%")
    assert _limit_est("300001", 10.0, "20190601") == (11.0, 9.0, "est:10%")
    assert _limit_est("600000", 0.0, "20261008")[2] == "est:no_prev_close"
    _CURRENT_NAME.clear()


# ---------- 股票清单：北交所排除 + 持仓并入 ----------

def test_universe_excludes_bj_and_merges_holdings(tmp_path, monkeypatch):
    db = tmp_path / "sb.db"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE stock_basic_L(ts_code TEXT)")
    con.executemany("INSERT INTO stock_basic_L VALUES(?)",
                    [("600000.SH",), ("000001.SZ",), ("300001.SZ",), ("688001.SH",),
                     ("920001.BJ",), ("830001.BJ",), ("430001.BJ",)])
    con.commit()
    con.close()
    import vinf.data.core as core
    monkeypatch.setattr(core, "connect_ro",
                        lambda: sqlite3.connect(f"file:{db}?mode=ro", uri=True))
    hcsv = tmp_path / "holdings.csv"
    hcsv.write_text("code,name,cost,shares,buy_date\n600999,某股,10.0,1000,\n600000,浦发,9.0,2000,\n"
                    "bad,坏行,1,1,\n", encoding="utf-8")
    monkeypatch.setattr(jobs, "HOLDINGS_USER_CSV", str(hcsv))
    codes, holdings = _auction_universe()
    assert "920001" not in codes and "830001" not in codes and "430001" not in codes
    assert codes == ["000001", "300001", "600000", "600999", "688001"]   # 持仓 600999 并入
    assert holdings == {"600999", "600000"}


# ---------- 采集主流程 ----------

def _fake_get_factory(quotes_by_code, requested):
    def fake_get(url, timeout=15, headers=None):
        syms = url.split("list=")[1].split(",")
        assert len(syms) <= 800, "每批不得超过 800 只"
        lines = []
        for s in syms:
            requested.append(s)
            lines.append(_hq_line(s[2:], **quotes_by_code.get(s[2:], {})))
        return "\n".join(lines).encode("gbk")
    return fake_get


def _setup(monkeypatch, tmp_path, universe, quotes_by_code, now, stk_limit=None,
           holdings_csv="code,name\n"):
    import vinf.netthrottle as nt
    requested = []
    monkeypatch.setattr(nt, "get", _fake_get_factory(quotes_by_code, requested))
    monkeypatch.setattr(jobs, "_auction_universe",
                        lambda: (sorted(universe), set()))
    monkeypatch.setattr(jobs, "_stk_limit_day",
                        lambda today: (stk_limit or {}, "relay"))
    outdir = tmp_path / "auction_snapshot"
    monkeypatch.setattr(jobs, "AUCTION_FULL_DIR", str(outdir))
    hcsv = tmp_path / "h.csv"
    hcsv.write_text(holdings_csv, encoding="utf-8")
    monkeypatch.setattr(jobs, "HOLDINGS_USER_CSV", str(hcsv))
    monkeypatch.setattr(jobs, "now_cn", lambda: now)
    return outdir, requested


def test_full_run_csv_and_selfchecks_ok(monkeypatch, tmp_path):
    """4600 行、零价率 0 → row_count/zero_px_rate 均达标；CSV 原子落盘。"""
    uni = [f"60{i:04d}" for i in range(4600)]
    outdir, requested = _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    jobs._CURRENT_NAME.clear()
    res = job_auction_full({})
    by = {s["name"]: s for s in res["steps"]}
    assert by["row_count"]["ok"] and by["row_count"]["rows"] == 4600
    assert by["zero_px_rate"]["ok"] and by["zero_px_rate"]["rate"] == 0.0
    assert by["spot_check_pending"]["ok"] and len(by["spot_check_pending"]["codes"]) == 5
    csvs = list(outdir.glob("auction_full_20261008_0926.csv"))
    assert len(csvs) == 1 and not list(outdir.glob("*.tmp"))    # 临时文件已改名
    with open(csvs[0], encoding="utf-8") as _fh:
        rows = list(csvmod.reader(_fh))
    assert rows[0][:5] == ["code", "name", "prev_close", "auction_px", "auction_vol"]
    assert len(rows) == 4601
    r1 = dict(zip(rows[0], rows[1]))
    assert float(r1["prev_close"]) == 9.9 and float(r1["auction_px"]) == 10.0
    assert int(r1["auction_vol"]) == 12300
    assert r1["limit_src"].startswith("est:")            # 当日 stk_limit 无行 → 推算并标明
    with open(outdir / "auction_full_20261008_recheck.json", encoding="utf-8") as _fh:
        rc = json.load(_fh)
    assert rc["status"] == "pending" and len(rc["samples"]) == 5
    assert all(s["auction_px"] > 0 for s in rc["samples"])   # 抽样自有竞价成交的股票
    assert len(requested) == 4600


def test_row_count_below_threshold_fails(monkeypatch, tmp_path):
    uni = [f"60{i:04d}" for i in range(4400)]
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    by = {s["name"]: s for s in job_auction_full({})["steps"]}
    assert by["row_count"]["ok"] is False


def test_zero_px_rate_fails_when_high(monkeypatch, tmp_path):
    """非停牌但撮合价为 0 的比例 10% → 超阈值判失败。"""
    uni = [f"60{i:04d}" for i in range(4600)]
    q = {c: dict(price=0.0, open_=0.0, high=0.0, low=0.0, vol=1, amt=1.0)
         for c in uni[:460]}
    _setup(monkeypatch, tmp_path, uni, q, _at(9, 26))
    by = {s["name"]: s for s in job_auction_full({})["steps"]}
    assert by["row_count"]["ok"]
    assert by["zero_px_rate"]["ok"] is False and by["zero_px_rate"]["rate"] == 0.1


def test_suspended_excluded_from_zero_rate(monkeypatch, tmp_path):
    """全 0（含成交量）视为停牌，剔除后不计零价率。"""
    uni = [f"60{i:04d}" for i in range(4600)]
    q = {c: dict(open_=0.0, price=0.0, high=0.0, low=0.0, vol=0, amt=0.0,
                 bid=0.0, ask=0.0, bid1_vol=0, ask1_vol=0)
         for c in uni[:460]}
    outdir, _ = _setup(monkeypatch, tmp_path, uni, q, _at(9, 26))
    by = {s["name"]: s for s in job_auction_full({})["steps"]}
    assert by["zero_px_rate"]["ok"] and by["zero_px_rate"]["n_suspended"] == 460
    with open(outdir / "auction_full_20261008_0926.csv",
                                   encoding="utf-8") as _fh:
        rows = list(csvmod.reader(_fh))
    susp = [r for r in rows[1:] if r[15] == "1"]
    assert len(susp) == 460 and all(r[3] == "0.0" for r in susp)


def test_limit_from_stk_limit_and_at_limit_flags(monkeypatch, tmp_path):
    uni = ["600000", "000001", "300001"]
    q = {"600000": dict(prev=10.0, price=11.0, vol=5000, amt=55000.0),   # 推算涨停
         "000001": dict(prev=20.0, price=18.0, vol=5000, amt=90000.0),   # stk_limit 跌停
         "300001": dict(prev=10.0, price=12.0, vol=5000, amt=60000.0)}
    stk = {"000001": (22.0, 18.0), "300001": (13.0, 9.0)}
    outdir, _ = _setup(monkeypatch, tmp_path, uni, q, _at(9, 26), stk_limit=stk)
    job_auction_full({})
    with open(outdir / "auction_full_20261008_0926.csv", encoding="utf-8") as _fh:
        rows = {r[0]: r for r in csvmod.reader(
            _fh) if r[0] != "code"}
    assert rows["600000"][11] == "0"                        # at_limit_down idx11
    assert rows["600000"][10] == "1" and rows["600000"][14] == "est:10%"
    assert rows["000001"][11] == "1" and rows["000001"][14] == "stk_limit:relay"
    assert rows["000001"][10] == "0"
    assert rows["300001"][10] == "0" and rows["300001"][14] == "stk_limit:relay"


def test_holdings_marked_in_csv(monkeypatch, tmp_path):
    uni = ["600000"]
    outdir, _ = _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26),
                       holdings_csv="code,name\n600000,浦发\n600999,某股\n")
    monkeypatch.setattr(jobs, "_auction_universe",
                        lambda: (["600000"], {"600000"}))
    job_auction_full({})
    with open(outdir / "auction_full_20261008_0926.csv",
                                   encoding="utf-8") as _fh:
        rows = list(csvmod.reader(_fh))
    assert rows[1][16] == "1"                               # is_holding 列


def test_fetch_failure_fails_step(monkeypatch, tmp_path):
    import vinf.netthrottle as nt

    def boom(url, timeout=15, headers=None):
        raise ConnectionResetError("refused")
    uni = [f"60{i:04d}" for i in range(4600)]
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    monkeypatch.setattr(nt, "get", boom)
    by = {s["name"]: s for s in job_auction_full({})["steps"]}
    assert by["fetch_batch_0"]["ok"] is False


# ---------- 时间窗守卫与 spot_check 补核 ----------

def test_window_guard_skips_before_092530(monkeypatch, tmp_path):
    import vinf.netthrottle as nt
    called = []

    def no_http(url, **kw):
        called.append(url)
        raise AssertionError("不应发请求")
    uni = [f"60{i:04d}" for i in range(4600)]
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 20))
    monkeypatch.setattr(nt, "get", no_http)
    res = job_auction_full({})
    assert res["steps"][0]["name"] == "window" and res["steps"][0]["ok"]
    assert called == []


def test_spot_check_recheck_ok_and_fail(monkeypatch, tmp_path):
    uni = [f"60{i:04d}" for i in range(10)]
    outdir, _ = _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    job_auction_full({})
    rc_path = outdir / "auction_full_20261008_recheck.json"
    with open(rc_path, encoding="utf-8") as _fh:
        sampled = [s["code"] for s in json.load(_fh)["samples"]]
    assert len(sampled) == 5

    # 09:32 重跑：开盘价与撮合价一致 → done
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 32))
    res = job_auction_full({})
    assert res["steps"][0]["name"] == "spot_check" and res["steps"][0]["ok"]
    with open(rc_path, encoding="utf-8") as _fh:
        rc = json.load(_fh)
    assert rc["status"] == "done" and all(r["match"] for r in rc["result"])

    # 重造 pending，开盘价不一致 → failed
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    job_auction_full({})
    bad = {c: dict(open_=9.99) for c in sampled}
    _setup(monkeypatch, tmp_path, uni, bad, _at(9, 33))
    res = job_auction_full({})
    assert res["steps"][0]["ok"] is False
    assert json.loads(Path(rc_path).read_text(encoding="utf-8"))["status"] == "failed"


def test_recheck_not_before_0931(monkeypatch, tmp_path):
    uni = [f"60{i:04d}" for i in range(10)]
    outdir, _ = _setup(monkeypatch, tmp_path, uni, {}, _at(9, 26))
    job_auction_full({})
    _setup(monkeypatch, tmp_path, uni, {}, _at(9, 29, 45))   # 窗口外但 <09:31
    res = job_auction_full({})
    assert res["steps"][0]["name"] == "window"               # 仍按窗口跳过
    with open(outdir / "auction_full_20261008_recheck.json",
                        encoding="utf-8") as _fh:
        rc = json.load(_fh)
    assert rc["status"] == "pending"                         # 补核未提前触发


# ---------- health_check 漏跑检测（SCHED_REVIEW 三.3） ----------

def test_ops_due_checks_missed_and_ran(tmp_path, monkeypatch):
    from datetime import datetime as _dt
    from vinf.ops.jobs import _ops_due_checks
    monkeypatch.setattr(jobs, "OLD_OPS_STATUS", str(tmp_path))
    now = _dt(2026, 10, 8, 15, 30, tzinfo=CN_TZ)
    # 无任何状态文件：到点的（09:30 的两个竞价、15:25 的 sector）漏跑；
    # holdings(15:35)/evening(22:47) 未到点不查
    steps = {s["name"]: s for s in _ops_due_checks(now)}
    assert steps["opsrun_auction_full"]["ok"] is False
    assert steps["opsrun_sector_snapshot"]["ok"] is False
    assert "opsrun_holdings_snapshot" not in steps
    # auction_full 今天已跑（exit 2 也算"跑了"）
    d = tmp_path / "auction_full"
    d.mkdir()
    (d / "latest.json").write_text(
        json.dumps({"started_at": "2026-10-08T09:26:01+08:00", "exit_code": 0}),
        encoding="utf-8")
    steps = {s["name"]: s for s in _ops_due_checks(now)}
    assert steps["opsrun_auction_full"]["ok"] is True
    # 昨天的状态文件不算今天跑过
    (d / "latest.json").write_text(
        json.dumps({"started_at": "2026-10-07T09:26:01+08:00", "exit_code": 0}),
        encoding="utf-8")
    steps = {s["name"]: s for s in _ops_due_checks(now)}
    assert steps["opsrun_auction_full"]["ok"] is False


# ---------- P0：scores_from_grid 整数 index 守卫（REVIEW_076） ----------

def test_scores_grid_integer_index_errors():
    import pandas as pd, numpy as np
    from vinf.strategies.a1016_port import scores_from_grid, FACTORS7
    fr = pd.DataFrame(np.random.rand(400, 7), columns=FACTORS7)
    fr.index = range(400)
    with pytest.raises(ValueError):
        scores_from_grid(fr)                      # 默认必须报错
    s2 = scores_from_grid(fr, legacy_isbj_rowindex=True)
    assert s2 is not None and len(s2) < 400       # 旧行为：剔除行号 4/8/92 开头
    fr.index = [str(300000 + i) for i in range(400)]
    s3 = scores_from_grid(fr)
    assert s3 is not None and len(s3) == 400      # 代码 index：全保留
