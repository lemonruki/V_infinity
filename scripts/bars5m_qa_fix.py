# -*- coding: utf-8 -*-
"""bars5m_qa: REVIEW_122 修复——在 pull_1650 之后重跑 5 分钟线 QA.

根因: job_bars5m_collect 的 synthesize 在 pull_1650(16:50) 之前执行,
daily 表中当日数据尚未入库 → qa_vs_daily 查到 0 行 → n_cmp=0 每天失败.

修复: 新增独立任务 bars5m_qa, 注册在 pull_1650 完成后(约 17:05),
只重跑 QA 比对(不做采集/合成), 使用已有的 parquet 文件.

dry-run: --dry-run 模式只打印比对结果, 不写状态/不告警.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT_DIR = os.path.join(REPO, "out", "bars5m")

def _qa_body():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYYMMDD, 缺省今天")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--evidence-run-id", help="parent observation identity")
    a = ap.parse_args()

    import pandas as pd
    from datetime import datetime
    day = a.date or datetime.now().strftime("%Y%m%d")
    _qa_begin(day, a.dry_run, a.evidence_run_id)

    parquet = os.path.join(OUT_DIR, f"year={day[:4]}", f"bars5m_{day}.parquet")
    if not os.path.exists(parquet):
        # 修复(事故#12): 非交易日无 parquet 是正常情况, 返回 0 让计划任务显示成功;
        # 交易日缺 parquet 仍返回 2(真实失败信号)。交易日历与 ops/runner._is_trade_day 同源。
        try:
            from vinf.data.core import connect_ro
            from vinf.news.sessions import TradeCalendar
            con = connect_ro()
            try:
                cal = TradeCalendar(con)
                is_td = day in cal.days
            finally:
                con.close()
        except Exception as e:
            print(f"[bars5m_qa] 交易日历查询失败 {e!r}, 按交易日处理(返回2)")
            is_td = True
        if is_td:
            print(f"[bars5m_qa] {parquet} 不存在(交易日), 退出")
            return 2
        print(f"[bars5m_qa] {parquet} 不存在(非交易日 {day}), 正常跳过, 退出 0")
        return 0

    df = pd.read_parquet(parquet)
    print(f"[bars5m_qa] parquet: {len(df)}行 {df.code.nunique()}只")

    from vinf.data.bars5m import qa_vs_daily
    from vinf.data.core import connect_ro
    con = connect_ro()
    try:
        qa = qa_vs_daily(df, con, day)
    finally:
        con.close()
    _qa_observe(qa)

    print(f"[bars5m_qa] n_cmp={qa['n_cmp']} coverage={qa['coverage_pct']:.1f}% pass={qa['pass']}")
    if not a.dry_run:
        print(f"[bars5m_qa] 原始QA观察待保存（observed_data_only）")
    else:
        print(f"[bars5m_qa] dry-run, 不写状态")
    if qa.get("qa_status") == "not_executed":
        print("[bars5m_qa] 质检未执行: " + str(qa.get("qa_reason")))
        return 2
    return 0 if qa['pass'] else 4


_QA_CONTEXT = None

def _qa_begin(day, dry_run, requested_run_id=None):
    from datetime import datetime, timezone
    import uuid
    if (not isinstance(day, str) or len(day) != 8 or not day.isascii() or not day.isdigit()):
        raise ValueError("explicit_yyyymmdd_required")
    datetime.strptime(day, "%Y%m%d")
    if requested_run_id is not None and (not isinstance(requested_run_id, str) or len(requested_run_id) != 32 or any(c not in "0123456789abcdef" for c in requested_run_id)):
        raise ValueError("parent_run_id_must_be_32_lowercase_hex")
    global _QA_CONTEXT
    _QA_CONTEXT = {"version": 1, "day": day, "dry_run": bool(dry_run),
        "run_id": requested_run_id or uuid.uuid4().hex, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "qa": None, "observation_state": "started", "exception_type": None,
        "coverage_scope": "observed_data_only", "expected_universe_checked": False,
        "research_data_accepted": False, "production_deployment_attested": False}

def _qa_observe(qa):
    # Preserve raw return values; do not infer all-market QA from this record.
    if not isinstance(qa, dict) or qa.get("date") != _QA_CONTEXT["day"]:
        raise ValueError("qa_date_or_shape_mismatch")
    copied = json.loads(json.dumps(qa, allow_nan=False, ensure_ascii=False))
    _QA_CONTEXT["qa"] = copied
    _QA_CONTEXT["observation_state"] = "qa_returned"

def _qa_persist(code, error=None):
    from datetime import datetime, timezone
    if _QA_CONTEXT is None or _QA_CONTEXT["dry_run"]:
        return
    record = dict(_QA_CONTEXT)
    record.update(ended_at_utc=datetime.now(timezone.utc).isoformat(), body_exit_code=code,
                  process_exit_code=None, process_exit_attested=False,
                  exception_type=None if error is None else type(error).__name__)
    if error is not None:
        record["observation_state"] = "exception"
    elif record["qa"] is None:
        record["observation_state"] = "calendar_skip" if code == 0 else "missing_input"
    raw = (json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(raw) > 65536:
        raise ValueError("qa_observation_size_exceeded")
    directory = os.path.join(OUT_DIR, "qa_evidence")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, record["day"] + "_" + record["run_id"] + ".json")
    # Exclusive creation: partial/previous files are retained, never overwritten.
    with open(path, "xb") as stream:
        if stream.write(raw) != len(raw):
            raise OSError("incomplete_qa_observation_write")
        stream.flush()
        os.fsync(stream.fileno())
    print("[bars5m_qa] observation_saved=" + path)

def main():
    global _QA_CONTEXT
    _QA_CONTEXT = None
    try:
        code = _qa_body()
    except BaseException as error:
        code = int(error.code or 0) if isinstance(error, SystemExit) else 130 if isinstance(error, KeyboardInterrupt) else 1
        try:
            _qa_persist(code, error)
        except Exception as persistence_error:
            print("[bars5m_qa] observation_not_saved=" + type(persistence_error).__name__, file=sys.stderr)
        raise
    try:
        _qa_persist(code)
    except Exception as error:
        print("[bars5m_qa] observation_not_saved=" + type(error).__name__, file=sys.stderr)
        return 7  # Evidence failure cannot turn a task green.
    return code



def _capture107():
    import contextlib
    from datetime import datetime, timezone
    from hashlib import sha256
    import json
    from pathlib import Path
    import stat
    import traceback
    import uuid
    parent = Path('D:\\stockdb\\ops\\status\\bars5m_qa_capture107')
    for candidate in (parent, *parent.parents):
        if candidate.exists() and candidate.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise RuntimeError('capture_root_reparse')
    parent.mkdir(parents=True, exist_ok=True)
    run = parent / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex)
    run.mkdir()
    def record(name, value):
        with (run / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    record('invocation.json', dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
        entry=str(Path(__file__).resolve()), entry_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        capture_only=True, task_schedule_changed=False, automatic_retry=False))
    code = 1
    reason = 'exception'
    with (run / 'stdout.log').open('x', encoding='utf-8') as normal, (run / 'stderr.log').open('x', encoding='utf-8') as error:
        try:
            with contextlib.redirect_stdout(normal), contextlib.redirect_stderr(error):
                try:
                    returned = main()
                    code = returned if type(returned) is int else 0 if returned is None else 1
                    reason = 'returned'
                except SystemExit as exit_:
                    code = exit_.code if type(exit_.code) is int else (0 if exit_.code is None else 1)
                    reason = 'system_exit'
                    raise
                except BaseException:
                    traceback.print_exc(file=error)
                    raise
        finally:
            for stream in (normal, error):
                stream.flush()
                os.fsync(stream.fileno())
            streams = {}
            for name in ('stdout.log', 'stderr.log'):
                content = (run / name).read_bytes()
                streams[name] = dict(bytes=len(content), sha256=sha256(content).hexdigest())
            record('completion.json', dict(ended_at_utc=datetime.now(timezone.utc).isoformat(),
                exit_code=code, reason=reason, streams=streams,
                raw_streams_saved=True, data_or_strategy_correctness_accepted=False))
    return code

if __name__ == "__main__":
    sys.exit(_capture107())

