"""R81/R82 read-only retry, startup evidence and critical operational alerts.

No imports with production side effects. Paths and clocks injectable for isolation.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import wraps
import json
import os
from pathlib import Path
import re
import sqlite3
import time

CRITICAL = frozenset(('pull_1650', 'factor_store_update', 'fill_am', 'fill_pm', 'plan'))
REQUIRED_STARTS = ('fill_am', 'pull_1650', 'fill_pm', 'plan')
TZ = timezone(timedelta(hours=8))
_deadline = ContextVar('production_read_deadline', default=None)


def read_job_budget(seconds):
    """All retries within this job share a budget below the existing watchdog."""
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            token = _deadline.set(time.monotonic() + seconds)
            try:
                return fn(*args, **kwargs)
            finally:
                _deadline.reset(token)
        return run
    return decorate


def _db_timeout(error):
    # pandas may wrap sqlite errors; do not classify permission/format errors as retryable.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, TimeoutError):
            return True
        if isinstance(error, sqlite3.OperationalError) and any(
                word in str(error).lower() for word in ('locked', 'busy', 'interrupted', 'timeout')):
            return True
        error = error.__cause__ or error.__context__
    return False


def read_retry(read_fn, *, label, sleep=time.sleep, clock=time.monotonic, emit=print):
    """Only callers enclosing pure reads may use this function. Up to 2 retries."""
    for attempt in range(1, 4):
        limit = _deadline.get()
        if limit is not None and clock() >= limit:
            raise TimeoutError('shared_read_budget_exhausted:' + label)
        started = clock()
        try:
            value = read_fn()
        except Exception as error:
            emit(json.dumps(dict(event='db_read_attempt', label=label, attempt=attempt,
                                 elapsed_s=clock()-started, outcome='error',
                                 error_type=type(error).__name__, error=str(error)), ensure_ascii=False))
            if not _db_timeout(error) or attempt == 3:
                raise
            if limit is not None and limit - clock() < 90:
                raise TimeoutError('insufficient_budget_for_60s_retry:' + label) from error
            sleep(60)
        else:
            emit(json.dumps(dict(event='db_read_attempt', label=label, attempt=attempt,
                                 elapsed_s=clock()-started, outcome='ok')))
            return value


@contextmanager
def bounded_connection(con, query_seconds=30):
    """Progress deadline and busy timeout; always close an attempt's connection.

    Does not cancel or retry any writes. Intended only for mode=ro connections.
    Deadline covers every statement in this read-preparation attempt.
    """
    end = min(_deadline.get() or float('inf'), time.monotonic() + query_seconds)
    try:
        con.execute('PRAGMA query_only=ON')
        con.execute('PRAGMA busy_timeout=10000')
        con.set_progress_handler(lambda: int(time.monotonic() >= end), 1000)
        yield con
    finally:
        con.set_progress_handler(None, 0)
        con.close()


@contextmanager
def _alert_lock(path):
    """Short file lock shared by independent task processes; never take over stale locks."""
    path = Path(str(path) + '.lock')
    until = time.monotonic() + 5
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= until:
                raise TimeoutError('production_alert_lock_busy')
            time.sleep(.05)
    try:
        os.close(fd)
        yield
    finally:
        path.unlink()


def append_production_alert(root, job, timestamp, code, reason):
    """De-duplicate exactly (job, event timestamp), without dropping another run."""
    path = Path(root) / 'status' / 'ALERTS_PROD.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = str(timestamp)
    job = str(job)
    message = str(reason).replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    with _alert_lock(path):
        prior = path.read_text('utf-8').splitlines() if path.exists() else []
        if any(line.split('\t')[:2] == [stamp, job] for line in prior):
            return False
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(f'{stamp}\t{job}\t{code}\t{message}\n')
    print(f'ALERT {job} {stamp}: {message}')
    return True


def record_production_failure(root, rec):
    failed = rec.get('exit_code') in (3, 4) or any(
        x.get('ok') is False for x in rec.get('steps', []))
    if rec.get('job') not in CRITICAL or not failed:
        return False
    return append_production_alert(root, rec['job'], rec.get('ended_at') or rec['started_at'],
                                   rec.get('exit_code'), rec.get('exit_reason', 'failed_step'))


def production_alert_lines(root, now):
    """Critical messages precede all investment sections in morning/evening mail."""
    path = Path(root) / 'status' / 'ALERTS_PROD.md'
    if not path.exists():
        return []
    rows = []
    for line in path.read_text('utf-8').splitlines():
        try:
            stamp = datetime.fromisoformat(line.split('\t')[0])
            stamp = stamp.replace(tzinfo=TZ) if stamp.tzinfo is None else stamp
            if now - timedelta(hours=24) <= stamp <= now:
                rows.append(line)
        except (ValueError, IndexError):
            continue
    return ['【生产关键告警】', *rows, ''] if rows else []


def _date8(value):
    try:
        dt = datetime.fromisoformat(str(value))
        dt = dt.replace(tzinfo=TZ) if dt.tzinfo is None else dt
        return dt.astimezone(TZ).strftime('%Y%m%d')
    except ValueError:
        return None


def check_required_starts(root, now, *, unseal_file=None):
    """Start != success. Never use latest.json or modification times as startup proof.

    A legacy unseal entry counts only if it explicitly names job and event=start;
    generic forward_execution or close_report access is insufficient.
    """
    root = Path(root)
    day = now.strftime('%Y%m%d')
    results = {job: dict(started=False, evidence=None) for job in REQUIRED_STARTS}
    for job, result in results.items():
        for log in sorted((root/'logs'/job).glob(day + '_*.log')):
            with log.open(encoding='utf-8', errors='replace') as stream:
                lines = [stream.readline() for _ in range(8)]
            for line in lines:
                match = re.match(r'^\[' + re.escape(job) + r'\] 开始 ([^\s（(]+)', line)
                if match and _date8(match[1]) == day:
                    result.update(started=True, evidence=str(log))
                    break
            if result['started']:
                break
    if unseal_file and Path(unseal_file).is_file():
        with Path(unseal_file).open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    rec = json.loads(line)
                except (ValueError, TypeError):
                    continue
                job = rec.get('job')
                if (job in results and rec.get('event') in ('start', 'job_start')
                        and _date8(rec.get('ts')) == day):
                    results[job].update(started=True, evidence=str(unseal_file))
    for job, result in results.items():
        if not result['started']:
            append_production_alert(root, job, day + 'T21:40:00+08:00',
                                    'missing_start', '当日无启动证据；启动与成功分别核验')
    return results


def synthesize_status(qa, close_complete):
    if close_complete is False:
        return dict(ok=False, qa_status=qa.get('qa_status'), status='close_incomplete')
    if qa.get('n_cmp', 0) == 0:
        return dict(ok=True, qa_status='not_executed', status='质检未执行',
                    qa_reason=qa.get('qa_reason'), quality_accepted=False)
    return dict(ok=bool(qa.get('pass')), qa_status='executed',
                status='passed' if qa.get('pass') else 'failed', quality_accepted=bool(qa.get('pass')))
