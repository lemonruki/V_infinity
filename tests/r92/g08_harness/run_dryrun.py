"""A-line-after, once-only isolated old/new B-table observation; no compute lease."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import csv, hashlib, io, json, os, subprocess, sys, traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BJ = timezone(timedelta(hours=8))
PYTHON = Path(r'D:\stockdb\vinf_wt_research\.venv_research\Scripts\python.exe')
CASES = ['single_open', 'closed_before_open', 'two_open', 'missing_id', 'duplicate_id', 'exhausted', 'closed',
    'unregistered', 'list_shape', 'list_shape_garbage', 'invalid_json', 'invalid_shape', 'forward_unlimited', 'range_outside', 'module_outside', 'invalid_date',
    'range_exhausted', 'range_holdout_minus1', 'range_holdout_zero', 'fault_backup', 'fault_tmp_write', 'fault_replace', 'fault_readback', 'fault_chain_append',
    'fault_unseal_write', 'fault_changed_after_read', 'chain_tamper', 'outside_tool_edit', 'historical_audit',
    'tool_holdout_minus1', 'tool_holdout_zero', 'tool_forward_minus1'] + ['quota_' + x for x in (
    'minus1_0', 'minus1_100', 'zero', 'last', 'used_up', 'negative', 'bool', 'string', 'fraction', 'infinite',
    'missing', 'bad_used', 'bool_used')] + ['D02_same_repo', 'D02_missing_local', 'D02_cached_foreign']
ALLOW = {'single_open', 'closed_before_open', 'list_shape', 'list_shape_garbage', 'forward_unlimited', 'quota_last', 'quota_missing',
         'historical_audit', 'tool_holdout_zero', 'tool_forward_minus1', 'D02_same_repo'}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def fp(path):
    p = Path(path); raw = p.read_bytes()
    return dict(path=str(p), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
def write(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f: json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def admission():
    package = read(HERE / 'RELEASE.json')
    for value in package['files'] + package['dependencies']:
        if fp(value['path']) != value: raise ValueError('source_identity_changed:' + value['path'])
    manifest = BASE / 'R66_HANDOFF_20261028/application/role_tables_v0/manifest.json'
    if not manifest.exists(): return False, 'A_line_not_finished'
    a = read(manifest)
    if a.get('phase') != 'A' or a.get('computed_count') != 437: return False, 'A_line_not_finished'
    sys.path.insert(0, str(BASE / 'Q1')); import q1
    sys.path.insert(0, str(BASE / 'QUEUE_WINDOWS_20261028')); import window_policy
    if window_policy.remaining(datetime.now(BJ)) < 1800: return False, 'need_30_minute_clear_window'
    if q1.memory_bytes() < 4 * 1024 ** 3: return False, 'available_memory_below_4GiB'
    return True, dict(A_manifest=fp(manifest), real_compute_queue_acquired=False)

def candidate_check(case, value):
    reasons = []
    if value.get('error') == 'not_generated': return ['worker_observation_not_generated']
    if value['allowed'] != (case in ALLOW): reasons.append('allow_deny_mismatch')
    if value.get('violations'): reasons.append('isolation_violation')
    if case.startswith('D02_'):
        if case == 'D02_same_repo' and value['allowed']:
            if any(not Path(x['path']).is_relative_to(Path(value['local_root'])) for x in value['identity']['modules'].values()):
                reasons.append('mixed_import_root')
        return reasons
    if case in ('single_open', 'closed_before_open', 'list_shape', 'list_shape_garbage', 'quota_last', 'quota_missing'):
        if not value['non_target_unchanged']: reasons.append('non_target_changed')
        if value['unseal_records'] != 1: reasons.append('missing_guard_audit')
        before_raw, after_raw = json.loads(value['before_metadata']), json.loads(value['after_metadata'])
        old_entries = before_raw if isinstance(before_raw, list) else before_raw['entries']
        new_entries = after_raw if isinstance(after_raw, list) else after_raw['entries']
        target = next(e for e in old_entries if isinstance(e, dict) and e.get('id') == 'TARGET')
        actual = next(e for e in new_entries if isinstance(e, dict) and e.get('id') == 'TARGET')
        if actual != dict(target, used=target.get('used', 0) + 1): reasons.append('target_increment_or_other_fields_wrong')
        if type(before_raw) != type(after_raw): reasons.append('top_level_shape_changed')
        if isinstance(before_raw, dict) and before_raw.get('meta') != after_raw.get('meta'): reasons.append('top_level_metadata_changed')
    unchanged = {'two_open', 'missing_id', 'duplicate_id', 'exhausted', 'closed', 'unregistered', 'invalid_json', 'invalid_shape',
        'range_outside', 'module_outside', 'invalid_date', 'range_holdout_minus1', 'range_holdout_zero', 'forward_unlimited', 'fault_backup', 'fault_tmp_write',
        'fault_replace', 'fault_readback', 'historical_audit'} | {c for c in CASES if c.startswith('quota_') and c not in ALLOW}
    if case in unchanged and value['registry_changed']: reasons.append('unexpected_registry_change')
    if case == 'forward_unlimited' and value['unseal_records'] != 1: reasons.append('forward_range_audit_missing')
    if case.startswith('quota_minus1') and 'unsupported_unlimited_for_holdout' not in str(value['error']):
        reasons.append('D01_minus1_not_explicit')
    return reasons

def observe(mode, root):
    records = []
    for case in CASES:
        row = dict(case=case, expected_candidate_allowed=case in ALLOW)
        for version in ('before', 'candidate'):
            # Never start a bounded worker that could cross a blackout boundary.
            import window_policy
            if window_policy.remaining(datetime.now(BJ)) < 45:
                raise RuntimeError('window_boundary_partial_no_rerun')
            work = root / mode / case / version
            worker = HERE / ('c5_worker.py' if case.startswith('D02_') else 'case_worker.py')
            argument = case[4:] if case.startswith('D02_') else case
            command = [str(PYTHON), '-B', '-X', 'utf8'] + (['-W', 'error'] if mode == 'strict' else [])
            started = datetime.now(BJ).isoformat()
            process = subprocess.run(command + [str(worker), version, argument, str(work)], capture_output=True,
                cwd=str(HERE), timeout=40, env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1'))
            # Worker creates only its approved output directory; preserve startup failures too.
            work.mkdir(parents=True, exist_ok=True)
            (work / 'stdout.log').write_bytes(process.stdout); (work / 'stderr.log').write_bytes(process.stderr)
            receipt = dict(started_at=started, ended_at=datetime.now(BJ).isoformat(), exit_code=process.returncode,
                command=command + [str(worker), version, argument, str(work)], stdout=fp(work / 'stdout.log'), stderr=fp(work / 'stderr.log'))
            write(work / 'process_receipt.json', receipt)
            value = read(work / 'observation.json') if (work / 'observation.json').exists() else dict(
                allowed=False, error='not_generated', violations=['worker_not_completed'])
            row[version] = dict(observation=fp(work / 'observation.json') if (work / 'observation.json').exists() else None,
                actual=value, process=fp(work / 'process_receipt.json'))
        row['candidate_failures'] = candidate_check(case, row['candidate']['actual'])
        row['passed'] = not row['candidate_failures']
        row['decision_changed'] = row['before']['actual']['allowed'] != row['candidate']['actual']['allowed']
        records.append(row)
    write(root / (mode + '_result.json'), dict(mode=mode, cases=len(records), passed=sum(r['passed'] for r in records), records=records,
        production_modified=False, real_quota_consumed=False, real_C5_executed=False,
        historical_copy_not_current_registry=True, concurrent_exactly_once_certified=False))
    return records

def main():
    ok, reason = admission()
    if not ok:
        folder = HERE / 'rejected' / datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f')
        write(folder / 'rejection.json', dict(reason=reason, formal_output_created=False)); print(folder); return 2
    root = HERE / 'runs/once'
    root.mkdir(parents=True, exist_ok=False)
    write(root / 'admission.json', reason)
    results = [observe(mode, root) for mode in ('normal', 'strict')]
    text = io.StringIO(newline=''); writer = csv.writer(text)
    writer.writerow(['mode', 'case', 'old_allowed', 'new_allowed', 'old_error', 'new_error', 'old_registry_changed',
                     'new_registry_changed', 'new_non_target_unchanged', 'candidate_passed', 'candidate_failures'])
    for mode, rows in zip(('normal', 'strict'), results):
        for r in rows:
            old, new = r['before']['actual'], r['candidate']['actual']
            writer.writerow([mode, r['case'], old['allowed'], new['allowed'], old.get('error'), new.get('error'),
                old.get('registry_changed'), new.get('registry_changed'), new.get('non_target_unchanged'), r['passed'], r['candidate_failures']])
    (root / 'DIFFERENCES.csv').write_text(text.getvalue(), encoding='utf-8')
    passed = all(row['passed'] for rows in results for row in rows)
    write(root / 'result.json', dict(status='ready_for_review' if passed else 'partial',
        modes={mode: dict(cases=len(rows), passed=sum(r['passed'] for r in rows)) for mode, rows in zip(('normal', 'strict'), results)},
        differences=fp(root / 'DIFFERENCES.csv'), inputs=fp(HERE / 'CANDIDATE_IDENTITIES.json'),
        install_authorized=False, production_modified=False, real_quota_consumed=False))
    print(root / 'result.json'); return 0 if passed else 4

if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception:
        folder = HERE / 'rejected' / datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f')
        write(folder / 'failure.json', dict(traceback=traceback.format_exc(), production_modified=False))
        traceback.print_exc(); raise SystemExit(4)
