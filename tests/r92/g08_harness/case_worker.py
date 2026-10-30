"""One fresh isolated old/candidate observation. No real registry or market I/O."""
from pathlib import Path
import builtins, copy, hashlib, importlib.util, json, math, os, sys, traceback
# Bootstrap ordinary numerical dependencies before arming the business-module
# audit. On Windows pandas' platform detection legitimately probes the OS via
# subprocess; the audited protocol itself must still be unable to spawn one.
# No project protocol, registry, data reader or business entry is imported here.
import numpy as _bootstrap_numpy
import pandas as _bootstrap_pandas

HERE = Path(__file__).resolve().parent
VERSION, CASE, OUTPUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
if VERSION not in ('before', 'candidate') or not OUTPUT.is_relative_to(HERE / 'runs'):
    raise ValueError('fixed_isolation_root_required')
OUTPUT.mkdir(parents=True, exist_ok=False)
TREE = HERE / VERSION
sys.dont_write_bytecode = True
VIOLATIONS = []

def inside(path, root):
    try: return Path(path).resolve().is_relative_to(root)
    except (TypeError, ValueError, OSError): return False

def audit(event, args):
    targets = []
    if event == 'open' and not isinstance(args[0], int):
        path, mode, flags = args
        # numpy/pandas probe the Windows null device. It is not a persistent
        # file and contains no data to read; do not mistake it for a write to
        # a real external directory. No other path/device is exempted.
        if str(path).lower() == os.devnull.lower():return
        writing = any(x in str(mode or '') for x in 'wax+') or bool(int(flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing: targets = [path]
        else:
            p = Path(path)
            # A credentials directory is forbidden. Python's standard-library
            # secrets.py is not a credential and numpy legitimately imports it.
            forbidden = ('secrets' in {part.lower() for part in p.parts} or p.name.lower()=='secrets.json' or p.suffix.lower() in ('.db', '.sqlite', '.parquet')
                         or p.name.lower() in ('unseal_registry.json', 'registry_changes.jsonl', 'unseal_log.jsonl', 'experiments.jsonl'))
            if forbidden and not inside(p, OUTPUT) and not inside(p, HERE / 'fixtures'):
                VIOLATIONS.append(dict(event=event, path=str(p), reason='nonisolated_read'))
                raise PermissionError('dryrun_forbidden_nonisolated_read')
    elif event in ('os.remove', 'os.mkdir', 'os.rmdir', 'os.chmod', 'os.truncate'):
        targets = [args[0]]
    elif event in ('os.rename', 'shutil.copyfile'):
        targets = [args[0], args[1]] if event == 'os.rename' else [args[1]]
    elif event in ('socket.connect', 'socket.bind', 'sqlite3.connect', 'subprocess.Popen'):
        VIOLATIONS.append(dict(event=event, reason='business_or_external_execution'))
        raise PermissionError('dryrun_forbidden_business_or_external_execution')
    for p in targets:
        if not isinstance(p, int) and not inside(p, OUTPUT):
            VIOLATIONS.append(dict(event=event, path=str(p), reason='nonisolated_write'))
            raise PermissionError('dryrun_forbidden_nonisolated_write')

def fp(path):
    p = Path(path)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) if p.exists() else None

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True), encoding='utf-8')

sys.addaudithook(audit)
spec = importlib.util.spec_from_file_location('_isolated_protocol_' + VERSION, TREE / 'vinf/research/protocol.py')
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.RESEARCH_DIR = str(OUTPUT)
P.UNSEAL_REGISTRY = str(OUTPUT / 'unseal_registry.json')
P.UNSEAL_LOG_P = str(OUTPUT / 'unseal_log.jsonl')
P.EXPERIMENTS_P = str(OUTPUT / 'experiments.jsonl')
if hasattr(P, 'REGISTRY_CHAIN_P'): P.REGISTRY_CHAIN_P = str(OUTPUT / 'registry_changes.jsonl')
P._detect_caller = lambda: str(TREE / 'scripts/allowed.py')
old = dict(id='OLD', study='fam', purpose='holdout_2425', status='closed', max_uses=2, used=2, note='preserve_closed')
target = dict(id='TARGET', study='fam', purpose='holdout_2425', status='open', max_uses=3, used=0)
other = dict(id='OTHER', study='different', purpose='holdout_2425', status='open', max_uses=3, used=0, note='preserve_other')
entries = [copy.deepcopy(old), copy.deepcopy(target), copy.deepcopy(other)]
shape, raw = 'dict', None
operation = 'holdout'
fault = None
if CASE == 'closed_before_open': pass
elif CASE == 'single_open': entries = [copy.deepcopy(target), copy.deepcopy(other)]
elif CASE == 'two_open': entries.append(dict(target, id='SECOND'))
elif CASE == 'missing_id': entries[1].pop('id')
elif CASE == 'duplicate_id': entries[2]['id'] = 'TARGET'
elif CASE == 'exhausted': entries[1]['used'] = 3
elif CASE == 'closed': entries[1]['status'] = 'closed'
elif CASE == 'unregistered': entries[1]['study'] = 'someone_else'
elif CASE == 'list_shape': shape = 'list'
elif CASE == 'list_shape_garbage':
    shape = 'list'; entries += ['preserve_nonentry', 17]
elif CASE == 'invalid_json': raw = 'not json'
elif CASE == 'invalid_shape': raw = '{"entries":"not_a_list"}'
elif CASE.startswith('fault_'): fault = CASE[6:]
elif CASE.startswith('quota_'):
    values = {'minus1_0': (-1, 0), 'minus1_100': (-1, 100), 'zero': (0, 0), 'last': (3, 2),
              'used_up': (3, 3), 'negative': (-2, 0), 'bool': (True, 0), 'string': ('3', 0),
              'fraction': (3.5, 0), 'infinite': (float('inf'), 0), 'bad_used': (3, -1), 'bool_used': (3, False)}
    key = CASE[6:]
    if key == 'missing': entries[1].pop('max_uses')
    else: entries[1]['max_uses'], entries[1]['used'] = values[key]
elif CASE in ('forward_unlimited', 'range_outside', 'module_outside', 'invalid_date', 'range_exhausted', 'range_holdout_minus1', 'range_holdout_zero'):
    operation = 'range'
    entries = [dict(id='FORWARD', study='forward', purpose='forward_execution', status='open', max_uses=-1, used=100,
                    range=['20260101', '20261231'], allowed_modules=['scripts.allowed']), copy.deepcopy(other)]
    if CASE == 'range_exhausted': entries[0].update(max_uses=1, used=1)
    if CASE.startswith('range_holdout_'):
        entries[0].update(purpose='holdout_2425', max_uses=0 if CASE.endswith('zero') else -1)
    if CASE == 'module_outside': P._detect_caller = lambda: str(TREE / 'scripts/not_allowed.py')
elif CASE in ('chain_tamper', 'outside_tool_edit', 'historical_audit', 'tool_holdout_minus1', 'tool_holdout_zero', 'tool_forward_minus1'):
    operation = CASE
else: raise ValueError('unknown_fixed_case:' + CASE)
Path(P.UNSEAL_REGISTRY).write_text(raw if raw is not None else json.dumps(entries if shape == 'list' else dict(entries=entries, meta='preserve_top'), ensure_ascii=False), encoding='utf-8')
before = fp(P.UNSEAL_REGISTRY)
before_raw = Path(P.UNSEAL_REGISTRY).read_text(encoding='utf-8')
restore = []

def swap(obj, name, value):
    if not hasattr(obj, name): return
    restore.append((obj, name, getattr(obj, name)))
    setattr(obj, name, value)
def boom(*a, **k): raise OSError('injected_' + str(fault))
real_open = builtins.open
if fault == 'backup' and hasattr(P, 'shutil'): swap(P.shutil, 'copy2', boom)
elif fault == 'replace': swap(P.os, 'replace', boom)
elif fault == 'chain_append': swap(P, '_append_chain', boom)
elif fault in ('tmp_write', 'unseal_write'):
    def failing_open(path, mode='r', *a, **k):
        if (fault == 'tmp_write' and str(path).endswith('.tmp') and 'w' in mode
                or fault == 'unseal_write' and str(path) == P.UNSEAL_LOG_P and 'a' in mode):
            raise OSError('injected_' + fault)
        return real_open(path, mode, *a, **k)
    swap(builtins, 'open', failing_open)
elif fault in ('readback', 'changed_after_read'):
    real_load, calls = P._load_registry, [0]
    def inconsistent():
        calls[0] += 1
        if fault == 'changed_after_read' and calls[0] == 2:
            value = json.loads(Path(P.UNSEAL_REGISTRY).read_text(encoding='utf-8'))
            ee = value if isinstance(value, list) else value['entries']
            next(e for e in ee if e.get('id') == 'TARGET')['used'] = 1
            write(P.UNSEAL_REGISTRY, value)
        result = real_load()
        if fault == 'readback' and calls[0] == 3:
            result = copy.deepcopy(result)
            result['entries'][-1]['note'] = 'injected_non_target_readback_change'
        return result
    swap(P, '_load_registry', inconsistent)

allowed, error, detail = False, None, None
try:
    if operation == 'holdout': allowed = P.check_holdout_access('fam') is True
    elif operation == 'range':
        start = '' if CASE == 'invalid_date' else '20270101' if CASE == 'range_outside' else '20260102'
        P.guard_range(start, '20270102' if CASE == 'range_outside' else '20260103', unseal=True,
                      study='forward', purpose='holdout_2425' if CASE.startswith('range_holdout_') else 'forward_execution')
        allowed = True
    else:
        # Tool imports are bound to THIS isolated protocol object, never live vinf.
        import types
        vinf, research = types.ModuleType('vinf'), types.ModuleType('vinf.research')
        vinf.__path__, research.__path__, research.protocol = [str(TREE / 'vinf')], [str(TREE / 'vinf/research')], P
        sys.modules.update({'vinf': vinf, 'vinf.research': research, 'vinf.research.protocol': P})
        sys.path.insert(0, str(TREE / 'scripts'))
        tool_spec = importlib.util.spec_from_file_location('_isolated_registry_tool', TREE / 'scripts/registry_tool.py')
        T = importlib.util.module_from_spec(tool_spec); tool_spec.loader.exec_module(T)
        if operation.startswith('tool_'):
            amount = 0 if operation == 'tool_holdout_zero' else -1
            purpose = 'forward_execution' if operation == 'tool_forward_minus1' else 'holdout_2425'
            detail = T.add(id='FRESH', study='fresh', purpose=purpose, max_uses=amount, approved_by='synthetic AUTH')
            allowed = True
        elif operation == 'historical_audit':
            source = HERE / 'fixtures/historical_20261024/unseal_registry.observed.json'
            Path(P.UNSEAL_REGISTRY).write_bytes(source.read_bytes())
            if hasattr(P, 'chain_path'):
                Path(P.chain_path()).write_bytes((HERE / 'fixtures/historical_20261024/registry_changes.observed.jsonl').read_bytes())
            before = fp(P.UNSEAL_REGISTRY); before_raw = Path(P.UNSEAL_REGISTRY).read_text(encoding='utf-8')
            detail = T.verify(); allowed = True
        else:
            T.add(id='FRESH', study='fresh', purpose='holdout_2425', max_uses=2, approved_by='synthetic AUTH')
            if operation == 'chain_tamper':
                chain = Path(P.chain_path()); rows = chain.read_text(encoding='utf-8').splitlines()
                record = json.loads(rows[-1]); record['target'] = 'tampered'
                chain.write_text(json.dumps(record) + '\n', encoding='utf-8')
            else:
                value = json.loads(Path(P.UNSEAL_REGISTRY).read_text(encoding='utf-8'))
                value['entries'][0]['note'] = 'outside_tool'
                write(P.UNSEAL_REGISTRY, value)
            detail = T.verify()
            T.add(id='NEXT', study='next', purpose='holdout_2425', max_uses=1, approved_by='synthetic AUTH')
            allowed = True
except Exception as ex:
    error = dict(type=type(ex).__name__, message=str(ex), traceback=traceback.format_exc())
finally:
    for obj, name, value in reversed(restore): setattr(obj, name, value)

after = fp(P.UNSEAL_REGISTRY)
after_raw = Path(P.UNSEAL_REGISTRY).read_text(encoding='utf-8')
def load_entries(raw):
    try:
        value = json.loads(raw); return value if isinstance(value, list) else value.get('entries', [])
    except (ValueError, AttributeError): return []
after_entries = load_entries(after_raw)
non_target = [e for e in load_entries(before_raw) if not isinstance(e, dict) or e.get('id') != ('FORWARD' if operation == 'range' else 'TARGET')]
same_other = all(any(x == e for x in after_entries) for e in non_target)
result = dict(case=CASE, version=VERSION, allowed=allowed, error=error, before=before, after=after,
    before_metadata=before_raw, after_metadata=after_raw, registry_changed=before['sha256'] != after['sha256'],
    non_target_unchanged=same_other, side_files=[fp(p) for p in sorted(OUTPUT.iterdir()) if p.is_file()],
    unseal_records=len(Path(P.UNSEAL_LOG_P).read_text(encoding='utf-8').splitlines()) if Path(P.UNSEAL_LOG_P).exists() else 0,
    detail=detail, violations=VIOLATIONS, real_quota_consumed=False,
    source=fp(TREE / 'vinf/research/protocol.py'))
write(OUTPUT / 'observation.json', result)
print(OUTPUT / 'observation.json')
raise SystemExit(4 if VIOLATIONS else 0)
