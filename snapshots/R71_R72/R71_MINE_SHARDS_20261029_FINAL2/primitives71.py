"""Pure orchestration checks; no market reader, queue lease or production writes."""
from pathlib import Path
import ast, copy, hashlib, inspect, json, math, os, uuid, textwrap

GIB = 1024 ** 3

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def fp(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 ** 2), b''):
            h.update(block)
    return dict(path=str(p.resolve()), bytes=p.stat().st_size, sha256=h.hexdigest())

def save(path, value, exclusive=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if exclusive:
        with p.open('xb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    else:
        tmp = p.with_name(p.name + '.' + uuid.uuid4().hex + '.partial')
        with tmp.open('xb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

def partition(ids, workers):
    if workers not in (1, 2) or len(set(ids)) != len(ids):
        raise ValueError('unique_ids_and_maximum_two_workers_required')
    return [list(ids[i::workers]) for i in range(workers)]

def capacity(available, system_commit_free, worker_peak, parent_commit):
    """Never confuse RSS with commit; dual workers reserve job and OS headroom."""
    if available < 5 * GIB:
        return 0
    need = max(6 * GIB, 2 * worker_peak + parent_commit + 2 * GIB)
    commit_need = 2 * worker_peak + parent_commit + 2 * GIB
    if (available >= need and system_commit_free >= commit_need
            and worker_peak < 2.5 * GIB and 2 * worker_peak <= 3.5 * GIB):
        return 2
    return 1

def validate_lease(lock, request, parent_pid):
    if (lock.get('item') != request.get('lease_item')
            or not str(lock.get('item', '')).startswith('R71-A-')
            or lock.get('pid') != request.get('parent_pid')
            or lock.get('token') != request.get('parent_token')
            or parent_pid != request.get('parent_pid')):
        raise ValueError('identity:unrelated_parent_or_lease')

def portrait_worker_function(function):
    """Remove ONLY the two signed top-level global summary/merge tail statements."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (SyntaxError, OSError, TypeError) as error:
        raise ValueError('identity:portrait_source_not_a_function') from error
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or fn.name != 'run' or len(fn.body) < 3:
        raise ValueError('identity:portrait_structure_changed')
    summary, merge = fn.body[-2:]
    if not (isinstance(summary, ast.Expr) and isinstance(summary.value, ast.Call)
            and isinstance(summary.value.func, ast.Attribute)
            and ast.unparse(summary.value.func) == 'K.save'
            and 'summary.json' in ast.unparse(summary)
            and isinstance(merge, ast.If) and ast.unparse(merge.test) == 'pass_no == 2'
            and len(merge.body) == 1 and ast.unparse(merge.body[0]) == 'merge(root, records)'):
        raise ValueError('identity:portrait_global_tail_changed')
    fn.body = fn.body[:-2]
    namespace = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<R71-per-factor-only>', 'exec'), namespace)
    return namespace['run']

def artifact_set(root):
    root = Path(root)
    return {str(p.relative_to(root)).replace('\\', '/'): fp(p)
            for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix in ('.json', '.npz')}

def preserved(root, names):
    out = {}
    for name in names:
        base = Path(root) / name
        for relative, value in artifact_set(base).items():
            out[name + '/' + relative] = value
    return out

def assert_preserved(items):
    for key, value in items.items():
        if not Path(value['path']).exists() or fp(value['path']) != value:
            raise ValueError('identity:prior_completed_or_partial_artifact_changed:' + key)

def compare_value(a, b, path='$', stats=None):
    stats = stats if stats is not None else dict(numbers=0, max_abs_error=0.)
    if type(a) is not type(b):
        raise ValueError('comparison:type:' + path)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError('comparison:keys:' + path)
        for key in a:
            compare_value(a[key], b[key], path + '.' + key, stats)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError('comparison:length:' + path)
        for i, (x, y) in enumerate(zip(a, b)):
            compare_value(x, y, path + '[' + str(i) + ']', stats)
    elif isinstance(a, float):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError('comparison:nonfinite_JSON:' + path)
        error = abs(a - b)
        stats['numbers'] += 1
        stats['max_abs_error'] = max(stats['max_abs_error'], error)
        if error > 1e-12:
            raise ValueError('comparison:numeric:' + path)
    elif a != b:
        raise ValueError('comparison:value:' + path)
    return stats

def compare_npz(left, right, stats):
    import numpy as np
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError('comparison:npz_keys')
        for key in a.files:
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError('comparison:npz_axes_or_dtype:' + key)
            if x.dtype.kind in 'fc':
                if not np.array_equal(np.isnan(x), np.isnan(y)) or not np.array_equal(np.isinf(x), np.isinf(y)):
                    raise ValueError('comparison:npz_missing_mask:' + key)
                finite = np.isfinite(x)
                if not np.array_equal(x[~finite], y[~finite], equal_nan=True):
                    raise ValueError('comparison:npz_nonfinite_sign:' + key)
                error = float(np.max(np.abs(x[finite] - y[finite]), initial=0))
                stats['numbers'] += int(finite.sum())
                stats['max_abs_error'] = max(stats['max_abs_error'], error)
                if error > 1e-12:
                    raise ValueError('comparison:npz_numeric:' + key)
            elif not np.array_equal(x, y):
                raise ValueError('comparison:npz_discrete:' + key)

def normalized_json(value, root):
    """Validate artifact SHA first; map only execution-root provenance, never math."""
    root = Path(root).resolve()
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256', 'bytes'}:
            source = Path(value['path'])
            if fp(source) != value:
                raise ValueError('identity:pilot_embedded_fingerprint_changed')
            try:
                relative = source.resolve().relative_to(root)
            except ValueError:
                return value
            return dict(pilot_artifact=str(relative).replace('\\', '/'))
        return {k: normalized_json(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized_json(x, root) for x in value]
    if isinstance(value, str):
        prefix = str(root) + os.sep
        if value.startswith(prefix):
            return '<PILOT_ROOT>/' + value[len(prefix):].replace('\\', '/')
    return value

def compare_artifacts(left, right):
    aa, bb = artifact_set(left), artifact_set(right)
    if aa.keys() != bb.keys() or not aa:
        raise ValueError('comparison:artifact_set_missing')
    stats = dict(numbers=0, max_abs_error=0.)
    for key in aa:
        a, b = Path(left) / key, Path(right) / key
        if a.suffix == '.npz':
            compare_npz(a, b, stats)
        else:
            compare_value(normalized_json(read(a), left), normalized_json(read(b), right), key, stats)
    return dict(accepted=True, threshold=1e-12, **stats,
                files=[dict(relative=k, serial=aa[k], parallel=bb[k]) for k in aa],
                provenance_mapping='only validated local artifact paths and compression fingerprints; all referenced JSON/NPZ compared')

def classify(error):
    if isinstance(error, MemoryError):
        return 'resource'
    if isinstance(error, OSError) and getattr(error, 'winerror', None) in (8, 14, 1455):
        return 'resource'
    message = str(error)
    if message.startswith('identity:'):
        return 'identity'
    if message.startswith('comparison:'):
        return 'calculation'
    if type(error).__name__ == 'BoundaryError':
        return 'identity'
    # Numerical/source assertions raised by the unchanged kernels are fatal.
    # Never turn an invariant, failed Fraction proof or changed axis into a retry.
    if isinstance(error, (ValueError, AssertionError)):
        return 'calculation'
    return 'technical'
