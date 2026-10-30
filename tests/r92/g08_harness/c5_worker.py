"""Route-only C5 test with stub modules; NEVER run the market/fit body."""
from pathlib import Path
import ast, hashlib, importlib, importlib.util, json, os, sys

HERE = Path(__file__).resolve().parent
version, case, output = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
if version not in ('before', 'candidate') or not output.is_relative_to(HERE / 'runs'):
    raise ValueError('fixed_isolation_required')
output.mkdir(parents=True, exist_ok=False)
local, cloud = output / 'local_repo', output / 'cloud_repo'
for root, marker in ((local, 'same_repository'), (cloud, 'foreign_cloud')):
    for relative, body in {'vinf/__init__.py': '', 'vinf/alpha/__init__.py': '', 'vinf/research/__init__.py': '',
        'vinf/alpha/model.py': 'MARKER=' + repr(marker), 'vinf/research/protocol.py': 'MARKER=' + repr(marker),
        'scripts/research_engine.py': 'MARKER=' + repr(marker)}.items():
        if root == local and case == 'missing_local' and relative == 'vinf/research/protocol.py': continue
        p = root / relative; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(body + '\n', encoding='utf-8')
script = local / 'scripts/accept_c5_walkforward.py'
source = HERE / version / 'scripts/accept_c5_walkforward.py'
script.write_bytes(source.read_bytes())
sys.dont_write_bytecode = True
sys.path[0:0] = [str(cloud), str(cloud / 'scripts')]
if case == 'cached_foreign': importlib.import_module('vinf.alpha.model')
violations = []
def audit(event, args):
    if event in ('socket.connect', 'sqlite3.connect', 'subprocess.Popen'):
        violations.append(event); raise PermissionError('C5_identity_only_no_business')
    if event == 'open' and not isinstance(args[0], int):
        p, mode, flags = args
        write = any(c in str(mode or '') for c in 'wax+') or bool(int(flags or 0) & (os.O_CREAT | os.O_WRONLY | os.O_RDWR))
        if write and not Path(p).resolve().is_relative_to(output):
            violations.append(str(p)); raise PermissionError('C5_nonisolated_write')
        if Path(p).suffix.lower() in ('.db', '.sqlite', '.parquet'):
            violations.append(str(p)); raise PermissionError('C5_market_read_forbidden')
sys.addaudithook(audit)
allowed, identity, error = False, None, None
try:
    if version == 'before':
        # Execute ONLY import/path statements before numpy/business code, with
        # four physical paths rebound into the isolated old-routing fixture.
        prefix = script.read_text(encoding='utf-8').split('import numpy as np', 1)[0]
        prefix = prefix.replace(r'D:\stockdb\vinf_factors\scripts', str(local / 'scripts'))
        prefix = prefix.replace(r'D:\stockdb\vinf_factors', str(local))
        prefix = prefix.replace(r'D:\stockdb\cloud_repo\pr_wt\scripts', str(cloud / 'scripts'))
        prefix = prefix.replace(r'D:\stockdb\cloud_repo\pr_wt', str(cloud))
        exec(compile(prefix, str(script), 'exec'), dict(__file__=str(script), __name__='_old_prefix_only'))
        identity = {name: str(Path(importlib.import_module(name).__file__).resolve())
                    for name in ('vinf.alpha.model', 'research_engine', 'vinf.research.protocol')}
    else:
        spec = importlib.util.spec_from_file_location('_candidate_c5_identity', script)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        identity = module.import_identity()
    allowed = True
except Exception as ex: error = dict(type=type(ex).__name__, message=str(ex))
result = dict(version=version, case='D02_' + case, allowed=allowed, error=error, identity=identity,
    local_root=str(local), cloud_root=str(cloud), business_called=False, violations=violations,
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), old_prefix_only=version == 'before',
    source_modules_are_stubs=True, historical_results_origin='unknown_unless_previously_saved_no_rerun')
(output / 'observation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(output / 'observation.json')
raise SystemExit(4 if violations else 0)
