"""R71: one parent lease; immutable full-factor work, original numerical kernels."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import contextlib, ctypes, gc, importlib.util, os, subprocess, sys, time, traceback, uuid
import primitives71 as P
import owned_job71 as Owned

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
NATIVE = BASE / 'R66_HANDOFF_20261028'
APP = NATIVE / 'application'
PYTHON = Path(r'D:\stockdb\vinf_wt_research\.venv_research\Scripts\python.exe')
BJ = timezone(timedelta(hours=8))
GIB = P.GIB

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def job_library():
    return load(BASE / 'R61B_SHARDS_20261028/runtime.py', '_R71_signed_job_primitives')

def verify(require_install=False):
    release = P.read(HERE / 'RELEASE.json')
    for value in release['files'] + release['dependencies']:
        if P.fp(value['path']) != value:
            raise ValueError('identity:R71_source_changed:' + value['path'])
    if P.fp(sys.executable)['sha256'] != release['interpreter']['sha256']:
        raise ValueError('identity:same_interpreter_required')
    if require_install:
        installed = P.read(HERE / 'INSTALL_RECEIPT.json')
        if installed['release'] != P.fp(HERE / 'RELEASE.json'):
            raise ValueError('identity:installed_sidecar_release_changed')
        if (HERE / 'DISABLED.json').exists():
            raise ValueError('identity:sidecar_disabled_use_original_serial_entry')
    return release

def native():
    sys.path.insert(0, str(NATIVE))
    import orchestration as O
    O.verify()
    O.configure_execution()
    sys.path.insert(0, str(APP))
    import roles, kernel as K, factor_inputs as I, portrait64 as Portrait
    prior_calibration_state = O.calibration_state
    def reviewed_calibration():
        value = prior_calibration_state()
        if value['status'] == 'complete_pending_review':
            value = dict(value, citation_allowed=True, reviewer_decides=False,
                         citation_authority='R-20261029-72', R72=P.fp(HERE / 'R72_RULING.md'))
        return value
    O.calibration_state = reviewed_calibration
    return O, roles, K, I, Portrait

def plan_check(roles):
    frozen = P.read(HERE / 'PLAN.json')
    if roles.a_catalog() != frozen['records']:
        raise ValueError('identity:A_catalog_or_factor_source_changed')
    return frozen, [r for r in frozen['records'] if r['name'] in frozen['selected_ids']]

def calculation_check(K):
    expected = P.read(HERE / 'CALCULATION_CONTRACT.json')
    current = P.read(APP / 'CALCULATION_CONTRACT.json')
    if current != expected:
        raise ValueError('identity:original_calculation_contract_changed')
    for row in expected['code'] + expected['math']:
        if P.fp(row['path']) != row:
            raise ValueError('identity:calculation_source_changed')

def memory_status():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (x, ctypes.c_ulonglong) for x in ('total', 'available', 'commit_total', 'commit_available', 'virtual_total', 'virtual_available', 'extended')]
    m = Memory()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError('memory_read_failed')
    return dict(available=m.available, commit_available=m.commit_available)

def parent_memory():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    return job_library().process_memory(kernel.GetCurrentProcess())

def job_active_processes(job):
    class Accounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_int64) for name in ('user', 'kernel', 'period_user', 'period_kernel')] + [
            (name, ctypes.c_ulong) for name in ('faults', 'total_processes', 'active_processes', 'terminated_processes')]
    result = Accounting()
    if not job.k.QueryInformationJobObject(job.handle, 1, ctypes.byref(result), ctypes.sizeof(result), None):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(result.active_processes)

def paused_chain():
    sessions = sorted((NATIVE / 'role_sessions').glob('*'))
    if not sessions:
        raise ValueError('identity:no_original_A_window_pause')
    folder = sessions[-1]
    if not (folder / 'completion.json').exists() or not (folder / 'receipt.json').exists():
        raise FileExistsError('queue.run.lock:original_chain_not_finished')
    receipt = P.read(folder / 'receipt.json')
    completion = P.read(folder / 'completion.json')
    if (completion.get('exit_code') != 20 or receipt.get('status') != 'paused_resume_same_step'
            or receipt.get('phase') != 'A' or receipt.get('step') not in ('continue', 'pass1', 'pass2')):
        raise ValueError('identity:latest_original_A_session_not_window_pause_exit20')
    return dict(receipt=P.fp(folder / 'receipt.json'), completion=P.fp(folder / 'completion.json'))

def install(disable=False):
    verify()
    O, roles, K, I, Portrait = native()
    marker = HERE / ('DISABLED.json' if disable else 'INSTALL_RECEIPT.json')
    if marker.exists():
        print('already_recorded_do_not_repeat:' + str(marker))
        return 0
    # Atomic original queue lease prevents a race with an old automatic resume.
    with O.entry('R71-A-disable' if disable else 'R71-A-install', heavy=False):
        if disable:
            P.save(marker, dict(status='sidecar_disabled_no_original_source_changed', at=datetime.now(BJ).isoformat(),
                               release=P.fp(HERE / 'RELEASE.json')), exclusive=True)
        else:
            pause = paused_chain()
            plan_check(roles)
            calculation_check(K)
            P.save(marker, dict(status='sidecar_enabled_original_files_unchanged', at=datetime.now(BJ).isoformat(),
                               release=P.fp(HERE / 'RELEASE.json'), original_window_pause=pause,
                               operator_must_disable_old_auto_resume=True, production_modified=False), exclusive=True)
    print(marker)
    return 0

def roots(kind, pilot_side=None):
    if pilot_side:
        if pilot_side not in ('serial', 'parallel'):
            raise ValueError('identity:fixed_pilot_root_required')
        base = HERE / 'pilot_work' / kind / pilot_side
        return base / ('mine' if kind == 'mine' else 'portrait'), base / 'source_proofs'
    return APP / 'runs' / ('mine' if kind == 'mine' else 'portrait_r64'), APP / 'runs/source_proofs'

def terminal(root, name, stage):
    return root / name / ('result.json' if stage == 'mine' else 'pass' + stage[-1] + '.json')

def configure_worker(O, K, request):
    original_save = K.save
    source_prefix = APP / 'runs/source_proofs'
    def routed_save(path, value):
        path = Path(path)
        if request['pilot_side']:
            try:
                relative = path.resolve().relative_to(source_prefix.resolve())
            except ValueError:
                pass
            else:
                path = Path(request['source_proofs']) / relative
        return original_save(path, value)
    K.save = routed_save
    # Establish the exact own-Job/redirector chain once, before any reader.
    # Every checkpoint still checks the immutable request's live lease/token.
    ownership = Owned.verify_owned_parent(request, PYTHON)
    expected_os_parent = os.getppid()
    def guard():
        lock = P.read(BASE / 'queue.run.lock')
        if os.getppid() != expected_os_parent:
            raise ValueError('identity:worker_parent_changed')
        # The lease remains bound to the actual coordinator; only its own named
        # Job's exact venv redirector may sit between it and the interpreter.
        P.validate_lease(lock, request, request['parent_pid'])
        O.Q.check_dates()
        if (Path(request['drain']).exists() or O.W.remaining(datetime.now(BJ)) < 60
                or memory_status()['available'] < int(1.5 * GIB)):
            raise K.E.WindowEnd('R71_checkpoint_pause')
    K.wait = guard
    O.wait = guard
    K.E.wait_slot = lambda *a, **kw: guard()
    return guard

def execute_units(roles, K, Portrait, records, output, stage):
    if stage == 'mine':
        import r72
        for r in records:
            roles.compute([r], output)
            r72.metric(roles, K, roles.I, Portrait.V, r, output)
        return None
    if stage not in ('pass1', 'pass2'):
        raise ValueError('identity:fixed_A_factor_stage_required')
    # Same per-factor body, including all H/invariants/Fraction; no global tail.
    return P.portrait_worker_function(Portrait.run)(output, records, int(stage[-1]))

def child(request_path, request_sha):
    verify(require_install=True)
    if P.fp(request_path)['sha256'] != request_sha:
        raise ValueError('identity:parent_request_changed')
    request = P.read(request_path)
    O, roles, K, I, Portrait = native()
    frozen, selected = plan_check(roles)
    calculation_check(K)
    indexed = {r['name']: r for r in selected}
    ids = request['ids']
    if len(ids) != len(set(ids)) or not set(ids) <= indexed.keys():
        raise ValueError('identity:worker_assignment_not_frozen_A')
    expected_root, proofs = roots(request['kind'], request['pilot_side'])
    if Path(request['root']).resolve() != expected_root.resolve() or Path(request['source_proofs']).resolve() != proofs.resolve():
        raise ValueError('identity:fixed_output_roots_required')
    guard = configure_worker(O, K, request)
    start = datetime.now(BJ).isoformat()
    code, category, raw = 0, None, None
    try:
        guard()
        records = [r for r in selected if r['name'] in set(ids)]
        if request['stage'] == 'portrait_pilot':
            for n in (1, 2):
                execute_units(roles, K, Portrait, records, expected_root, 'pass' + str(n))
        else:
            execute_units(roles, K, Portrait, records, expected_root, request['stage'])
    except K.E.WindowEnd:
        code, category = 20, 'window_or_drain'
    except Exception as error:
        code, category, raw = 4, P.classify(error), traceback.format_exc()
        sys.stderr.write(raw)
    P.save(Path(request_path).with_suffix('.receipt.json'), dict(start=start, end=datetime.now(BJ).isoformat(),
        exit_code=code, category=category, traceback=raw, assigned=ids, stage=request['stage'],
        completed=[name for name in ids if terminal(expected_root, name,
            'pass2' if request['stage'] == 'portrait_pilot' else request['stage']).exists()],
        delegated=True, shared_summary_written=False, parent_pid=request['parent_pid'],
        request=P.fp(request_path)))
    return code

def group(O, folder, output, ids, workers, kind, stage, pilot_side=None):
    J = job_library()
    folder.mkdir(parents=True, exist_ok=False)
    lock = P.read(BASE / 'queue.run.lock')
    assignments = P.partition(ids, workers)
    P.save(folder / 'assignment.json', dict(groups=assignments, root=str(output), kind=kind, stage=stage,
        interpreter=P.fp(PYTHON), parent_pid=os.getpid(), parent_lease_item=lock['item']))
    children, streams, peaks = [], [], []
    drain = folder / 'DRAIN.json'
    begin = time.monotonic()
    before = datetime.now(BJ).isoformat()
    _, proof_root = roots(kind, pilot_side)
    with Owned.named_job(J) as job:
        monitor = None
        try:
            for number, names in enumerate(assignments):
                request = folder / ('worker' + str(number) + '.json')
                P.save(request, dict(parent_pid=os.getpid(), parent_token=lock['token'], lease_item=lock['item'],
                    ids=names, root=str(output), source_proofs=str(proof_root), drain=str(drain),
                    kind=kind, stage=stage, pilot_side=pilot_side, job_name=job.name))
                out = (folder / ('worker' + str(number) + '.stdout.log')).open('xb')
                err = (folder / ('worker' + str(number) + '.stderr.log')).open('xb')
                streams += [out, err]
                env = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
                p = job.spawn([str(PYTHON), '-B', '-X', 'utf8', str(HERE / 'run71.py'), 'child',
                    str(request), P.fp(request)['sha256']], cwd=str(HERE), stdout=out, stderr=err, env=env)
                children.append(p)
                peaks.append(dict(peak_rss=0, peak_private_commit=0))
            monitor = Owned.TreeMonitor(J, job, [p.pid for p in children])
            while any(p.poll() is None for p in children):
                peaks = monitor.sample()
                if not drain.exists() and (any(p.poll() not in (None, 0) for p in children)
                        or O.W.remaining(datetime.now(BJ)) < 60 or memory_status()['available'] < int(1.5 * GIB)):
                    P.save(drain, dict(reason='owned_exit_or_window_or_system_headroom', at=datetime.now(BJ).isoformat()))
                time.sleep(.5)
            peaks = monitor.sample()
            receipts = [P.fp(folder / ('worker' + str(i) + '.receipt.json'))
                        if (folder / ('worker' + str(i) + '.receipt.json')).exists() else None
                        for i in range(len(children))]
            active = job_active_processes(job)
            if active:
                raise RuntimeError('owned_Job_has_surviving_descendants')
            value = dict(started_at=before, ended_at=datetime.now(BJ).isoformat(), elapsed_seconds=time.monotonic() - begin,
                workers=len(children), owned_pids=[p.pid for p in children], exit_codes=[p.returncode for p in children],
                receipts=receipts, peaks=peaks, job=job.stats(), active_owned_children=active,
                stderr=[P.fp(folder / ('worker' + str(i) + '.stderr.log')) for i in range(len(children))])
            P.save(folder / 'result.json', value)
            return value
        finally:
            # Job exit closes/kills only this parent's owned children on emergencies.
            job.close()
            if monitor is not None:
                monitor.close()
            for child_process in children:
                child_process.wait(timeout=15)
            for stream in streams:
                stream.close()

def group_status(value):
    if not all(value['receipts']):
        errors = '\n'.join(Path(x['path']).read_text(encoding='utf-8', errors='replace') for x in value.get('stderr', []))
        if 'ValueError: identity:' in errors:
            return 4, 'identity'
        if 'ValueError: comparison:' in errors:
            return 4, 'calculation'
        if 'MemoryError' in errors or any((code & 0xffffffff) in (0xc0000017, 0xc000012d) for code in value['exit_codes']):
            return 4, 'resource'
        return 4, 'technical'
    rows = [P.read(x['path']) for x in value['receipts']]
    categories = [row.get('category') for row in rows]
    if any(c in ('identity', 'calculation') for c in categories):
        return 4, next(c for c in categories if c in ('identity', 'calculation'))
    if all(code == 0 for code in value['exit_codes']):
        if any(sorted(row.get('assigned', [])) != sorted(row.get('completed', [])) for row in rows):
            return 4, 'identity'
        return 0, None
    if all(code in (0, 20) for code in value['exit_codes']):
        return 20, 'window_or_drain'
    return 4, 'resource' if 'resource' in categories else 'technical'

def native_proof_init(O, K, destination):
    O.reference_gate()
    import run_mine
    run_mine.degeneration_check(destination)
    gc.collect()

def pilot(kind):
    verify(require_install=True)
    O, roles, K, I, Portrait = native()
    with O.entry('R71-A-' + kind + '-pilot', heavy=True):
        O.wait()
        plan, selected = plan_check(roles)
        calculation_check(K)
        binding = dict(plan=P.fp(HERE / 'PLAN.json'), release=P.fp(HERE / 'RELEASE.json'),
                       contract=P.fp(APP / 'CALCULATION_CONTRACT.json'), kind=kind)
        work = HERE / 'pilot_work' / kind
        binding_path = work / 'binding.json'
        if binding_path.exists() and P.read(binding_path) != binding:
            raise ValueError('identity:pilot_binding_changed')
        if not binding_path.exists():
            P.save(binding_path, binding, exclusive=True)
        accepted_path = HERE / (kind.upper() + '_PILOT_ACCEPTED.json')
        if accepted_path.exists():
            accepted = P.read(accepted_path)
            if accepted['binding'] != binding or P.fp(accepted['proof']['path']) != accepted['proof']:
                raise ValueError('identity:pilot_accepted_proof_changed')
            return 0
        fallback = HERE / (kind.upper() + '_SERIAL_ONLY.json')
        if fallback.exists():
            return 0
        if (HERE / (kind.upper() + '_PARALLEL_SUSPENDED.json')).exists():
            print('parallel_suspended_original_serial_retained')
            return 0
        memory = memory_status()
        if memory['available'] < 6 * GIB or memory['commit_available'] < 6 * GIB:
            print('pilot_wait_requires_6GiB_free_memory_and_commit')
            return 2
        session = HERE / 'sessions' / (datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f') + '_' + kind + '_pilot')
        session.mkdir(parents=True, exist_ok=False)
        ids = plan['pilot_ids']
        before = {name: P.preserved(root, plan['selected_ids'])
                  for name, root in [('mine', APP / 'runs/mine'), ('portrait', APP / 'runs/portrait_r64')]}
        source_before = P.artifact_set(APP / 'runs/source_proofs')
        # Fixed four IDs frozen by metadata before any new score/return read.
        clean = not any((work / side).exists() for side in ('serial', 'parallel'))
        measures = {}
        for side, count in (('serial', 1), ('parallel', 2)):
            output, _ = roots(kind, side)
            if kind == 'mine':
                native_proof_init(O, K, output)
            else:
                O.reference_gate()
            parts = []
            # The parent enforces a real whole-PASS1 barrier even in PILOT.
            for step in (('mine',) if kind == 'mine' else ('pass1', 'pass2')):
                value = group(O, session / side / step, output, ids, count, kind, step, side)
                parts.append(value)
                code, category = group_status(value)
                for old in before.values():
                    P.assert_preserved(old)
                P.assert_preserved(source_before)
                if code:
                    evidence = P.fp(session / side / step / 'result.json')
                    if category == 'resource':
                        P.save(fallback, dict(reason='measured_resource_failure_original_serial_retained',
                            evidence=evidence, binding=binding), exclusive=True)
                        return 0
                    if code == 4 and category == 'technical':
                        P.save(HERE / (kind.upper() + '_PARALLEL_SUSPENDED.json'), dict(
                            reason='technical_failure_not_computation_or_identity_waiver', evidence=evidence))
                    return code
            measures[side] = dict(elapsed_seconds=sum(x['elapsed_seconds'] for x in parts),
                peaks=[x for part in parts for x in part['peaks']], parts=parts)
        left, _ = roots(kind, 'serial')
        right, _ = roots(kind, 'parallel')
        proof = P.compare_artifacts(left, right)
        # Source proofs have a separate routed root and must also match.
        if kind == 'mine':
            lproof, rproof = roots(kind, 'serial')[1], roots(kind, 'parallel')[1]
            if lproof.exists() or rproof.exists():
                proof['source_proofs'] = P.compare_artifacts(lproof, rproof)
        peak = max(x['peak_private_commit'] for x in measures['parallel']['peaks'])
        parent_commit = parent_memory()['private_commit']
        memory = memory_status()
        dual = P.capacity(memory['available'], memory['commit_available'], peak, parent_commit) == 2
        proof.update(kind=kind, binding=binding, ids=ids, all_five_portrait_H=[3, 5, 10, 20, 30] if kind == 'portrait' else None,
            timings={k: v['elapsed_seconds'] for k, v in measures.items()}, clean_timing=clean,
            speedup=measures['serial']['elapsed_seconds'] / measures['parallel']['elapsed_seconds'] if clean else None,
            worker_peak_private_commit=peak, parent_private_commit=parent_commit,
            workers_measured=measures, dual_capacity_at_pilot_end=dual,
            existing_artifacts_unchanged=True, no_canonical_results_replaced=True)
        P.save(session / 'pilot.json', proof)
        P.save(accepted_path, dict(binding=binding, proof=P.fp(session / 'pilot.json'),
            worker_peak_private_commit=peak), exclusive=True)
        # Correct numbers alone do not override the memory caps/headroom.
        if not dual:
            P.save(fallback, dict(reason='pilot_capacity_insufficient_use_original_serial',
                evidence=P.fp(session / 'pilot.json'), binding=binding), exclusive=True)
        print(session / 'pilot.json')
        return 0

def verify_pilot(kind):
    fallback = HERE / (kind.upper() + '_SERIAL_ONLY.json')
    if fallback.exists():
        evidence = P.read(fallback)['evidence']
        if P.fp(evidence['path']) != evidence:
            raise ValueError('identity:serial_fallback_evidence_changed')
        return None
    suspended = HERE / (kind.upper() + '_PARALLEL_SUSPENDED.json')
    if suspended.exists():
        evidence = P.read(suspended)['evidence']
        if P.fp(evidence['path']) != evidence:
            raise ValueError('identity:suspended_evidence_changed')
        return None
    value = P.read(HERE / (kind.upper() + '_PILOT_ACCEPTED.json'))
    if (P.fp(value['proof']['path']) != value['proof'] or not P.read(value['proof']['path'])['accepted']
            or value['binding']['release'] != P.fp(HERE / 'RELEASE.json')):
        raise ValueError('identity:matching_real_pilot_required')
    return value

def stage_run(stage):
    verify(require_install=True)
    O, roles, K, I, Portrait = native()
    kind = 'mine' if stage == 'mine' else 'portrait'
    with O.entry('R71-A-' + stage, heavy=True):
        O.wait()
        plan, records = plan_check(roles)
        calculation_check(K)
        accepted = verify_pilot(kind)
        root, _ = roots(kind)
        if stage != 'mine' and any(not (APP / 'runs/mine' / r['name'] / 'result.json').exists() for r in records):
            raise ValueError('identity:all_A_mine_results_required_before_portrait')
        if stage == 'pass2' and any(not terminal(root, r['name'], 'pass1').exists() for r in records):
            raise ValueError('identity:all_A_pass1_required_before_pass2')
        before = P.preserved(root, plan['selected_ids'])
        original_terminals = {r['name'] for r in records if terminal(root, r['name'], stage).exists()}
        original_metrics = {r['name'] for r in records if (root / r['name'] / 'r72_turnover.json').exists()}
        for r in records:
            if stage == 'mine' and terminal(root, r['name'], stage).exists():
                old = P.read(terminal(root, r['name'], stage))
                if roles.record_identity(old['record']) != roles.record_identity(r):
                    raise ValueError('identity:existing_factor_record_changed:' + r['name'])
        def complete(r):
            return terminal(root, r['name'], stage).exists() and (stage != 'mine'
                or (root / r['name'] / 'r72_turnover.json').exists())
        pending = [r['name'] for r in records if not complete(r)]
        session = HERE / 'sessions' / (datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f') + '_' + stage)
        session.mkdir(parents=True, exist_ok=False)
        native_proof_init(O, K, APP / 'runs/mine')
        memory = memory_status()
        parent_commit = parent_memory()['private_commit']
        count = P.capacity(memory['available'], memory['commit_available'],
                           accepted['worker_peak_private_commit'], parent_commit) if accepted else 1
        if count == 0:
            P.save(session / 'result.json', dict(status='memory_wait', memory=memory))
            return 2
        suspended = HERE / (kind.upper() + '_PARALLEL_SUSPENDED.json')
        if suspended.exists():
            count = 1
        code = 0
        value = None
        try:
            if pending:
                if accepted is None or count == 1:
                    # Keep the exact original serial path when dual is unqualified.
                    if stage == 'mine':
                        execute_units(roles, K, Portrait, records, root, stage)
                    else:
                        Portrait.run(root, records, int(stage[-1]))
                else:
                    value = group(O, session / 'workers', root, pending, count, kind, stage)
                    code, category = group_status(value)
                    if code == 4 and category in ('technical', 'resource'):
                        P.save(suspended, dict(reason=category, evidence=P.fp(session / 'workers/result.json'),
                            next_run_uses_original_serial=True))
        except K.E.WindowEnd:
            code = 20
        finally:
            P.assert_preserved(before)
        done = [r for r in records if complete(r)]
        if code == 0 and len(done) != len(records):
            raise ValueError('identity:successful_workers_missing_terminals')
        # No worker may produce these shared receipts/merge/table files.
        if stage == 'mine':
            new_results = sum(terminal(root, r['name'], stage).exists() and r['name'] not in original_terminals for r in records)
            new_metrics = sum((root / r['name'] / 'r72_turnover.json').exists() and r['name'] not in original_metrics for r in records)
            P.save(APP / 'runs/A_continue.json', dict(calculated=new_results,
                reused=len(original_terminals), R72_descriptors_added=new_metrics,
                phase='A', requested=len(records), expected_total=len(plan['records']),
                missing=[r['name'] for r in plan['records'] if r['name'] not in plan['selected_ids']],
                calibration=O.calibration_state(), claims_effectiveness=False,
                shard_execution=dict(session=str(session), workers=count, partial=code != 0)))
        elif code == 0:
            n = int(stage[-1])
            P.save(root / ('pass' + str(n) + '_summary.json'), dict(records=[P.fp(terminal(root, r['name'], stage)) for r in records],
                H=list(Portrait.PASSES[n]), selection_input=False))
            if n == 2:
                Portrait.merge(root, records)
        P.save(session / 'result.json', dict(exit_code=code, stage=stage, requested=len(records), completed=len(done),
            pending=len(records) - len(done), workers=count, reused=len(records) - len(pending),
            existing_artifacts_unchanged=True, calculation_contract=P.fp(APP / 'CALCULATION_CONTRACT.json'),
            worker_result=P.fp(session / 'workers/result.json') if value else None,
            serial_fallback=accepted is None or count == 1))
        print(session / 'result.json')
        return code

def build_table(phase='A'):
    verify(require_install=True)
    O, roles, K, I, Portrait = native()
    with O.entry('R71-' + phase + '-tables', heavy=phase == 'B'):
        plan, records = plan_check(roles)
        calculation_check(K)
        if phase == 'B':
            O.mixed().install()
            records = [r for r in I.catalog() if r['available'] and r.get('discovery') is not False]
        for r in records:
            if not (APP / 'runs/portrait_r64' / r['name'] / 'result.json').exists():
                raise ValueError('identity:A_portrait_not_complete')
        import r72, role_tables as T, role_logic as Logic
        for r in records:
            r72.metric(roles, K, I, Portrait.V, r, APP / 'runs/mine')
        all_records = plan['records'] if phase == 'A' else I.catalog()
        w2, full = r72.install_view(K, T, APP / 'runs/mine', HERE)
        # Descriptor source identity must match each actual A/B binding.
        metrics = {r['name']: P.read(APP / 'runs/mine' / r['name'] / 'r72_turnover.json') for r in records}
        results = {r['name']: P.read(APP / 'runs/mine' / r['name'] / 'result.json') for r in records}
        expectation = r72.expected_false_passes(all_records, results, metrics, w2, Logic)
        table_root = APP / ('role_tables_v0' if phase == 'A' else 'role_tables_v1')
        roles.build_tables(all_records, phase)
        manifest_path = table_root / 'manifest.json'
        manifest = P.read(manifest_path)
        manifest.update(R72=dict(citation_allowed=True, authority=P.fp(HERE / 'R72_RULING.md'),
            clarification=P.fp(HERE / 'R72_USER_CLARIFICATION.md'),
            thresholds_W2=P.fp(HERE / 'R72_THRESHOLDS_W2.json'),
            thresholds_FULL=P.fp(HERE / 'R72_THRESHOLDS_FULL.json'),
            slow_null_W2_excludes_R4=True, W3_does_not_select_R4=True,
            metrics=[P.fp(APP / 'runs/mine' / r['name'] / 'r72_turnover.json') for r in records],
            expected_false_passes_by_stratum=expectation,
            no_new_null_runs=True))
        P.save(manifest_path, manifest)
        P.save(HERE / ('TABLE0_RECEIPT.json' if phase == 'A' else 'TABLE1_RECEIPT.json'), dict(manifest=P.fp(manifest_path),
            release=P.fp(HERE / 'RELEASE.json'), calibration=O.calibration_state(), claims_effectiveness=False))
        return 0

def cold_verify():
    verify()
    O, roles, K, I, Portrait = native()
    import run_mine, reuse_previous
    plan, records = plan_check(roles)
    calculation_check(K)
    P.portrait_worker_function(Portrait.run)
    print('verified_actual_worker_imports; A=' + str(len(records)) + '; no_business_values; no_queue')
    return 0
