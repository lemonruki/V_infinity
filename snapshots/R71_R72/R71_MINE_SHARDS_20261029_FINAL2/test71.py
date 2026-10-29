from pathlib import Path
import ast, copy, hashlib, inspect, json, os, subprocess, sys, tempfile, types, unittest, contextlib
from unittest.mock import patch
import numpy as np
import primitives71 as P
import runtime71 as R
import r72
import owned_job71 as Owned

def run(root, records, pass_no):
    receipts = []
    for r in records:
        receipts.append(r)
    K.save(root / f'pass{pass_no}_summary.json', dict(records=receipts))
    if pass_no == 2: merge(root, records)

class PrimitiveTests(unittest.TestCase):
    def test_01_partition(self):
        a, b = P.partition(list(range(437)), 2)
        self.assertEqual(len(a) + len(b), 437)
        self.assertFalse(set(a) & set(b))
    def test_02_invalid_partition(self):
        for ids, count in [(['x', 'x'], 2), (['x'], 3), (['x'], 0)]:
            with self.assertRaises(ValueError): P.partition(ids, count)
    def test_03_memory_5_boundary(self):
        self.assertEqual(P.capacity(5 * P.GIB - 1, 20 * P.GIB, P.GIB, 0), 0)
        self.assertEqual(P.capacity(5 * P.GIB, 20 * P.GIB, P.GIB, 0), 1)
    def test_04_memory_6_boundary(self):
        self.assertEqual(P.capacity(6 * P.GIB - 1, 20 * P.GIB, P.GIB, 0), 1)
        self.assertEqual(P.capacity(6 * P.GIB, 20 * P.GIB, P.GIB, 0), 2)
    def test_05_job_combined_budget(self):
        self.assertEqual(P.capacity(12 * P.GIB, 12 * P.GIB, 2 * P.GIB, 0), 1)
        self.assertEqual(P.capacity(12 * P.GIB, 12 * P.GIB, int(2.6 * P.GIB), 0), 1)
    def test_06_parent_commit_and_system_commit(self):
        self.assertEqual(P.capacity(6 * P.GIB, 6 * P.GIB, int(1.5 * P.GIB), 2 * P.GIB), 1)
        self.assertEqual(P.capacity(12 * P.GIB, 2 * P.GIB, P.GIB, 0), 1)
    def test_07_parent_lease_exact(self):
        lock = dict(item='R71-A-mine', pid=13, token='a')
        req = dict(lease_item='R71-A-mine', parent_pid=13, parent_token='a')
        P.validate_lease(lock, req, 13)
        for other in (12, 14):
            with self.assertRaises(ValueError): P.validate_lease(lock, req, other)
    def test_08_foreign_lease_rejected(self):
        with self.assertRaises(ValueError):
            P.validate_lease(dict(item='R66-A-continue', pid=1, token='a'),
                             dict(lease_item='R66-A-continue', parent_pid=1, parent_token='a'), 1)
    def test_09_atomic_and_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.json'
            P.save(path, {'x': 1}, exclusive=True)
            with self.assertRaises(FileExistsError): P.save(path, {'x': 2}, exclusive=True)
            self.assertEqual(P.read(path), {'x': 1})
            P.save(path, {'x': 3})
            self.assertEqual(P.read(path), {'x': 3})
    def test_10_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'a/result.json'
            P.save(p, {'x': 1})
            before = P.preserved(d, ['a'])
            P.save(Path(d) / 'b/result.json', {'x': 2})
            P.assert_preserved(before)
            P.save(p, {'x': 4})
            with self.assertRaises(ValueError): P.assert_preserved(before)
    def test_11_discrete_comparison(self):
        P.compare_value({'H': 5, 'x': .1}, {'H': 5, 'x': .1 + 1e-14})
        for a, b in [(True, 1), (5, 5.), ({'H': 5}, {'H': 20}), ([1], [1, 2])]:
            with self.assertRaises(ValueError): P.compare_value(a, b)
    def test_12_bad_float_rejected(self):
        for b in (.1 + 1e-8, float('nan')):
            with self.assertRaises(ValueError): P.compare_value(.1, b)
    def test_13_npz_arrays_not_zip_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a.npz', Path(d) / 'b.npz'
            np.savez_compressed(a, x=np.array([1., np.nan]), codes=np.array(['a', 'b']))
            np.savez(b, x=np.array([1., np.nan]), codes=np.array(['a', 'b']))
            stats = dict(numbers=0, max_abs_error=0.)
            P.compare_npz(a, b, stats)
            self.assertEqual(stats['max_abs_error'], 0)
    def test_14_npz_masks_and_axes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a.npz', Path(d) / 'b.npz'
            np.savez(a, x=np.array([1., np.nan]))
            for value in (np.array([1., 2.]), np.array([1.]), np.array([1, 2])):
                np.savez(b, x=value)
                with self.assertRaises(ValueError): P.compare_npz(a, b, dict(numbers=0, max_abs_error=0.))
    def test_15_embedded_fingerprint_validation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.json'
            P.save(path, {'x': 1})
            value = P.fp(path)
            self.assertEqual(P.normalized_json(value, d), {'pilot_artifact': 'x.json'})
            P.save(path, {'x': 2})
            with self.assertRaises(ValueError): P.normalized_json(value, d)
    def test_16_missing_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a', Path(d) / 'b'
            P.save(a / 'result.json', {})
            with self.assertRaises(ValueError): P.compare_artifacts(a, b)
    def test_17_portrait_global_tail_removed_only(self):
        fn = P.portrait_worker_function(run)
        self.assertIsNone(fn(Path('unused'), ['a'], 2))
        with self.assertRaises(ValueError): P.portrait_worker_function(lambda: 1)
    def test_18_actual_portrait_ast_guard(self):
        source = (R.APP / 'portrait64.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'run')
        self.assertEqual(len(fn.body[-1].body), 1)
        self.assertEqual(ast.unparse(fn.body[-1].body[0]), 'merge(root, records)')
    def test_19_resource_classification(self):
        self.assertEqual(P.classify(MemoryError()), 'resource')
        self.assertEqual(P.classify(ValueError('identity:test')), 'identity')
        self.assertEqual(P.classify(ValueError('comparison:test')), 'calculation')
        self.assertEqual(P.classify(ValueError('R64_Fraction_difference')), 'calculation')
        self.assertEqual(P.classify(ImportError('other')), 'technical')
    def test_20_missing_receipt_not_success(self):
        self.assertEqual(R.group_status(dict(exit_codes=[0], receipts=[None])), (4, 'technical'))
    def test_21_pause_is_not_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.json'
            P.save(p, dict(category='window_or_drain'))
            self.assertEqual(R.group_status(dict(exit_codes=[20], receipts=[P.fp(p)])), (20, 'window_or_drain'))
    def test_22_no_identity_downgrade(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.json'
            P.save(p, dict(category='identity'))
            self.assertEqual(R.group_status(dict(exit_codes=[4], receipts=[P.fp(p)])), (4, 'identity'))
    def test_23_old_assemblers_guard_before_write(self):
        for name, pattern in [('build_r66_bundle.py', 'if P.exists()'), ('issue_r66_bundle.py', "if (P/'RELEASE.json').exists()")]:
            text = (R.BASE / name).read_text(encoding='utf-8')
            self.assertLess(text.index(pattern), text.index('def fp('))
    def test_24_real_job_limits_and_memory_counters(self):
        J = R.job_library()
        m = R.memory_status()
        self.assertGreater(m['available'], 0)
        self.assertGreater(R.parent_memory()['private_commit'], 0)
        with contextlib.ExitStack() as stack, J.Job() as job:
            self.assertEqual(job.stats()['process_commit_cap'], int(2.5 * P.GIB))
            self.assertEqual(job.stats()['job_commit_cap'], 4 * P.GIB)
            self.assertEqual(R.job_active_processes(job), 0)
    def test_37_zero_exit_missing_terminal_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.json'
            P.save(p, dict(category=None, assigned=['a', 'b'], completed=['a']))
            self.assertEqual(R.group_status(dict(exit_codes=[0], receipts=[P.fp(p)])), (4, 'identity'))
    def test_38_completed_receipt_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.json'
            P.save(p, dict(category=None, assigned=['a'], completed=['a']))
            self.assertEqual(R.group_status(dict(exit_codes=[0], receipts=[P.fp(p)])), (0, None))
    def test_41_pause_requires_whole_latest_A_session(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            P.save(root / 'role_sessions/001/receipt.json', dict(status='paused_resume_same_step', phase='A', step='continue'))
            P.save(root / 'role_sessions/001/completion.json', dict(exit_code=20))
            with patch.object(R, 'NATIVE', root):
                self.assertIn('completion', R.paused_chain())
                (root / 'role_sessions/002').mkdir()
                with self.assertRaises(FileExistsError): R.paused_chain()
                P.save(root / 'role_sessions/002/receipt.json', dict(status='paused_resume_same_step', phase='B', step='continue'))
                P.save(root / 'role_sessions/002/completion.json', dict(exit_code=20))
                with self.assertRaises(ValueError): R.paused_chain()
    def test_42_assembler_existing_version_actually_refused(self):
        plan_before = P.fp(R.HERE / 'PLAN.json')
        result = subprocess.run([sys.executable, '-B', str(R.BASE / 'build_r71_shards.py')], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'R71_existing_version_refused', result.stderr)
        self.assertEqual(P.fp(R.HERE / 'PLAN.json'), plan_before)
    def test_44_actual_venv_parent_bridge_and_subtree_memory(self):
        J = R.job_library()
        with tempfile.TemporaryDirectory() as d, Owned.named_job(J) as job:
            root = Path(d)
            request = root / 'request.json'
            P.save(request, dict(parent_pid=os.getpid(), job_name=job.name))
            with (root / 'out.log').open('xb') as out, (root / 'err.log').open('xb') as err:
                child = job.spawn([sys.executable, '-B', '-X', 'utf8', str(R.HERE / 'owned_probe71.py'),
                                   str(request), str(root / 'result.json')], stdout=out, stderr=err)
                monitor = Owned.TreeMonitor(J, job, [child.pid])
                try:
                    while child.poll() is None:
                        monitor.sample()
                        R.time.sleep(.05)
                    self.assertEqual(child.returncode, 0, (root / 'err.log').read_text(encoding='utf-8'))
                    self.assertGreaterEqual(monitor.peaks[0]['peak_private_commit'], 64 * 1024 ** 2)
                    value = P.read(root / 'result.json')
                    self.assertEqual(value['parent'], os.getpid())
                    self.assertIn(value['actual_pid'], monitor.peaks[0]['observed_pids'])
                finally:
                    monitor.close()
                label = 'strict' if sys.warnoptions else 'normal'
                P.save(R.HERE / 'acceptance' / (label + '_owned_bridge.json'), dict(probe=value,
                    wrapper_pid=child.pid, subtree_peak=monitor.peaks[0], job=job.stats(),
                    active_processes=R.job_active_processes(job), global_queue_acquired=False))

def row_result(value=.3, w3=.4):
    return dict(selected_H={'W2': {'K10': {'H': 5}}}, cells=[
        dict(window='W2', mode='K10', H=5, fee_per_side=.0015, worst_phase_excess=value, worst_size_matched_excess=.2),
        dict(window='W2', mode='K10', H=5, fee_per_side=.003, worst_phase_excess=.2),
        dict(window='W3', mode='K10', H=5, fee_per_side=.0015, worst_phase_excess=w3)])

class R72Tests(unittest.TestCase):
    def setUp(self):
        self.context = dict(bounds={m: [.01, .03, .06, .1] for m in ('K10', 'K30', 'wide50', 'exclude10', 'exclude20')},
                            thresholds={m: dict(p95=.2) for m in ('K10', 'K30')})
        self.base = [dict(factor='a', status='evaluated', details='{}')]
        self.metric = {'a': {'modes': dict(K10=.005)}}
    def test_25_q95_fixed_linear(self):
        self.assertAlmostEqual(r72.q95(list(range(100))), 94.05)
    def test_26_equal_threshold_does_not_pass(self):
        actual = r72.overlap(row_result(.2), dict(K10=1), self.context, 'W2')
        self.assertTrue(actual['K10']['overlap'])
    def test_27_above_threshold_passes(self):
        self.assertFalse(r72.overlap(row_result(.20001), dict(K10=1), self.context, 'W2')['K10']['overlap'])
    def test_28_only_bottom_quintile(self):
        self.assertEqual(r72.overlap(row_result(.1), dict(K10=2), self.context, 'W2'), {})
    def test_29_no_original_gate_no_extra_filter(self):
        r = row_result(.1)
        r['cells'][1]['worst_phase_excess'] = -.2
        self.assertEqual(r72.overlap(r, dict(K10=1), self.context, 'W2'), {})
    def test_30_ties_right(self):
        self.assertEqual(r72.quintiles(dict(modes=dict(K10=.01)), self.context)['K10'], 2)
    def test_31_slow_status_excluded_by_unchanged_R4(self):
        rows = r72.add_rows(self.base, {'a': row_result(.1)}, self.metric, self.context, self.context)
        self.assertEqual(rows[0]['status'], 'slow_null_overlap')
        self.assertEqual(rows[0]['slow_null_overlap'], 'true')
        self.assertFalse(rows[0]['status'] == 'evaluated')
    def test_32_W3_cannot_change_W2_rows(self):
        a = r72.add_rows(self.base, {'a': row_result(.3, -.9)}, self.metric, self.context, self.context)
        full = copy.deepcopy(self.context)
        full['thresholds']['K10']['p95'] = 99.
        b = r72.add_rows(self.base, {'a': row_result(.3, 10.)}, self.metric, self.context, full)
        self.assertEqual(a, b)
        self.assertNotIn('W3', a[0]['details'])
    def test_33_full_flag_only_descriptive(self):
        a = r72.add_rows(self.base, {'a': row_result(.3, -.9)}, self.metric, self.context, self.context, True)
        self.assertEqual(a[0]['status'], 'evaluated')
        self.assertEqual(a[0]['slow_null_overlap_W3'], 'true')
    def test_34_expected_false_passes(self):
        context = dict(self.context, null_rates=[dict(mode='K10', turnover_quintile=1, n=100, passed=8, empirical_rate=.08)])
        logic = types.SimpleNamespace(window_pass=lambda *x: (True, 5, {}))
        out = r72.expected_false_passes([dict(name='a')], {'a': row_result()}, self.metric, context, logic)
        self.assertEqual(out[0]['real_factors'], 1)
        self.assertEqual(out[0]['expected_false_passes'], .08)
    def test_35_empty_null_stratum_is_null(self):
        context = dict(self.context, null_rates=[dict(mode='K10', turnover_quintile=1, n=0, passed=0, empirical_rate=None)])
        logic = types.SimpleNamespace(window_pass=lambda *x: (True, 5, {}))
        self.assertIsNone(r72.expected_false_passes([dict(name='a')], {}, self.metric, context, logic)[0]['expected_false_passes'])
    def test_39_same_H_threshold_only(self):
        context = copy.deepcopy(self.context)
        context['thresholds']['K10'] = dict(by_H={'5': dict(p95=.1), '20': dict(p95=.9)})
        value = r72.overlap(row_result(.2), dict(K10=1), context, 'W2')
        self.assertFalse(value['K10']['overlap'])
    def test_40_unknown_W3_stays_unknown(self):
        context = copy.deepcopy(self.context)
        context['thresholds']['K10']['p95'] = None
        rows = r72.add_rows(self.base, {'a': row_result(.3)}, self.metric, self.context, context, True)
        self.assertEqual(rows[0]['slow_null_overlap_W3'], 'null')
    def test_43_actual_CSV_extension_and_unchanged_R4_reader(self):
        O, roles, K, I, Portrait = R.native()
        T = R.load(R.APP / 'role_tables.py', '_r72_isolated_table_test')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result = dict(selected_H={'W2': {}}, cells=[], window_rank_signatures=dict(W2='fixed'))
            for mode in ('K10', 'K30', 'wide50', 'exclude10', 'exclude20'):
                result['selected_H']['W2'][mode] = dict(H=5)
                for w in ('W2', 'W3'):
                    for fee in (.0015, .003):
                        result['cells'].append(dict(window=w, mode=mode, H=5, fee_per_side=fee,
                            worst_phase_excess=.1, worst_size_matched_excess=.1, phase_excess=[.1] * 5))
            record = dict(name='a', price_volume=True, selection_scope='W2', family='synthetic', available=True)
            mine = root / 'mine'
            P.save(mine / 'a/result.json', result)
            P.save(mine / 'a/r72_turnover.json', dict(modes={mode: .005 for mode in self.context['bounds']}))
            P.save(root / 'R72_THRESHOLDS_W2.json', self.context)
            P.save(root / 'R72_THRESHOLDS_FULL.json', self.context)
            P.save(root / 'app/runs/portrait_r64/result.json', dict(synthetic=True))
            P.save(root / 'RELEASE.json', dict(synthetic=True))
            with patch.object(K, 'HERE', root / 'app'), patch.object(O, 'calibration_state', return_value=dict(synthetic=True)):
                r72.install_view(K, T, mine, root)
                T.build(root / 'table', [record], mine)
                selected, identity = T.selection(root / 'table/FACTOR_ROLE_TABLE_W2.csv')
            self.assertEqual(selected[0]['status'], 'slow_null_overlap')
            self.assertIn('turnover_quintile', selected[0])
            self.assertNotIn('slow_null_overlap_W3', selected[0])
            self.assertFalse([r for r in selected if r['status'] == 'evaluated' and r['role'] in ('选股器', '双角色')])
            self.assertIn('slow_null_overlap_W3', (root / 'table/FACTOR_ROLE_TABLE_FULL.csv').read_text(encoding='utf-8'))

class NativeSyntheticTests(unittest.TestCase):
    def test_36_actual_MINE_and_five_H_portrait_process_equality(self):
        J = R.job_library()
        label = 'strict' if sys.warnoptions else 'normal'
        root = R.HERE / 'acceptance' / (label + '_synthetic_' + R.uuid.uuid4().hex)
        root.mkdir(parents=True, exist_ok=False)
        ids = ['synthetic_alpha101', 'synthetic_alpha191', 'synthetic_ties', 'synthetic_missing']
        streams, processes, peaks = [], [], []
        with contextlib.ExitStack() as stack, J.Job() as job:
            for i, group in enumerate([ids, ids[::2], ids[1::2]]):
                output = root / ('serial' if i == 0 else 'parallel')
                out = stack.enter_context((root / (str(i) + '.stdout.log')).open('xb'))
                err = stack.enter_context((root / (str(i) + '.stderr.log')).open('xb'))
                streams += [out, err]
                env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
                command = [sys.executable, '-B', '-X', 'utf8'] + (['-W', 'error'] if sys.warnoptions else [])
                p = job.spawn(command + [str(R.HERE / 'synthetic71.py'), str(output)] + group,
                              stdout=out, stderr=err, cwd=str(R.HERE), env=env)
                processes.append(p)
                if i == 0:
                    self.assertEqual(p.wait(timeout=180), 0, (root / '0.stderr.log').read_text(encoding='utf-8'))
                    peaks.append(J.process_memory(p._handle))
            for p in processes[1:]:
                self.assertEqual(p.wait(timeout=180), 0)
                peaks.append(J.process_memory(p._handle))
            job_stats = job.stats()
            for f in streams: f.close()
        proof = P.compare_artifacts(root / 'serial', root / 'parallel')
        proof.update(synthetic=True, real_business_values_read=False, real_queue_acquired=False,
                     owned_pids=[p.pid for p in processes], active_owned_children=0, job=job_stats, peaks=peaks,
                     real_PILOT_certified=False, stages=['original_roles_compute', 'original_K_evaluate', 'portrait_PASS1', 'portrait_PASS2', 'R72_turnover'])
        P.save(root / 'proof.json', proof)
        P.save(R.HERE / 'acceptance' / (label + '_synthetic_proof.json'), P.fp(root / 'proof.json'))
        for side in ('serial', 'parallel'):
            self.assertFalse((root / side / 'portrait/pass1_summary.json').exists())
            self.assertFalse((root / side / 'portrait/result.json').exists())
        self.assertLessEqual(proof['max_abs_error'], 1e-12)
        self.assertTrue(any('H30' in x['relative'] and x['relative'].endswith('.npz') for x in proof['files']))

if __name__ == '__main__':
    unittest.main(verbosity=2)
