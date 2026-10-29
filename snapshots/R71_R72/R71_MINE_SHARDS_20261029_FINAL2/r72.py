"""R72 descriptive turnover / slow-null gate; R62 W2 selection is preserved."""
from pathlib import Path
import csv, io, json
import numpy as np
import primitives71 as P

def q95(values):
    if not values or not np.isfinite(values).all():
        raise ValueError('R72_finite_nonempty_distribution_required')
    return float(np.quantile(values, .95, method='linear'))

def null_context(root):
    """Only already computed N1 cells. No market call, re-evaluation or trials."""
    root = Path(root)
    summary = P.read(root / 'summary.json')
    if summary.get('completed') != 360 or summary.get('requested') != 360:
        raise ValueError('R72_completed_360_calibration_required')
    sources = {Path(v['path']).parent.name: v for v in summary['records']}
    rows = []
    for i in range(100):
        receipt = sources['N1_' + str(i).zfill(3)]
        if P.fp(receipt['path']) != receipt:
            raise ValueError('identity:R72_N1_raw_changed')
        rows.append(P.read(receipt['path']))
    thresholds, full = {}, {}
    for mode in ('K10', 'K30'):
        thresholds[mode] = dict(by_H={}, quantile='numpy linear q=.95', window='W2', fee_per_side=.0015,
            comparison='same mode and same real-factor W2-selected H; all100 N1; no return-based subset')
        full[mode] = dict(by_H={}, window='W3', fee_per_side=.0015,
            scope='description only; same-H existing observations; incomplete coverage remains explicit')
        for h in (3, 5, 7, 10, 15, 20, 30):
            w2, w3 = [], []
            for r in rows:
                paid = r['versions']['paid']
                observed = [c['worst_phase_excess'] for c in paid['cells'] if c['window'] == 'W2'
                            and c['mode'] == mode and c['H'] == h and not c['stress']]
                if len(observed) != 1:
                    raise ValueError('R72_each_N1_same_H_W2_cell_required')
                w2.extend(observed)
                observed = [c['worst_phase_excess'] for c in paid['cells'] if c['window'] == 'W3'
                            and c['mode'] == mode and c['H'] == h and not c['stress']]
                if len(observed) > 1:
                    raise ValueError('R72_duplicate_N1_W3_cell')
                w3.extend(observed)
            thresholds[mode]['by_H'][str(h)] = dict(p95=q95(w2), n=len(w2), input_values=w2)
            full[mode]['by_H'][str(h)] = dict(p95=q95(w3) if w3 else None,
                n=len(w3), absent=100 - len(w3), input_values=w3, missing_not_zero_filled=True)
    bounds = {}
    for mode in ('K10', 'K30', 'wide50', 'exclude10', 'exclude20'):
        value = summary['turnover_context'][mode + '_N1']['real60_quintile_bounds']
        if value is None or len(value) != 4:
            raise ValueError('R72_real60_actual_H20_boundaries_required')
        bounds[mode] = value
    rates = []
    for mode in bounds:
        for bucket in range(1, 6):
            values = [x for x in summary['strata'] if x['mode'] == mode and x['version'] == 'paid'
                      and x['turnover_quintile'] == bucket]
            n, passed = sum(x['n'] for x in values), sum(x['passed'] for x in values)
            rates.append(dict(mode=mode, turnover_quintile=bucket, n=n, passed=passed,
                              empirical_rate=passed / n if n else None))
    common = dict(authority='R-20261029-72', summary=P.fp(root / 'summary.json'),
        sources=[sources['N1_' + str(i).zfill(3)] for i in range(100)],
        bounds=bounds, null_rates=rates, actual_turnover_metric='W2 zero_fee H20 daily_gross mean includes initial entry; ties_right',
        citation_allowed=True, citation_authority='R72 supersedes raw summary citation_allowed=false',
        new_null_runs=0)
    return dict(common, thresholds=thresholds, selection_allowed=True, uses_W3=False), dict(
        common, thresholds=full, selection_allowed=False, uses_W3=True)

def metric(roles, K, I, Trace, record, root):
    path = Path(root) / record['name'] / 'r72_turnover.json'
    identity = roles.record_identity(record)
    if path.exists():
        old = P.read(path)
        if old['record'] != identity:
            raise ValueError('identity:R72_turnover_factor_changed')
        return old
    K.wait()
    dates, codes, market, _ = K.market(*I.WINDOWS['W2'])
    score, missing = I.aligned(record, 'W2', dates, codes)
    if missing:
        raise ValueError('R72_eligible_factor_score_missing:' + record['name'])
    modes = {}
    for mode in K.C61.MODES:
        K.wait()
        target = K.C61.targets(score, market['pool'], mode)
        actual, _ = Trace.simulate_kind(dates, market, target, 20, K.C61.kind(mode), 0, checkpoint=K.wait)
        modes[mode] = float(actual['daily_gross_turnover'].mean())
        del actual, target
    result = dict(record=identity, modes=modes, window='W2', H=20, fee=0,
        metric='daily_gross_turnover averaged across dates and phases; includes initial entry',
        source=P.fp(Path(Trace.__file__)), source_manifest=P.fp(K.BASE.parents[1] / 'data_release/mvp_201506_2023_v2/manifest.json'),
        return_values_reported=False, selection_return_recomputed=False)
    K.save(path, result)
    return result

def quintiles(metric_value, context):
    if not metric_value:
        return {}
    return {m: int(np.searchsorted(context['bounds'][m], v, side='right')) + 1
            for m, v in metric_value['modes'].items()}

def overlap(result, buckets, context, window):
    out = {}
    for mode in ('K10', 'K30'):
        h = result.get('selected_H', {}).get('W2', {}).get(mode, {}).get('H')
        if buckets.get(mode) != 1 or h is None:
            continue
        threshold = context['thresholds'][mode].get('by_H', {}).get(str(h),
            context['thresholds'][mode]).get('p95')
        candidates = [c for c in result.get('cells', []) if c['window'] == window and c['mode'] == mode
                      and c['H'] == h and c['fee_per_side'] == .0015]
        if len(candidates) != 1 or threshold is None:
            out[mode] = dict(overlap=None, reason='missing_existing_selected_H_cell_or_null_threshold')
            continue
        # Extra gate applies only to modes that passed their unchanged W2 rules.
        w2cells = [c for c in result.get('cells', []) if c['window'] == 'W2' and c['mode'] == mode
                   and c['H'] == h and c['fee_per_side'] in (.0015, .003)]
        normal = [c for c in w2cells if c['fee_per_side'] == .0015]
        stress = [c for c in w2cells if c['fee_per_side'] == .003]
        passed = bool(len(normal) == len(stress) == 1 and normal[0]['worst_phase_excess'] > 0
            and normal[0]['worst_size_matched_excess'] > 0 and stress[0]['worst_phase_excess'] > 0)
        if not passed:
            continue
        value = candidates[0]['worst_phase_excess']
        out[mode] = dict(H=h, worst_phase_excess=value, N1_paid_p95=threshold,
                         overlap=not value > threshold, strict_greater_required=True)
    return out

def add_rows(rows, results, metrics, w2, full, descriptive=False):
    output = []
    for row in rows:
        row = dict(row)
        name = row['factor']
        buckets = quintiles(metrics.get(name), w2)
        gate = overlap(results.get(name, {}), buckets, w2, 'W2')
        slow = any(v['overlap'] is True for v in gate.values())
        row['turnover_quintile'] = json.dumps(buckets, sort_keys=True, separators=(',', ':'))
        row['slow_null_overlap'] = json.dumps(slow)
        details = json.loads(row['details'])
        details['R72'] = dict(buckets=buckets, W2_N1_gate=gate, metric='W2 zero_fee H20 actual daily gross turnover',
                             original_status=row['status'], R4_excluded=slow)
        if slow and row['status'] == 'evaluated':
            row['status'] = 'slow_null_overlap'
        if descriptive:
            w3 = overlap(results.get(name, {}), buckets, full, 'W3')
            w3flag = True if any(v['overlap'] is True for v in w3.values()) else None if any(v['overlap'] is None for v in w3.values()) else False
            row['slow_null_overlap_W3'] = json.dumps(w3flag)
            details['R72_W3_description_only'] = w3
        row['details'] = json.dumps(details, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        output.append(row)
    return output

def expected_false_passes(records, results, metrics, context, Logic):
    out = []
    for rate in context['null_rates']:
        mode, bucket = rate['mode'], rate['turnover_quintile']
        names = [r['name'] for r in records if quintiles(metrics.get(r['name']), context).get(mode) == bucket]
        actual = sum(Logic.window_pass(results.get(n, {}), 'W2', mode)[0] is True for n in names)
        indexed = {r['name']: r for r in records}
        original_selection_passed = adjusted_selection_passed = 0
        for name in names:
            record = indexed[name]
            required = ('W2',) if record.get('price_volume', True) or record.get('selection_scope') == 'W2-only' else ('W0', 'W2')
            passed = all(Logic.window_pass(results.get(name, {}), w, mode)[0] is True for w in required)
            original_selection_passed += int(passed)
            gate = overlap(results.get(name, {}), quintiles(metrics.get(name), context), context, 'W2')
            adjusted_selection_passed += int(passed and not any(x['overlap'] is True for x in gate.values()))
        out.append(dict(rate, real_factors=len(names), actual_original_W2_passed=actual,
                        actual_original_selection_passed=original_selection_passed,
                        actual_after_R72_slow_null_gate=adjusted_selection_passed,
                        expected_false_passes=rate['empirical_rate'] * len(names) if rate['empirical_rate'] is not None else None,
                        null_rate_criterion='existing R61b paid W2+W3 screen; not a calibrated p-value for R62 W2-only selection',
                        scope='descriptive pooled paid null rate; empty stratum remains null; not an independent-factor significance claim'))
    return out

def install_view(K, T, metrics_root, context_root):
    """In-memory extension of original table builder, no original source edits."""
    w2 = P.read(Path(context_root) / 'R72_THRESHOLDS_W2.json')
    full = P.read(Path(context_root) / 'R72_THRESHOLDS_FULL.json')
    original_rows, original_encode, original_build = T.rows, T.encode, T.build
    extra = ['turnover_quintile', 'slow_null_overlap']
    def rows(records, results, full=False, portraits=None):
        metrics = {}
        for r in records:
            path = Path(metrics_root) / r['name'] / 'r72_turnover.json'
            if path.exists():
                metrics[r['name']] = P.read(path)
        return add_rows(original_rows(records, results, full, portraits), results, metrics, w2,
                        P.read(Path(context_root) / 'R72_THRESHOLDS_FULL.json'), full)
    def encode(records, results, full=False, portraits=None):
        text = io.StringIO(newline='')
        columns = T.COLUMNS + (['decile_shape_W3', 'decay_shape_W3', 'median_phase_excess_W3'] if full else [])
        columns += extra + (['slow_null_overlap_W3'] if full else [])
        writer = csv.DictWriter(text, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows(records, results, full, portraits))
        return text.getvalue().encode('utf-8')
    T.rows, T.encode = rows, encode
    return w2, full
