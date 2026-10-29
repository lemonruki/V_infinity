from pathlib import Path
import json,csv
import numpy as np
def reference_gate(root,dates,codes,m,risk):
    path=root/'reference_gate.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    root.mkdir(parents=True,exist_ok=True);kernel,ref=I.pool_kernels();additional=control_reference();days=dates[:80];cc=codes[:30];mm={k:v[:80,:len(cc)] for k,v in m.items()};rr=risk[:80,:len(cc)];rows=[]
    for phase in (0,3,7,12,19):
        E.wait_slot();targets,_,scaled=schedules(days,mm['pool'],rr,phase)
        whole_zero,whole,_=schedules(days,mm['pool'],np.zeros_like(rr),phase)
        none,_,_=schedules(days,mm['pool'],np.ones_like(rr),phase)
        zero_actual=kernel.simulate(days,cc,mm,whole_zero);zero_expected=kernel.simulate(days,cc,mm,whole)
        if not kernel.differences(zero_actual,zero_expected)['matched']:raise ValueError('M1_zero_risk_not_complete_pool')
        if any(abs(float(x['nav'])-1)>1e-12 for x in kernel.simulate(days,cc,mm,none)):raise ValueError('M1_all_risk_not_cash')
        a=kernel.simulate(days,cc,mm,targets);b=ref.reference(days,cc,mm,targets);diff=kernel.differences(a,b)
        p=root/str(phase);p.mkdir(exist_ok=True)
        if not (p/'independent_reconciliation.json').exists():Q.write(p/'independent_reconciliation.json',diff)
        reference=Q.fingerprint(I.BASE/'R44/pool_reference.py');config=dict(phase=phase,monthly=True,unknown='retain',scope='first80_sessions_first30_codes')
        meta=dict(period=[days[0],days[-1]],release_manifest=Q.fingerprint(I.C.RELEASE/'manifest.json'),code_sha256=Q.fingerprint(Path(__file__))['sha256'],reference_implementation=reference,reference_sha256=reference['sha256'],reference_kind='monthly_pool_fixed_slots',config_sha256=E.config_hash(config),experiment_id='M1_fixed_pool_reference_'+str(phase),reconciliation_file=str(p/'independent_reconciliation.json'),formal=False)
        if not (p/'run_meta.json').exists():Q.write(p/'run_meta.json',meta)
        admission=I.C.admission.admission_check(p)
        ca=kernel.simulate(days,cc,mm,scaled);cb=additional.reference(days,cc,mm,scaled);cd=kernel.differences(ca,cb)
        csv_rows(p/'filtered.csv',a);csv_rows(p/'control.csv',ca)
        if not (p/'shares.csv').exists():
            with (p/'shares.csv').open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['date','code','actual_qty','reference_qty'])
                for actual,expected in zip(a,b):
                    for code in sorted(set(actual['qty'])|set(expected['qty'])):w.writerow([actual['date'],code,actual['qty'].get(code,0),expected['qty'].get(code,0)])
        rows.append(dict(phase=phase,reconciliation=diff,admission=admission,cash_control_reconciliation=cd,passed=diff['matched'] and cd['matched'] and admission['pass']))
    value=dict(passed=all(r['passed'] for r in rows),phases=rows,scope='five_small_traces_not_whole_history',cash_control_reference='private_rational_denominator_adapter_separate_from_Q13_original_reference')
    Q.write(path,value);return value
