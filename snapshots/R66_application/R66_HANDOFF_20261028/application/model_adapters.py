"""Private runtime adapters; original MF1/M1 models and sources stay on disk."""
import sys
import numpy as np
import kernel as K
import role_tables as T

def model_binding():
    import orchestration as O
    runtime=O.mixed().install()
    frozen=K.BASE/'F_NEW/FROZEN_FACTOR_MANIFEST_V1_1.json'
    return dict(frozen_features=K.Q.fingerprint(frozen),runtime=K.Q.fingerprint(K.BASE/'V21_BINDINGS_20261028/runs/calculation/FACTOR_RUNTIME_MANIFEST.json'),role_filter_applied=False,role_table_required=False)

def distribution(session,family):
    p=session/'result.json'
    if not p.exists():return
    value=K.read(p)
    if 'result' not in value:return
    src=K.Path(value['result']['path']);data=K.read(src);groups={}
    if family=='R1-new':
        for method in data['methods']:
            for cell in method['windows'].get('W2',{}).get('cells',[]):
                if cell.get('variant')=='baseline' and cell.get('fee_per_side')==.0015 and 'worst_phase_excess' in cell:
                    groups.setdefault(cell['group'],[]).append(cell['worst_phase_excess'])
    elif family=='MF1':
        for learner,windows in data['models'].items():
            for window,r in windows.items():
                for mode,cell in r.get('portfolios',{}).items():groups[learner+'_'+window+'_'+mode]=cell['phase_excess']
    else:
        for variant in data['variants']:
            for window,r in variant['windows'].items():groups[str(variant['delay'])+'_'+window]=[c['excess'] for c in r.get('cells',[])]
    K.save(session/'R60_DISTRIBUTION.json',dict(source=K.Q.fingerprint(src),modes={k:K.C61.sanity(v) for k,v in groups.items()},
        flagged_means_review_before_interpretation=True,effectiveness_claimed=False))

def mf1_sample(root,mode,score,dates,codes,b,u,market,vector):
    import portfolio as P
    if mode=='top30':return P.original_sample_gate(root,mode,score,dates,codes,b,u,market,vector)
    path=root/'reference'/'wide50_R62'/'result.json'
    if path.exists():
        old=K.read(path)
        for r in old['raw_files']:
            if K.sha(r['path'])!=r['sha256']:raise ValueError('MF1_wide_reference_raw_changed')
        return old
    path.parent.mkdir(parents=True,exist_ok=True)
    C=K.C61;rows=[];raw_files=[];n=min(80,len(dates));nc=min(30,len(codes))
    for end in sorted(set(min(n,x) for x in (40,50,60,70,80))):
        dd=dates[:end];mm={k:v[:end,:nc] for k,v in market.items()};ss=score[:end,:nc]
        w=C.targets(ss,mm['pool'],'wide50');rw=K.F.targets(ss,mm['pool'],'wide50')
        a,_=vector.simulate_kind(dd,mm,w,20,'wide',.0015,checkpoint=K.wait)
        b=np.asarray(K.F.simulate(dd,mm,rw,20,.0015,precision=24,checkpoint=K.wait),float)
        raw=path.parent/f'prefix{end}_daily.npz'
        if not raw.exists():
            with raw.open('xb') as f:np.savez_compressed(f,dates=np.asarray(dd),score=ss,actual=a['nav'],reference=b,**mm)
        raw_files.append(K.Q.fingerprint(raw))
        err=float(abs(a['nav']-b).max());rows.append(dict(sessions=end,daily_nav_error=err,matched=err<=1e-9))
    value=dict(passed=len(rows)==5 and all(r['matched'] for r in rows),cells=rows,
        scope='actual prediction first80sessions first30codes five prefixes ALL20 phases',
        reference=K.Q.fingerprint(K.BASE/'R61/fraction_ledger.py'),raw_files=raw_files,formal_full_trajectory=False)
    K.save(path,value);return value

def mf1_evaluate(root,mode,score,dates,codes,market,vector):
    p=root/(mode+'.json')
    if p.exists():return K.read(p)
    code='K30' if mode=='top30' else 'wide50';value,nav=K.C61.cell(dates,market,score,code,20,checkpoint=K.wait)
    actual,initial=vector.simulate_kind(dates,market,K.C61.targets(score,market['pool'],code),20,
        'concentrated' if mode=='top30' else 'wide',.0015,checkpoint=K.wait)
    value.update(mode=mode,H=20,all20phases_reported=True,daily_trace_scope='all actual phase NAVs',
        average_held_slots=actual['average_held_slots'].tolist(),W2_role_table=model_binding(),
        feature_filter_applied=False,denominator='fixed30_slots' if mode=='top30' else 'ALL_actual_selected_equal_weight')
    trace=root/(mode+'_daily_NAV_R62.npz');trace.parent.mkdir(parents=True,exist_ok=True)
    if not trace.exists():
        with trace.open('xb') as f:np.savez_compressed(f,dates=np.asarray(dates),actual_NAV=nav)
    value['daily_trace']=K.Q.fingerprint(trace);K.save(p,value);return value

def mf1(session):
    import orchestration as O;O.mixed().install()
    binding=model_binding();K.real_engine_proof()
    sys.path.insert(0,str(K.BASE/'MF1'))
    import run_mf1 as R
    P=R.F;C=R.C
    C.PINNED[K.BASE/'VEVAL/evaluator.py']=K.sha(K.BASE/'VEVAL/evaluator.py')
    C.PINNED[K.HERE/'model_adapters.py']=K.sha(K.HERE/'model_adapters.py')
    # Guard every other registered Q10/Q12/Q13 identity as before.
    private=K.load(K.HERE/'mf1_reference.py','_r62_mf1_reference')
    private.C=C;private.Q=R.Q;private.E=R.E;private.adapters=P.adapters;private.target=P.target
    P.original_sample_gate=private.sample_gate
    P.sample_gate=mf1_sample;P.evaluate=mf1_evaluate
    P.target=lambda score,pool,mode:K.C61.targets(score,pool,'K30' if mode=='top30' else 'wide50')
    # New source namespace/config forces explicit new family, not silent reuse
    # of pre-R53 wide accounting checkpoints or trials.
    R.HERE=K.HERE/'runs'/'MF1';R.HERE.mkdir(parents=True,exist_ok=True)
    prereg=K.BASE/'MF1/PREREG_R51_IMPLEMENTATION.md'
    target=R.HERE/prereg.name
    if not target.exists():target.write_bytes(prereg.read_bytes())
    lock=R.HERE/'W2_BINDING.json'
    if lock.exists() and K.read(lock)!=binding:raise ValueError('MF1_W2_provenance_changed')
    if not lock.exists():K.save(lock,binding)
    driver=K.load(K.HERE/'mf1_driver.py','_r62_mf1_driver')
    for name in ('D','M','P','F','Q','E','C','HERE','WINDOWS'):setattr(driver,name,getattr(R,name))
    driver.W2_BINDING=binding
    driver.K=K
    code=driver.run(session)
    distribution(session,'MF1')
    if (session/'result.json').exists():
        result=K.read(session/'result.json');p=K.Path(result['result']['path']) if 'result' in result else None
        if p:
            traces=sorted(p.parent.glob('*/W*/evaluation/reference/top30/*/run_meta.json'))
            gates=[dict(path=str(t.parent),Q13=C.admission.admission_check(t.parent)) for t in traces]
            K.save(session/'R62_ADMISSION.json',dict(W2_role_table=binding,role_filter_applied=False,
                Q13_actual_traces=gates,passed=bool(gates) and all(x['Q13']['pass'] for x in gates),
                scope='actual sampled Top30 accounting; wide independently Fraction-checked; not full-grid reconciliation'))
    return code

def r1new_cell(root,window,group,k,kind,h,score,dates,market,vector,variant='baseline',fee=.0015,cache=None):
    path=root/'cells'/f'{window}_{group}_H{h}_{variant}_fee{fee:g}.json'
    if path.exists():return K.read(path)
    K.wait();r,_=K.C61.cell(dates,market,score,group,h,fee,checkpoint=K.wait)
    actual,_=vector.simulate_kind(dates,market,K.C61.targets(score,market['pool'],group),h,kind,fee,checkpoint=K.wait)
    r.update(window=window,group=group,K=k,kind=kind,variant=variant,
        selection_eligible=window in ('W0','W2') and variant=='baseline' and fee==.0015,
        average_held_slots=actual['average_held_slots'].tolist(),formal_effectiveness_claim=False)
    K.save(path,r);return r

def r1new(session):
    import orchestration as O;O.mixed().install()
    K.real_engine_proof();sys.path.insert(0,str(K.BASE/'R1_NEW'));import run_r1_new as R
    C=R.C;C.PINNED[K.BASE/'VEVAL/evaluator.py']=K.sha(K.BASE/'VEVAL/evaluator.py')
    C.PINNED[K.HERE/'model_adapters.py']=K.sha(K.HERE/'model_adapters.py')
    R.F.cell=r1new_cell
    gate=K.load(K.HERE/'q13_reference.py','_r62_r1new_reference');gate.C=C;gate.Q=K.Q;gate.E=K.E
    gate.EXPERIMENT='R1_new_R62'
    gate.persist=R.F.persist;R.F.reference_gate=gate.reference_gate
    R.HERE=K.HERE/'runs/R1_NEW';R.HERE.mkdir(parents=True,exist_ok=True)
    code=R.run(session);distribution(session,'R1-new');return code

def m1(session):
    K.real_engine_proof();sys.path.insert(0,str(K.BASE/'M1'));import run_m1 as R
    # R60 five phases and zero/all-risk invariants are installed as an isolated
    # reference function from this package; no production or M1 source edits.
    private=K.load(K.HERE/'m1_reference.py','_r62_m1_reference');private.I=R.I;private.Q=R.Q;private.E=R.E
    private.schedules=R.P.schedules;private.control_reference=R.P.control_reference;private.csv_rows=R.P.csv_rows
    R.P.reference_gate=private.reference_gate
    R.HERE=K.HERE/'runs'/'M1';R.HERE.mkdir(parents=True,exist_ok=True)
    for name in ('RULE_POLICY.json','RULE_VERSIONS.json','PREREG_IMPLEMENTATION.md'):
        p=R.HERE/name
        if not p.exists():p.write_bytes((K.BASE/'M1'/name).read_bytes())
    code=R.run(session);distribution(session,'M1');return code
