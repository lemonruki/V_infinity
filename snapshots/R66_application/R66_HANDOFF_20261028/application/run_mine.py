"""R59 full catalog, explicit missing coverage, resumable immutable cells."""
import gc
import numpy as np
import kernel as K
import factor_inputs as I
import reuse_previous as RP

def degeneration_check(root):
    p=root/'mine_degenerations.json'
    if p.exists():
        r=K.read(p)
        if not r['accepted']:raise ValueError('mine_degenerations_failed')
        return r
    days,codes,m,_=K.market('20200101','20211231');days=days[:60];m={k:v[:60,:40] for k,v in m.items()}
    score=np.zeros_like(m['pool'],dtype=float);pool=K.V.weights(score,m['pool'],'pool');rows=[]
    for h in (3,5,7):
        base=K.V.simulate_many(days,m,pool,h,0.,1.,0,benchmark=True)['nav']
        for mode in ('exclude0','exclude100'):
            target=K.C61.targets(score,m['pool'],mode);actual,_=K.V.simulate_kind(days,m,target,h,'exclusion',0)
            expected=base if mode=='exclude0' else 1.
            error=float(abs(actual['nav']-expected).max());rows.append(dict(mode=mode,H=h,error=error,matched=error<=1e-12))
    result=dict(accepted=all(x['matched'] for x in rows),cells=rows,scope='zero fees; exclude0 equals pool; exclude100 equals cash')
    K.save(p,result)
    if not result['accepted']:raise ValueError('mine_degenerations_failed')
    return result

def run(root):
    proof=K.real_engine_proof();records=I.catalog();summary=[]
    config=dict(authority='R59_R62',family='R1-mine_and_selector_role_grid',
        factors=[dict(name=r['name'],direction=r['direction'],price_volume=r['price_volume']) for r in records],
        modes=list(K.C61.MODES),H=list(K.V.H_GRID),W3='W2_selected_H_only',
        code=K.Q.fingerprint(K.HERE/'RELEASE.json'))
    root,_=K.E.register_family(K.HERE/'trials.jsonl','R1-mine_R62',config,root)
    degeneration=degeneration_check(root)
    for r in records:
        K.wait();folder=root/r['name'];terminal=folder/'result.json'
        if terminal.exists():value=K.read(terminal)
        elif (prior:=RP.mine(r)) is not None:
            value=prior;K.save(terminal,value)
        elif not r['available'] or r.get('discovery') is False:
            value=dict(factor=r['name'],status='not_computable' if r['name'] in ('FN43','FN45') else 'pending_evidence' if not r['available'] else 'control_only',missing=r.get('missing',[]),cells=[],selected_H={})
            K.save(terminal,value)
        else:
            # Five configurations share R61's admitted accounting. Full selector
            # grids are retained so W2 fee stress is available for BOTH roles.
            value=K.evaluate(folder,I.windows(r),K.C61.MODES)
            value.update(factor=r['name'],status='computed',record=r)
            K.save(terminal,value)
        summary.append(dict(name=r['name'],status=value['status'],result=K.Q.fingerprint(terminal)))
        del value;gc.collect()
    cells=[K.read(x['result']['path']) for x in summary]
    values=[c['worst_phase_excess'] for v in cells for c in v['cells'] if c['window']=='W2' and c['fee_per_side']==.0015]
    import role_logic as L
    canonical=L.alias_map(records,{v['factor']:v for v in cells})
    unique_cells=[c for v in cells if v['factor']==canonical[v['factor']] for c in v['cells'] if c['window']=='W2' and c['fee_per_side']==.0015]
    result=dict(status='ready_for_review' if all(x['status'] in ('computed','control_only','not_computable') for x in summary) else 'partial',
        factors=len(records),computed=sum(x['status']=='computed' for x in summary),records=summary,
        unique_signed_rank_alias_groups=len({canonical[r['name']] for r in records if r.get('discovery') is not False}),
        W2_grid_cells=len(values),alias_deduplicated_W2_cells=len(unique_cells),nominal_expected_false_positives_at_5pct=len(unique_cells)*.05,
        multiple_testing_unit='factor x configuration x H; W3 report and fee stress not additional choices',
        empirical_null=K.Q.fingerprint(K.BASE/'R61/runs/null/null_summary.json'),
        null_rate_scope='R61 original W2+W3 screen; do NOT transfer its rate to R62 W2-only plus W2 double-fee selection',
        distribution={mode:K.C61.sanity([c['worst_phase_excess'] for v in cells for c in v['cells'] if c['mode']==mode and c['window']=='W2' and c['fee_per_side']==.0015]) for mode in K.C61.MODES},
        reference=proof,degenerations=degeneration,claims_effectiveness=False)
    K.save(root/'result.json',result);return result
