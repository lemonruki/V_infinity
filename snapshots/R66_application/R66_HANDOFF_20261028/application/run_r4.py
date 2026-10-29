"""R62 W2-only membership; original fourteen frozen recipe formulas reused."""
import gc,sys
import numpy as np
import pandas as pd
import kernel as K
import factor_inputs as I
import role_tables as T

def run(root):
    selected,identity=T.selection(K.ROLE_ROOT/'FACTOR_ROLE_TABLE_W2.csv');K.real_engine_proof()
    eligible=[r for r in selected if r['status']=='evaluated' and r['role'] in ('选股器','双角色')]
    aliases={}
    for r in eligible:aliases.setdefault(r['alias_group'],[]).append(r['factor'])
    names={min(v) for v in aliases.values()}
    records=[r for r in I.catalog() if r['name'] in names]
    # W2 membership is fitted on W2. W2 combined returns are in-sample; W3 is
    # untouched formal OOS. No FULL table or W3 role fields are opened here.
    config=dict(authority='R62',W2_table=identity,members=sorted(names),exact_aliases=aliases,
        score_factory=K.Q.fingerprint(K.BASE/'RESCAN_NEXT/score_factory.py'),
        component_selection='W2_table_only',H_selection='W2_only',W3='report_only',
        historical_W2_combination_performance='in_sample_membership_fit')
    root,_=K.E.register_family(K.HERE/'trials.jsonl','R4_R62',config,root)
    contract=root/'contract.json'
    if contract.exists() and K.read(contract)!=config:raise ValueError('R4_membership_changed_new_release_required')
    K.save(contract,config)
    if not records:
        K.save(root/'result.json',dict(status='no_eligible_W2_selectors',W2_table=identity,forced_combo=False));return
    sys.path.insert(0,str(K.BASE/'RESCAN_NEXT'));import score_factory as SF
    sys.path.insert(0,str(K.BASE/'R1_NEW'));import contracts as C
    reference=K.load(K.HERE/'q13_reference.py','_r62_r4_q13_reference')
    reference.C=C;reference.Q=K.Q;reference.E=K.E
    def persist(path,value):
        if path.exists():
            if K.read(path)!=value:raise ValueError('Q13_checkpoint_changed')
        else:K.save(path,value)
    reference.persist=persist
    dates,codes,m,_=K.market('20200101','20231229');parent=root/'role_selected';seen={};aliases={}
    for r in records:
        K.wait();p=parent/'rank_scores'/(r['name']+'.json')
        if p.exists():continue
        pieces=[]
        for window in ('W2','W3'):
            dd=[d for d in dates if I.WINDOWS[window][0]<=d<=I.WINDOWS[window][1]]
            a,missing=I.aligned(r,window,dd,codes)
            if missing:raise ValueError('selected_factor_score_missing:'+r['name'])
            mask=np.asarray([d in set(dd) for d in dates]);a=pd.DataFrame(np.where(m['pool'][mask],a,np.nan)).rank(axis=1,pct=True,method='average').to_numpy()
            pieces.append(a)
        score=np.concatenate(pieces).astype('float32');data=parent/'rank_scores'/(r['name']+'.npz');data.parent.mkdir(parents=True,exist_ok=True)
        with data.open('xb') as f:np.savez_compressed(f,ranks=score,dates=np.asarray(dates),codes=np.asarray(codes))
        K.save(p,dict(K.Q.fingerprint(data),W2_table=identity,direction='already_frozen_signed',source=r))
        del score,pieces;gc.collect()
    factory=SF.prepare(parent,root/'scores',dates,codes,m['hfq_close'],K.Q,K.wait);results=[]
    import recipe_reference as RR
    recipe_proof=RR.validate(parent,root/'scores',factory)
    # Portfolio semantics certified separately for five configurations. Original
    # recipe formula identity is preserved by the pinned score_factory module.
    for recipe in SF.RECIPES:
        K.wait();work=root/'recipes'/recipe;terminal=work/'result.json'
        if terminal.exists():results.append(K.read(terminal));continue
        proof=next(r for r in recipe_proof['recipes'] if r['recipe']==recipe)
        if not proof['accepted']:
            value=dict(recipe=recipe,status='insufficient_recipe_reference',reference=proof,citation_allowed=False)
            K.save(terminal,value);results.append(value);continue
        with np.load(factory[recipe]['path'],allow_pickle=False) as z:score=z['score'].astype(float)
        # Additional real Q13 trace is generated from this recipe's actual
        # scores, not from an unrelated factor/reference receipt.
        mask=np.asarray([d<='20211231' for d in dates]);days=[d for d,k in zip(dates,mask) if k]
        dd,cc,b,u,unused,_=C.market('W2')
        if days!=dd:raise ValueError('R4_Q13_actual_date_axis_changed')
        mm={k:v[mask] for k,v in m.items()};del unused
        engine=C.load_module(K.BASE/'Q10/engine.py','_r62_r4_q10');engine.Q=C.DateProxy()
        independent=C.load_module(K.BASE/'Q12/reference.py','_r62_r4_fraction')
        reference.EXPERIMENT='R4_R62_'+recipe
        gate=reference.reference_gate(work,'W2',score[mask],dd,codes,b,u,mm,K.V,engine,independent)
        del b,u,mm
        if not gate['pass_all']:raise ValueError('R4_actual_Q13_reference_failed:'+recipe)
        def windows():
            for window in ('W2','W3'):
                lo,hi=I.WINDOWS[window];mask=np.asarray([lo<=d<=hi for d in dates])
                yield window,[d for d,k in zip(dates,mask) if k],{k:v[mask] for k,v in m.items()},score[mask]
        value=K.evaluate(work,windows(),('K10','K30','wide50'))
        value.update(recipe=recipe,W2_role_table=identity,component_names=sorted(names),
            score_formula=K.Q.fingerprint(K.BASE/'RESCAN_NEXT/score_factory.py'),
            status='ready_for_review',citation_allowed=True,score_reference=proof,
            portfolio_reference=K.real_engine_proof(),Q13=gate,
            Q13_scope='five actual small traces, not full-grid daily reconciliation')
        K.save(terminal,value);results.append(value);del score;gc.collect()
    sanity={mode:K.C61.sanity([c['worst_phase_excess'] for r in results for c in r.get('cells',[]) if c['mode']==mode and c['window']=='W2' and c['fee_per_side']==.0015]) for mode in ('K10','K30','wide50')}
    K.save(root/'result.json',dict(status='ready_for_review' if all(x['status']=='ready_for_review' for x in results) else 'partial',family='R4_R62',recipes=results,W2_role_table=identity,distribution=sanity,
        formal_OOS_window='W3',full_role_table_read=False,
        score_reference=K.Q.fingerprint(root/'scores/recipe_reference.json'),
        formal_admitted=all(x.get('Q13',{}).get('pass_all',False) for x in results),
        admission_scope='actual five-phase Q13 traces plus mode/recipe-stratified gates; no efficacy claim'))
