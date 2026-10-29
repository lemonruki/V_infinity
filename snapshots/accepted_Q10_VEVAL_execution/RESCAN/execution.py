"""Research execution scaffolding: fixed trials, complete grids, checkpoints."""
from pathlib import Path
from datetime import datetime,timedelta
import csv,hashlib,importlib.util,json,os,re,time,uuid
import numpy as np
import source_adapter as A
from method_bindings import L1_MEMBERS
V=A.I.V;Q=A.Q;ROOT=Q.BASE/'RESCAN'

class WindowEnd(Exception):pass

def write_checkpoint(path,value):
    path=Path(path);stage=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    Q.write(stage,value);stage.rename(path)

def append(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(Q.json_dumps(value,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def config_hash(config):return hashlib.sha256(Q.json_dumps(config,sort_keys=True).encode()).hexdigest()

def register_family(ledger,family,config,root):
    ledger=Path(ledger);records=[json.loads(s) for s in ledger.read_text(encoding='utf-8').splitlines() if s.strip()] if ledger.exists() else []
    prior=[r for r in records if r.get('family')==family and r.get('event')=='registered'];digest=config_hash(config)
    if prior:
        if len(prior)!=1 or prior[0]['config_sha256']!=digest:raise ValueError('family_config_changed_not_a_silent_rerun')
        return Path(prior[0]['root']),False
    Path(root).mkdir(parents=True,exist_ok=False)
    append(ledger,dict(family=family,event='registered',root=str(root),at=datetime.now(Q.BJ).isoformat(),config=config,config_sha256=digest,trial_family_count=1))
    return Path(root),True

def acceptance():
    r53=Q.BASE/'R53/acceptance.py'
    if r53.exists():
        spec=importlib.util.spec_from_file_location('_r53_acceptance',r53);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        proof=module.accept_current(V,A,Q)
        if proof is not None:return proof
    paths=sorted((Q.BASE/'VEVAL/real_').glob('*/result.json'),reverse=True)
    for path in paths:
        try:r=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        references={'input_adapter':Path(A.I.__file__),'Q10_reference':Q.BASE/'Q10/engine.py','benchmark_reference':Q.BASE/'R42/run_cards.py'}
        references_match=all(r.get(key,{}).get('sha256')==Q.fingerprint(source)['sha256'] for key,source in references.items())
        if references_match and r.get('accepted') and r.get('cells_checked')==r.get('cells_matched')==20 and 0<=r.get('max_abs_diff',1)<=1e-6 and 0<=r.get('full_grid_seconds',1e9)<=60 and r.get('source',{}).get('sha256')==Q.fingerprint(Path(V.__file__))['sha256'] and r.get('release_manifest',{}).get('sha256')==A.I.MANIFEST_SHA:return Q.fingerprint(path)
    raise ValueError('V_EVAL_real20_and_speed_not_accepted_for_current_source')

def remaining_seconds(now):
    hm=now.strftime('%H:%M')
    if hm>='22:11':end=(now+timedelta(days=1)).replace(hour=8,minute=30,second=0,microsecond=0)
    elif hm<'08:30':end=now.replace(hour=8,minute=30,second=0,microsecond=0)
    else:return 0.
    blackout=now.replace(hour=23,minute=20,second=0,microsecond=0)
    if '23:20'<=hm<='23:40':return -1.
    if now<blackout<end:end=blackout
    return (end-now).total_seconds()

def wait_slot(now_fn=lambda:datetime.now(Q.BJ),memory_fn=None,sleep_fn=time.sleep,minimum=60):
    while True:
        remaining=remaining_seconds(now_fn())
        if remaining==0:raise WindowEnd('night_ends_resume_next_night')
        # Q.entry reserves memory ONCE before input allocation. Requiring the
        # same free 6GiB after our own arrays load would deadlock the job.
        if remaining<minimum or (memory_fn is not None and memory_fn()<6*1024**3):sleep_fn(30);continue
        return

def pick_h(grid,values):
    path=Q.ROOT/'review/rule_audit151/f_pick_h_regression.py'
    spec=importlib.util.spec_from_file_location('_rescan_pick_h_factory',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.load_reference()(list(grid),values)

def bottom_mask(values,pool,count=None,fraction=None):
    import pandas as pd
    if (count is None)==(fraction is None):raise ValueError('exactly_one_bottom_definition')
    valid=pool&np.isfinite(values)
    if fraction is not None:
        # Preserve average-rank percentile ties; do not arbitrarily flag 10% ties.
        ranks=pd.DataFrame(np.where(valid,values,np.nan)).rank(axis=1,pct=True,method='average').to_numpy()
        return np.isfinite(ranks)&(ranks<=fraction)
    out=np.zeros_like(pool,dtype=bool)
    for i,row in enumerate(values):
        ids=np.flatnonzero(valid[i]);out[i,ids[np.argsort(row[ids],kind='stable')[:count]]]=True
    return out

def retained_weights(excluded,pool):
    keep=pool&~excluded;n=keep.sum(axis=1)
    return np.divide(keep,n[:,None],out=np.zeros(keep.shape,float),where=n[:,None]>0)

def full_pool_size_match(target,market):
    """Broad exclusion control may share constituents; avoids empty-decile cash bias."""
    out=np.zeros_like(target)
    for t,row in enumerate(target):
        ids=np.flatnonzero(market['pool'][t]&np.isfinite(market['mv'][t]));order=ids[np.argsort(market['mv'][t,ids],kind='stable')]
        bins=np.full(len(row),-1);bins[order]=np.minimum(9,np.arange(len(order))*10//max(1,len(order)))
        for decile in range(10):
            controls=bins==decile;mass=float(row[controls].sum())
            if controls.any():out[t,controls]=mass/int(controls.sum())
    return out

def capacity(target,amount,mask):
    """Ex-ante descriptive target size / trailing20 amount; never a selection rule."""
    import pandas as pd
    adv=pd.DataFrame(amount).rolling(20,min_periods=10).mean().to_numpy()[mask]
    valid=(target>0)&np.isfinite(adv)&(adv>0);selected=adv[valid]
    result=dict(basis='decision-day trailing20 average turnover yuan; full target notional, not realized fills',sample_stock_days=int(valid.sum()),mean_selected_daily_amount_yuan=float(selected.mean()) if len(selected) else None)
    for cash in (10000000,50000000):
        ratios=np.divide(target*cash,adv,out=np.full_like(target,np.nan),where=valid)[valid]
        result[str(cash)]=dict(mean_fraction=float(ratios.mean()) if len(ratios) else None,p95_fraction=float(np.quantile(ratios,.95)) if len(ratios) else None,max_fraction=float(ratios.max()) if len(ratios) else None)
    return result

def windows(dates,market):
    result={}
    for key,lo,hi in [('W2',Q.START,'20211231'),('W3','20220104',Q.END)]:
        mask=np.asarray([lo<=d<=hi for d in dates]);ds=[d for d,keep in zip(dates,mask) if keep];m={k:v[mask] for k,v in market.items()}
        result[key]=dict(mask=mask,dates=ds,market=m,pool=V.weights(np.zeros_like(m['pool'],float),m['pool'],'pool'),pool_cache={})
    return result

def checkpoint_cell(root,window,group,k,h,score,state,kind,custom_target=None,fee=.0015):
    filename=f'{window}_{group}_K{k}_H{h}_fee{fee:g}.json';path=root/'cells'/filename
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    wait_slot()
    target=custom_target if custom_target is not None else V.weights(score,state['market']['pool'],kind,k)
    matched_target=full_pool_size_match(target,state['market']) if kind in ('wide','exclusion') else V.size_match(target,state['market'])
    actual,initial=V.simulate_kind(state['dates'],state['market'],target,h,kind,fee,checkpoint=wait_slot)
    if h not in state['pool_cache']:state['pool_cache'][h]=V.simulate_many(state['dates'],state['market'],state['pool'],h,0.,1.,0,benchmark=True,checkpoint=wait_slot)['nav'][-1]
    matched=V.simulate_many(state['dates'],state['market'],matched_target,h,0.,1.,0,benchmark=True,checkpoint=wait_slot)
    n=len(state['dates']);net=V.annual(actual['nav'][-1]/initial,n);excess=net-V.annual(state['pool_cache'][h],n);same_size=net-V.annual(matched['nav'][-1],n)
    scale=1000000./initial
    value=dict(K=k,H=h,kind=kind,annual_net=net.tolist(),phase_excess=excess.tolist(),size_matched_phase_excess=same_size.tolist(),worst_phase_excess=float(excess.min()),worst_size_matched_excess=float(same_size.min()),average_held_slots=actual['average_held_slots'].tolist(),fee_per_side=fee,turnover_notional_yuan=(actual['turnover_notional']*scale).tolist(),fees_yuan=(actual['fees']*scale).tolist(),final_cash_yuan=(actual['final_cash']*scale).tolist(),final_NAV=(actual['nav'][-1]*scale).tolist(),execution_basis='100share_topK' if kind=='concentrated' else 'fractional_broad_wealth1_scaled_to_1m_for_reporting',size_control_policy='full_pool_within_size_decile_overlap_allowed' if kind in ('wide','exclusion') else 'nonselected_within_size_decile',max_size_control_missing_weight=float(np.maximum(target.sum(axis=1)-matched_target.sum(axis=1),0).max()))
    value.update(window=window,group=group,selection_eligible=window=='W2' and group!='cash_sensitivity',slot_weight_policy='fixed_1_over_K' if kind=='concentrated' else 'equal_selected_count' if kind=='wide' else 'equal_remaining_pool' if custom_target is not None and group!='cash_sensitivity' else 'complete_pool_cash_slots')
    write_checkpoint(path,value);return value

def failed_grid(name,reason,groups,hs=V.H_GRID):
    return [dict(method=name,group=group,K=k,H=h,window='W2',status='not_computed',reason=reason) for group,k,kind in groups for h in hs]

def evaluate_method(root,name,scores,states,groups,amount,excluded=None):
    """Select H ONLY after all W2 cells saved. W3 never feeds this selection."""
    cells=[];selected={};capacity_rows={}
    for group,k,kind in groups:
        st=states['W2'];s=scores[st['mask']]
        custom=retained_weights(excluded[st['mask']],st['market']['pool']) if excluded is not None else None
        local=[]
        for h in V.H_GRID:
            value=checkpoint_cell(root,'W2',group,k,h,s,st,kind,custom);local.append(value);cells.append(value)
        values=[v['worst_phase_excess'] for v in local];h,trace=pick_h(V.H_GRID,values)
        selected[group]=dict(H=h,trace=trace)
        if h is None:
            cells.append(dict(method=name,window='W3',group=group,status='not_run_no_H_selected_on_W2',K=k,H=None));continue
        st=states['W3'];s=scores[st['mask']]
        custom=retained_weights(excluded[st['mask']],st['market']['pool']) if excluded is not None else None
        for fee,stage in [(.0015,'selected'),(.003,'cost_pressure')]:
            value=checkpoint_cell(root,'W3',group,k,h,s,st,kind,custom,fee=fee);value=dict(value,report_role=stage);cells.append(value)
        for window in ('W2','W3'):
            st=states[window];ss=scores[st['mask']]
            target=retained_weights(excluded[st['mask']],st['market']['pool']) if excluded is not None else V.weights(ss,st['market']['pool'],kind,k)
            capacity_rows[group+'_'+window]=capacity(target,amount,st['mask'])
        if excluded is not None:
            # E7m-style original-slot cash sensitivity, never used to pick H.
            for window in ('W2','W3'):
                st=states[window];ss=np.where(excluded[st['mask']],1.,np.nan)
                cash_target=V.weights(ss,st['market']['pool'],'cash_exclusion')
                cells.append(checkpoint_cell(root,window,'cash_sensitivity',None,h,ss,st,'exclusion',cash_target))
    candidates=[]
    for group,selection in selected.items():
        h=selection['H']
        if h is None:continue
        pair=[next(c for c in cells if c.get('window')==w and c.get('group')==group and c.get('H')==h and c.get('fee_per_side')==.0015) for w in ('W2','W3')]
        if all(c['worst_phase_excess']>0 and c['worst_size_matched_excess']>0 and c['max_size_control_missing_weight']<=1e-10 for c in pair):candidates.append(dict(method=name,group=group,H=h,status='candidate_only_reviewer_decision_required'))
    return dict(method=name,status='computed',selected_H=selected,cells=cells,candidates=candidates,capacity=capacity_rows,industry_diagnostic=dict(status='not_computed',reason='P6 confirmed interval tables but no published per-stock historical industry artifact linked; never use industry to select H or constituents'))
