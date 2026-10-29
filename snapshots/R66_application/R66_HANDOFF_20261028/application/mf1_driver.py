from pathlib import Path
from datetime import datetime
import gc,importlib.util,json,sys
import numpy as np
import pandas as pd
def window(root,kind,name,runtime,factors,vector):
    terminal=root/kind/name/'window_result.json'
    if terminal.exists():return json.loads(terminal.read_text(encoding='utf-8'))
    lo,hi,predict_lo=WINDOWS[name];dates,codes,b,u,market=D.market(lo,hi);y,coverage=M.labels(dates,market)
    months=P.monthly(root,kind,name,runtime,factors,dates,codes,market,y,predict_lo,hi)
    checks=P.truncation(root,kind,name,runtime,factors,dates,codes,market,months)
    score,control=P.predictions(root,kind,name,dates,codes)
    usable=np.any(np.isfinite(score)&market['pool'],axis=1);indices=np.flatnonzero(usable)
    trained_months=[m['month'] for m in months if m['status']=='ready']
    result=dict(window=name,model=kind,trained_months=trained_months,usable_prediction_months=len(trained_months),prefix=checks,labels_coverage_mean=float(np.nanmean(coverage)) if np.any(np.isfinite(coverage)) else None,label_policy='decision_pool_known_outcomes_mean_delist_zero_unknown_not_zero',label_coverage_by_day=[dict(date=d,known_fraction=float(v) if np.isfinite(v) else None) for d,v in zip(dates,coverage)],formal_effectiveness_claim=False)
    if not len(indices) or len(dates)-indices[0]<20:
        result.update(status='insufficient_prediction_history',portfolios={});Q.write(terminal,result);return result
    first=int(indices[0]);days=dates[first:];scores=score[first:];mm={k:v[first:] for k,v in market.items()};bb=b.loc[b.date>=days[0]];uu=u.loc[u.date>=days[0]]
    value={}
    for mode in ('top30','wide50'):
        work=root/kind/name/'evaluation';work.mkdir(parents=True,exist_ok=True)
        gate=F.sample_gate(work,mode,scores,days,codes,bb,uu,mm,vector)
        if not gate['passed']:raise ValueError('MF1_private_accounting_difference:'+kind+':'+name+':'+mode)
        value[mode]=F.evaluate(work,mode,scores,days,codes,mm,vector)
    result.update(status='computed' if len(trained_months)>=6 else 'insufficient_six_prediction_months',portfolios=value,IC=F.ic(score,y,market['pool']),risk_only_Ridge_IC=F.ic(control,y,market['pool']),evaluation_from=days[0],H_fixed=20)
    Q.write(terminal,result);del score,control,b,u,market,y;gc.collect();return result

def run(session):
    runtime,factors,identity=C.verify_source();vector,_,_=C.kernels()
    config=dict(family='MF1_includes_R7',W2_role_table=W2_BINDING,role_filter_applied=False,inputs=identity,source_release=C.RELEASE_SHA,code=[Q.fingerprint(p) for p in sorted(HERE.glob('*.py'))],protocol=Q.fingerprint(HERE/'PREREG_R51_IMPLEMENTATION.md'),features=Q.fingerprint(C.BASE/'F_NEW/FROZEN_FACTOR_MANIFEST_V1_1.json'),models=['ridge_alpha10','lightgbm4.6.0_fixed200'],LGB_params=M.LGB_PARAMS,environment=dict(numpy=np.__version__,pandas=pd.__version__,expected_lightgbm='4.6.0',interpreter=Q.fingerprint(sys.executable)),trial_budget=4,portfolios=['top30','wide50_all_selected_full_equal_weight'],H=20,windows=WINDOWS,training_months=24,min_mature_months=12,embargo_sessions=20,label_horizon=20,feature_columns=60,missing_flags=D.categories(factors),W3='online_matured_W2_W3_training_no_W0_no_selection')
    root,_=E.register_family(HERE/'trials.jsonl','MF1',config,HERE/'families'/datetime.now(Q.BJ).strftime('%Y%m%dT%H%M%S_%f'))
    for kind in ('ridge','lightgbm'):
        for mode in ('top30','wide50'):
            key=root/f'trial_{kind}_{mode}.json'
            if not key.exists():Q.write(key,dict(trial_id='MF1_'+kind+'_'+mode,event='registered',family='MF1',budget=4,H=20,W0_W2_W3_not_additional_trials=True,config_sha256=E.config_hash(config)))
    if (root/'result.json').exists():print(root/'result.json');return 0
    results={};missing=[]
    for kind in ('ridge','lightgbm'):
        if kind=='lightgbm' and importlib.util.find_spec('lightgbm') is None:
            missing.append('lightgbm==4.6.0');continue
        results[kind]={}
        for name in WINDOWS:
            E.wait_slot();results[kind][name]=window(root,kind,name,runtime,factors,vector)
    candidates=[]
    for kind,windows in results.items():
        for mode in ('top30','wide50'):
            passed=all(windows[w]['status']=='computed' and windows[w]['portfolios'][mode]['worst_phase_excess']>0 and windows[w]['portfolios'][mode]['worst_size_matched_excess']>0 and windows[w]['portfolios'][mode]['max_size_control_missing_weight']<=1e-10 for w in ('W0','W2'))
            if passed:candidates.append(dict(model=kind,portfolio=mode,status='candidate_only_review_required',W3_not_used_for_selection=True))
    value=dict(status='partial_dependency_missing_resume_same_family' if missing else 'partial' if any(w['status']!='computed' for r in results.values() for w in r.values()) else 'ready_for_review',family='MF1_R7',W2_role_table=W2_BINDING,role_filter_applied=False,registered_trials=4,models=results,missing_dependencies=missing,candidates=candidates,phase_grid=20,completed_portfolio_window_cells=sum(len(w.get('portfolios',{})) for r in results.values() for w in r.values()),H_searched=False,original_vintage_certified=False,alpha_effectiveness_claimed=False)
    if missing:
        Q.write(session/'result.json',value);print(session/'result.json');return 0
    E.write_checkpoint(root/'result.json',value);Q.write(session/'result.json',dict(result=Q.fingerprint(root/'result.json')));print(root/'result.json');return 0
