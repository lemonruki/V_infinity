"""Replay verified forward snapshots with Q10; immutable daily paper journals.

No database, S10 registry writer, scheduler, or broker client is imported here.
A separately authorized producer must supply the forward snapshot and its audit.
"""
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import json, math, os, re, uuid
import pandas as pd
from .engine_v11 import simulate,ENGINE_VERSION,UNITS

BJ=timezone(timedelta(hours=8))
FROZEN_KEYS=('factor','direction','K','H','mode','fees','pool','execution')
MODES=('fixed_1_over_K','equal_selected','remaining_pool')

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False,
        default=lambda x: str(x) if isinstance(x,Decimal) else (_ for _ in ()).throw(TypeError(type(x).__name__))).encode('utf-8')

def digest(value): return sha256(canonical(value)).hexdigest()
def file_sha(path): return sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def is_sha(x): return isinstance(x,str) and bool(re.fullmatch('[a-f0-9]{64}',x))

def checked_config(config):
    value=json.loads(canonical(config))
    name=value['candidate_id']
    if not re.fullmatch('[a-z][a-z0-9_]{0,47}',name) or name.startswith('main_'):
        raise ValueError('candidate_id_reserved_or_invalid')
    for key in FROZEN_KEYS:
        obj=value[key]
        if set(obj)!={'value','sha256'} or digest(obj['value'])!=obj['sha256']:
            raise ValueError('frozen_component_hash:'+key)
    v=lambda k:value[k]['value']
    if v('direction') not in (-1,1) or type(v('direction')) is not int: raise ValueError('direction')
    if type(v('K')) is not int or v('K')<1 or type(v('H')) is not int or v('H')<1: raise ValueError('K_H')
    if v('mode') not in MODES: raise ValueError('mode')
    if not is_sha(v('factor')['implementation_sha256']): raise ValueError('factor_implementation_sha')
    if not is_sha(v('pool')['contract_sha256']): raise ValueError('pool_contract_sha')
    if v('execution')['kernel_sha256']!=file_sha(Path(__file__).with_name('engine_v11.py')):
        raise ValueError('kernel_identity')
    if v('execution')['implementation_sha256']!=file_sha(Path(__file__)):
        raise ValueError('lane_identity')
    if v('execution')['units']!=UNITS: raise ValueError('unsupported_execution_units')
    fee=v('fees')
    if fee['model']!='proportional_per_side': raise ValueError('unsupported_fee_model')
    rate=Decimal(str(fee['rate']))
    if not rate.is_finite() or not Decimal(0)<=rate<Decimal(1): raise ValueError('fee_rate')
    if not is_sha(value['producer_contract_sha256']) or not is_sha(value['review_approval_sha256']):
        raise ValueError('missing_reviewed_producer_or_candidate_approval')
    if not Decimal(str(value['initial_cash'])).is_finite() or Decimal(str(value['initial_cash']))<=0:
        raise ValueError('initial_cash')
    if Decimal(str(value['initial_cash'])) not in (Decimal('300000'),Decimal('500000')):raise ValueError('account_scale_must_be_300k_or_500k')
    if len(value['start'])!=8 or not value['start'].isdigit(): raise ValueError('start')
    return value

def checked_bundle(bundle,config,run_date):
    """No raw historical/sealed reader: producer provenance is explicit and hash-bound."""
    asof=bundle['asof']
    if asof>run_date or asof<config['start']: raise ValueError('future_or_prestart_asof')
    if bundle['producer_contract_sha256']!=config['producer_contract_sha256']: raise ValueError('producer_contract')
    if bundle['access']['purpose']!='forward_execution' or bundle['access']['read_end']!=asof:
        raise ValueError('forward_access_scope')
    if not is_sha(bundle['access']['unseal_record_sha256']): raise ValueError('missing_unseal_evidence')
    if bundle['factor_implementation_sha256']!=config['factor']['value']['implementation_sha256']:
        raise ValueError('factor_source_identity')
    if bundle['pool_contract_sha256']!=config['pool']['value']['contract_sha256']: raise ValueError('pool_identity')
    sessions=bundle['sessions']
    if sessions!=sorted(set(sessions)) or any(not re.fullmatch('[0-9]{8}',d) for d in sessions): raise ValueError('session_axis')
    if asof not in sessions or bundle['next_session'] not in sessions or sessions.index(bundle['next_session'])!=sessions.index(asof)+1:
        raise ValueError('next_session_calendar')
    expected=[d for d in sessions if config['start']<=d<=asof]
    if not expected or expected[0]!=config['start']: raise ValueError('missing_first_session')
    if sorted(set(r['date'] for r in bundle['universe']))!=expected: raise ValueError('history_session_gap')
    bars=pd.DataFrame(bundle['bars']);u=pd.DataFrame(bundle['universe'])
    if bars.empty or u.empty: raise ValueError('empty_forward_history')
    for frame,columns in ((bars,{'date','code','open','close','hfq_open','hfq_close','suspended','up_limit','down_limit'}),
                          (u,{'date','code','listed','in_pool','score','score_available_at'})):
        if not columns<=set(frame): raise ValueError('snapshot_schema')
        if frame.duplicated(['date','code']).any(): raise ValueError('duplicate_snapshot_key')
        if any(d>asof or d<config['start'] for d in frame['date']): raise ValueError('future_market_row')
    # Validate JSON before pandas converts None scores into NaN sentinels.
    for row in bundle['universe']:
        if type(row['listed']) is not bool or type(row['in_pool']) is not bool: raise ValueError('state_type')
        if row['in_pool'] and not row['listed']: raise ValueError('unlisted_in_pool')
        t=datetime.fromisoformat(row['score_available_at'])
        cutoff=datetime.strptime(row['date'],'%Y%m%d').replace(hour=15,tzinfo=BJ)
        if t.tzinfo is None or t>cutoff: raise ValueError('score_future_information')
        if row['score'] is not None and not math.isfinite(float(row['score'])): raise ValueError('nonfinite_score')
    for row in bundle['bars']:
        for col in ('open','close','hfq_open','hfq_close','up_limit','down_limit'):
            x=row[col]
            if x is not None and (not math.isfinite(float(x)) or float(x)<=0): raise ValueError('invalid_price')
        if type(row['suspended']) is not bool: raise ValueError('suspended_type')
    return bars,u

def selectors(config,asof):
    K=config['K']['value'];direction=config['direction']['value'];mode=config['mode']['value']
    def select(date,history):
        if date>asof or any(d>date for d in history['bars']['date']): raise ValueError('signal_future_view')
        rows=history['universe'];rows=rows[rows['in_pool'] & rows['score'].notna()].copy()
        rows=rows.sort_values(['score','code'],ascending=[direction<0,True])
        if mode=='remaining_pool': return rows.loc[rows['score']>0,'code'].tolist()
        return rows['code'].tolist()[:K] if mode=='fixed_1_over_K' else rows['code'].tolist()
    def pool(date,history): return sorted(history['universe'].loc[history['universe']['in_pool'],'code'].tolist())
    return select,pool

def calculate(config,bundle,run_date):
    config=checked_config(config);bars,u=checked_bundle(bundle,config,run_date)
    asof=bundle['asof'];signal,pool=selectors(config,asof)
    cfg=dict(start=config['start'],end=asof,H=config['H']['value'],K=config['K']['value'],
             initial_cash=config['initial_cash'],fee_per_side=config['fees']['value']['rate'],
             slot_weight='fixed_1_over_K' if config['mode']['value']=='fixed_1_over_K' else 'equal_selected',
             lookback_sessions=len(bundle['sessions']),
             lot_policy='raw_100_shares' if config['mode']['value']=='fixed_1_over_K' else 'fractional_notional')
    result=simulate(signal,cfg,bars,u)
    # R75: same H/phase, zero-fee fractional full pool. Never raw 100-share lots.
    benchmark=simulate(pool,dict(cfg,slot_weight='equal_selected',fee_per_side='0',lot_policy='fractional_notional'),bars,u)
    current={k:[r for r in v if r['date']==asof] for k,v in result.items()}
    orders=current['orders'];total=result['nav'][-1]['nav']
    positions=current['positions'];weights={r['code']:r['target_value']/total for r in orders} if total else {}
    weekly=[]
    nav=dict((r['date'],r['nav']) for r in result['nav']);bn=dict((r['date'],r['nav']) for r in benchmark['nav'])
    dates=sorted(nav);previous_nav=previous_pool=Decimal(str(config['initial_cash']))
    prior_week=None;week_start=0
    for i,d in enumerate(dates):
        week=datetime.strptime(d,'%Y%m%d').isocalendar()[:2]
        if prior_week is not None and week!=prior_week:
            end=dates[i-1];weekly.append(dict(week=str(prior_week),start=dates[week_start],end=end,
                candidate_return=nav[end]/previous_nav-1,pool_return=bn[end]/previous_pool-1,
                excess=nav[end]/previous_nav-bn[end]/previous_pool,complete=True))
            previous_nav=nav[end];previous_pool=bn[end];week_start=i
        prior_week=week
    return dict(asof=asof,next_session=bundle['next_session'],config_sha256=digest(config),
        input_sha256=digest(bundle),daily=current,benchmark_nav=bn[asof],next_plan=dict(
            decision_date=asof,execution_date=bundle['next_session'],rebalance=bool(orders),
            targets=orders,weights=weights,current_positions=positions,
            action='rebalance_at_next_open' if orders else 'hold_positions',cash=current['cash'][0]['cash']),
        held_names=len(positions),average_held_names=sum(len([p for p in result['positions'] if p['date']==d]) for d in dates)/len(dates),
        weekly_reports=weekly,benchmark='PIT_mainboard_full_equal_same_H_phase_zero_fee_fractional',
        benchmark_average_invested_fraction_after_seed=sum(float(r['invested_fraction']) for r in benchmark['nav'][1:])/max(1,len(benchmark['nav'])-1),
        benchmark_seed_day_invested_fraction=float(benchmark['nav'][0]['invested_fraction']),
        engine_version=ENGINE_VERSION,lot_policy=cfg['lot_policy'],
        execution_feasibility='小账户不可执行，仅作信号跟踪' if cfg['lot_policy']=='fractional_notional' else 'raw_lot_paper_execution_with_HFQ_total_return_action_assumption',
        units=UNITS,status='paper_only_not_broker_orders',
        production_accounts_modified=False,source_semantics_certified_by_review_sha=config['review_approval_sha256'])

def write_exclusive(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp_'+uuid.uuid4().hex)
    try:
        with temp.open('xb') as f: f.write(canonical(value));f.flush();os.fsync(f.fileno())
        os.link(temp,path)  # Exclusive final name; a crash cannot expose a partial journal.
    finally:
        if temp.exists(): temp.unlink()

@contextmanager
def candidate_lock(root):
    path=root/'candidate.lock';token=uuid.uuid4().hex
    with path.open('x',encoding='utf-8') as f:f.write(token)
    try: yield
    finally:
        if path.read_text(encoding='utf-8')==token: path.unlink()

def commit_nightly(root,config,bundle,run_date):
    config=checked_config(config);root=Path(root).resolve()
    if root.name!='candidate_lane': raise ValueError('dedicated_candidate_lane_root_required')
    home=root/config['candidate_id']/digest(config);home.mkdir(parents=True,exist_ok=True)
    with candidate_lock(home):
        frozen=home/'config.json'
        if frozen.exists():
            if read(frozen)!=config:raise ValueError('frozen_config_changed')
        else:write_exclusive(frozen,config)
        journals=sorted(home.glob('[0-9]'*8+'.json'))
        previous='0'*64;last=None
        for path in journals:
            record=read(path)
            if record['previous_sha256']!=previous or digest(record['payload'])!=record['payload_sha256']:
                raise ValueError('journal_chain_changed')
            if path.stem!=record['payload']['asof'] or record['payload']['config_sha256']!=digest(config):
                raise ValueError('journal_scope_changed')
            if digest(read(home/(path.stem+'.input.json')))!=record['payload']['input_sha256']:
                raise ValueError('committed_input_changed')
            previous=file_sha(path);last=record
        asof=bundle['asof'];destination=home/(asof+'.json')
        if destination.exists():
            old=read(destination)['payload']
            if old['input_sha256']!=digest(bundle): raise ValueError('same_day_revision_requires_review')
            return dict(status='already_committed',journal=str(destination),sha256=file_sha(destination))
        if last:
            old=last['payload'];expected=old['next_session']
            if asof!=expected:raise ValueError('missing_or_out_of_order_session')
            # Previously committed history cannot be revised silently by a new snapshot.
            prior=read(home/(old['asof']+'.input.json'))
            for key in ('bars','universe'):
                if [r for r in bundle[key] if r['date']<=old['asof']]!=prior[key]:raise ValueError('prior_snapshot_revised')
        elif asof!=config['start']: raise ValueError('first_run_must_start_at_frozen_start')
        payload=calculate(config,bundle,run_date)
        # Input is small forward candidate snapshot only. No business DB/raw store copied.
        snapshot=home/(asof+'.input.json')
        if snapshot.exists():
            if read(snapshot)!=bundle:raise ValueError('uncommitted_input_changed')
        else:write_exclusive(snapshot,bundle)
        record=dict(previous_sha256=previous,payload_sha256=digest(payload),payload=payload)
        write_exclusive(destination,record)
        return dict(status='committed',journal=str(destination),sha256=file_sha(destination))

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--bundle',required=True)
    p.add_argument('--root',required=True);a=p.parse_args()
    now=datetime.now(BJ)
    if now.hour<16: raise ValueError('after_close_only')
    print(json.dumps(commit_nightly(a.root,read(a.config),read(a.bundle),now.strftime('%Y%m%d')),ensure_ascii=False))

if __name__=='__main__':main()
