"""R59/R60/R62 shared numerical kernel. No source/guard mutation on disk."""
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import importlib.util,json,sys,hashlib,os,uuid
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;BASE=HERE.parents[1]
sys.path.insert(0,str(BASE/'Q1'));import q1 as Q
sys.path.insert(0,str(BASE/'RESCAN'));import execution as E
import source_adapter as A
sys.path.insert(0,str(BASE/'QUEUE_WINDOWS_20261028'));import window_policy as W
sys.path.insert(0,str(BASE/'R61'));import independent as F
sys.path.insert(0,str(BASE/'V2'));from stable_arrow import fetch
ROLE_ROOT=HERE/'role_tables_v1'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sha(path):return Q.fingerprint(path)['sha256']
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);stage=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial');Q.write(stage,value);os.replace(stage,path)
def check_dates(start,end):
    if not '20160101'<=start<=end<='20231229':raise Q.BoundaryError('role_engine_2016_2023_only_2015_warmup_no_2024')
class DateProxy:
    check_dates=staticmethod(check_dates)
    def __getattr__(self,name):return getattr(Q,name)
V=load(BASE/'VEVAL/evaluator.py','_role_private_vector');V.Q=DateProxy()
C61=load(BASE/'R61/common.py','_role_r61_math');C61.V=V

def wait():W.wait_slot(pause_type=E.WindowEnd)
@contextmanager
def entry(name,heavy=True):
    import orchestration as O
    with O.entry('R66-'+name,heavy=heavy):
        E.wait_slot=wait;E.remaining_seconds=W.remaining
        yield

def verify_package():
    import orchestration as O
    return O.verify()

def real_engine_proof():
    import orchestration as O
    return O.reference_gate()

def market(start,end,family='R1-new'):
    check_dates(start,end);m=read(BASE.parents[1]/'data_release/mvp_201506_2023_v2/manifest.json')
    if sha(BASE.parents[1]/'data_release/mvp_201506_2023_v2/manifest.json')!='4657bdb22931a5017ebb3b11aebd05d29982c98bd2ee5dba3a8f5348a9ecfede':raise ValueError('approved_v2_changed')
    api=load(BASE.parents[1]/'data_release/mvp_201506_2023_v2/vinf_release.py','_role_market_reader')
    b=api.load('bars',family,start,end,['date','code','open','close','hfq_open','hfq_close','up_limit','down_limit','suspended'])
    u=api.load('universe_daily',family,start,end,['date','code','in_pool','listed','total_mv'])
    dates=sorted(u.date.astype(str).unique());codes=sorted(u.code.astype(str).unique())
    def wide(frame,name,boolean=False):
        a=frame.pivot(index='date',columns='code',values=name).reindex(index=dates,columns=codes)
        return a.fillna(False).to_numpy(dtype=bool) if boolean else a.to_numpy(dtype=float,na_value=np.nan)
    mm={k:wide(b,k,k=='suspended') for k in ('open','close','hfq_open','hfq_close','up_limit','down_limit','suspended')}
    mm.update(pool=wide(u,'in_pool',True),listed=wide(u,'listed',True),mv=wide(u,'total_mv'),state_present=u.pivot(index='date',columns='code',values='listed').reindex(index=dates,columns=codes).notna().to_numpy())
    return dates,codes,mm,None

def cached_cell(path,dates,m,score,mode,h,fee=.0015,window='W2',prepared=None):
    path=Path(path)
    if path.exists():return read(path)
    wait();r,_=C61.cell(dates,m,score,mode,h,fee,checkpoint=wait,prepared=prepared);r['window']=window;save(path,r);return r

def evaluate(root,windows,groups):
    """windows yields (window,dates,market,signed-score); W3 H from W2 only."""
    selections={};cells=[];rank_signatures={}
    for window,dates,m,score in windows:
        ranks=pd.DataFrame(np.where(m['pool'],score,np.nan)).rank(axis=1,pct=True,method='average').to_numpy(dtype='float64')
        digest=hashlib.sha256();digest.update((''.join(dates)+str(ranks.shape)).encode());digest.update(ranks.tobytes(order='C'))
        rank_signatures[window]=digest.hexdigest();del ranks
        for group in groups:
            target=C61.targets(score,m['pool'],group);prepared=dict(target=target,control=C61.control(target,m,group),pool=V.weights(score,m['pool'],'pool'),pool_cache={})
            if window in ('W0','W2'):
                rows=[cached_cell(root/f'{window}_{group}_H{h}.json',dates,m,score,group,h,window=window,prepared=prepared) for h in V.H_GRID];cells.extend(rows)
                h,trace=E.pick_h(V.H_GRID,[x['worst_phase_excess'] for x in rows]);selections.setdefault(window,{})[group]=dict(H=h,trace=trace)
            else:h=selections.get('W2',{}).get(group,{}).get('H')
            if h is not None:
                # W0/W2 doubled fee at the selected H is REQUIRED by R62.
                fees=(.003,) if window!='W3' else (.0015,.003)
                for fee in fees:cells.append(cached_cell(root/f'{window}_{group}_H{h}_fee{fee:g}.json',dates,m,score,group,h,fee,window,prepared))
    return dict(selected_H=selections,cells=cells,window_rank_signatures=rank_signatures,reference=real_engine_proof(),H_selected_from_W2_for_W3=True)
