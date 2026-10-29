"""Decile portfolio portraits, fixed H20, all phases; never a selector input.

Balanced fractional boundary membership makes the MEAN TARGET equal the pool.
Mean compounded portfolio NAV is NOT asserted equal to the pool NAV.
"""
import gc
from fractions import Fraction
import numpy as np
import kernel as K
import factor_inputs as I

def targets(score,pool,bucket):
    out=np.zeros(score.shape,float)
    for t,row in enumerate(score):
        ids=np.flatnonzero(pool[t]);n=len(ids)
        if not n:continue
        known=ids[np.isfinite(row[ids])];unknown=ids[~np.isfinite(row[ids])]
        out[t,unknown]=1/n
        order=known[np.argsort(row[known],kind='stable')];a=len(order)
        for rank,j in enumerate(order):
            overlap=max(0,min(10*(rank+1),(bucket+1)*a)-max(10*rank,bucket*a))
            out[t,j]=overlap/n
    return out

def reference_targets(score,pool,bucket):
    rows=[]
    for values,eligible in zip(score,pool):
        ids=[j for j,x in enumerate(eligible) if x];n=len(ids);row=[Fraction(0) for _ in values]
        known=sorted((j for j in ids if np.isfinite(values[j])),key=lambda j:(float(values[j]),j));a=len(known)
        for j in ids:
            if not np.isfinite(values[j]):row[j]=Fraction(1,n)
        for rank,j in enumerate(known):
            row[j]=Fraction(max(0,min(10*(rank+1),(bucket+1)*a)-max(10*rank,bucket*a)),n)
        rows.append(row)
    return rows

def proof(root,dates,m,score):
    p=root/'reference.json'
    if p.exists():
        old=K.read(p)
        if not old['accepted']:raise ValueError('prior_decile_reference_failed')
        for r in old['raw_files']:
            if K.sha(r['path'])!=r['sha256']:raise ValueError('decile_reference_raw_changed')
        return old
    n=min(len(dates),80);cols=min(score.shape[1],30);mm={k:v[:n,:cols] for k,v in m.items()};ss=score[:n,:cols];dd=dates[:n]
    root.mkdir(parents=True,exist_ok=True);observations=root/'observations.npz'
    if not observations.exists():
        with observations.open('xb') as f:np.savez_compressed(f,dates=np.asarray(dd),scores=ss,**mm)
    rows=[];raw_files=[K.Q.fingerprint(observations)]
    for bucket in range(10):
        for h in (3,5,7,10,20):
            K.wait();w=targets(ss,mm['pool'],bucket);rw=reference_targets(ss,mm['pool'],bucket)
            a,_=K.V.simulate_kind(dd,mm,w,h,'wide',0)
            b=np.asarray(K.F.simulate(dd,mm,rw,h,0,precision=24,checkpoint=K.wait),float)
            raw=root/f'D{bucket+1}_H{h}_daily.npz'
            if not raw.exists():
                with raw.open('xb') as f:np.savez_compressed(f,actual=a['nav'],reference=b)
            raw_files.append(K.Q.fingerprint(raw))
            err=float(abs(a['nav']-b).max());we=float(abs(w-np.asarray(rw,float)).max())
            rows.append(dict(bucket=bucket+1,H=h,nav_error=err,weight_error=we,matched=err<=1e-9 and we<=1e-15))
    avg=sum(targets(ss,mm['pool'],b) for b in range(10))/10
    pool=K.V.weights(ss,mm['pool'],'pool');identity=float(abs(avg-pool).max())
    r=dict(accepted=all(x['matched'] for x in rows) and identity<=1e-12,cells=rows,
        target_mean_pool_error=identity,real_observations=True,
        identity_scope='mean daily TARGETS, NOT mean independently compounded NAVs',
        reference=K.Q.fingerprint(K.BASE/'R61/fraction_ledger.py'),raw_files=raw_files)
    K.save(p,r)
    if not r['accepted']:raise ValueError('decile_reference_difference')
    return r

def run(root,records):
    rows=[]
    for r in records:
        path=root/r['name']/'result.json'
        if path.exists():rows.append(K.Q.fingerprint(path));continue
        curves={}
        if r['available'] and r.get('discovery') is not False:
            for window in ('W2','W3'):
                K.wait();lo,hi=I.WINDOWS[window];dates,codes,m,_=K.market(lo,hi)
                score,missing=I.aligned(r,window,dates,codes)
                if missing:continue
                ref=proof(path.parent/window,dates,m,score)
                pool=K.V.weights(score,m['pool'],'pool')
                base=K.V.simulate_many(dates,m,pool,20,0.,1.,0,benchmark=True,checkpoint=K.wait)['nav']
                cells=[]
                for bucket in range(10):
                    cell=path.parent/window/f'D{bucket+1}.json'
                    if not cell.exists():
                        K.wait();target=targets(score,m['pool'],bucket)
                        actual,_=K.V.simulate_kind(dates,m,target,20,'wide',0,checkpoint=K.wait)
                        excess=K.V.annual(actual['nav'][-1],len(dates))-K.V.annual(base[-1],len(dates))
                        K.save(cell,dict(bucket=bucket+1,H=20,fee=0,all_phase_excess=excess.tolist(),worst_phase_excess=float(excess.min()),target_policy='balanced_fractional_boundary_unknown_common_pool_sleeve'))
                    cells.append(K.read(cell))
                curves[window]=dict(cells=cells,reference=ref,shape=K.load(K.HERE/'role_logic.py','_portrait_shape').shape([x['worst_phase_excess'] for x in cells]))
                del m,score;gc.collect()
        K.save(path,dict(factor=r['name'],windows=curves,status='computed' if len(curves)==2 else 'pending_evidence',selection_input=False,
            old_R3_result_replaced=False,old_R3_POSTCHECK_still_required=True))
        rows.append(K.Q.fingerprint(path))
    K.save(root/'result.json',dict(records=rows,usage='description_only',H_fixed=20,
        tie_policy='stable code order, fractional boundary membership',missing_score_policy='common pool sleeve; coverage reported separately'))
