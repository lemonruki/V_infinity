"""R64 descriptive, multi-H portraits; never select a holding period."""
import gc,os,uuid
import numpy as np
import kernel as K
import factor_inputs as I
import portrait as OLD
import turnover_evaluator as V
PASSES={1:(5,20),2:(3,10,30)}
HS=(3,5,10,20,30)

def save_npz(path,**arrays):
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(arrays):raise ValueError('R64_raw_axis_changed')
            for key,value in arrays.items():
                if not np.array_equal(old[key],value,equal_nan=np.asarray(value).dtype.kind in 'fc'):raise ValueError('R64_raw_values_changed')
        return
    stage=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with stage.open('xb') as f:np.savez_compressed(f,**arrays)
    os.replace(stage,path)

def decay(curves):
    if set(map(int,curves))!=set(HS):return 'pending_evidence'
    strengths={int(h):float(np.ptp(np.asarray(v,float))) for h,v in curves.items()}
    if not all(np.isfinite(list(strengths.values()))):return 'pending_evidence'
    peak=max(strengths.values())
    if peak<=1e-12:return '无信息'
    if max(strengths.values())-min(strengths.values())<=.1*peak:return '平稳型'
    short=max(strengths[h] for h in (3,5));long=max(strengths[h] for h in (20,30))
    if short>long and short>=strengths[10]:return '短周期型'
    if long>short and long>=strengths[10]:return '长周期型'
    return '平稳型'

def invariant(score,pool):
    actual=sum(OLD.targets(score,pool,b) for b in range(10))/10
    expected=K.V.weights(score,pool,'pool')
    error=float(np.max(abs(actual-expected),initial=0))
    if error>1e-12:raise ValueError('R64_mean_daily_target_not_pool')
    return error

def proof(root,dates,m,score,h):
    path=root/f'H{h}.json'
    if path.exists():
        old=K.read(path)
        if old.get('H')!=h or not old.get('accepted'):raise ValueError('R64_bad_prior_proof')
        for fp in old['raw_files']:
            if K.sha(fp['path'])!=fp['sha256']:raise ValueError('R64_proof_changed')
        return old
    n=min(len(dates),64);c=min(score.shape[1],13)
    mm={k:v[:n,:c] for k,v in m.items()};ss=score[:n,:c];dd=dates[:n]
    root.mkdir(parents=True,exist_ok=True)
    obs=root/f'H{h}_observations.npz'
    save_npz(obs,dates=np.asarray(dd),scores=ss,**mm)
    rows=[];raw=[K.Q.fingerprint(obs)]
    for b in (0,4,9):
        K.wait();w=OLD.targets(ss,mm['pool'],b);rw=OLD.reference_targets(ss,mm['pool'],b)
        a,_=V.simulate_kind(dd,mm,w,h,'wide',0,checkpoint=K.wait)
        r=np.asarray(K.F.simulate(dd,mm,rw,h,0,precision=24,checkpoint=K.wait),float)
        nav_error=float(abs(a['nav']-r).max());weight_error=float(abs(w-np.asarray(rw,float)).max())
        p=root/f'H{h}_D{b+1}.npz'
        save_npz(p,actual=a['nav'],reference=r)
        raw.append(K.Q.fingerprint(p));rows.append(dict(bucket=b+1,nav_error=nav_error,weight_error=weight_error,matched=nav_error<=1e-9 and weight_error<=1e-15))
    error=invariant(ss,mm['pool'])
    result=dict(H=h,accepted=all(x['matched'] for x in rows),cells=rows,target_mean_pool_error=error,raw_files=raw,reference=K.Q.fingerprint(K.BASE/'R61/fraction_ledger.py'))
    K.save(path,result)
    if not result['accepted']:raise ValueError('R64_Fraction_difference')
    return result

def run(root,records,pass_no):
    selected=PASSES[pass_no];receipts=[]
    for r in records:
        path=root/r['name']/f'pass{pass_no}.json'
        if path.exists():
            old=K.read(path)
            for fp in old['files']:
                if K.sha(fp['path'])!=fp['sha256']:raise ValueError('R64_checkpoint_changed')
            receipts.append(K.Q.fingerprint(path));continue
        windows={};files=[]
        if r['available'] and r.get('discovery') is not False:
            for window in ('W2','W3'):
                K.wait();lo,hi=I.WINDOWS[window];dates,codes,m,_=K.market(lo,hi)
                score,missing=I.aligned(r,window,dates,codes)
                if missing:continue
                identity=invariant(score,m['pool']);curves={};finite_in_pool=int((np.isfinite(score)&m['pool']).sum())
                for h in selected:
                    ref=proof(path.parent/window/'proof',dates,m,score,h)
                    files.append(K.Q.fingerprint(path.parent/window/'proof'/f'H{h}.json'));files.extend(ref['raw_files'])
                    pool=K.V.weights(score,m['pool'],'pool')
                    base=K.V.simulate_many(dates,m,pool,h,0.,1.,0,benchmark=True,checkpoint=K.wait)['nav']
                    cells=[]
                    for bucket in range(10):
                        cell=path.parent/window/f'H{h}'/f'D{bucket+1}.json'
                        if not cell.exists():
                            K.wait();target=OLD.targets(score,m['pool'],bucket)
                            actual,_=V.simulate_kind(dates,m,target,h,'wide',0,checkpoint=K.wait)
                            excess=K.V.annual(actual['nav'][-1],len(dates))-K.V.annual(base[-1],len(dates))
                            daily=actual['daily_gross_turnover']
                            K.save(cell,dict(bucket=bucket+1,H=h,fee=0,all_phase_excess=excess.tolist(),worst_phase_excess=float(excess.min()),average_daily_gross_turnover_by_phase=daily.mean(axis=0).tolist(),average_daily_gross_turnover=float(daily.mean()),average_daily_one_way_turnover=float(daily.mean()/2),turnover_denominator='previous_close_NAV; initial_NAV=1; includes_initial_entry; zero_NAV_zero_trade=0',target_mean_pool_error=identity,reference_accepted=ref['accepted']))
                        cells.append(K.read(cell));files.append(K.Q.fingerprint(cell))
                    curves[str(h)]=dict(cells=cells,reference=ref,finite_in_pool=finite_in_pool,pool_cells=int(m['pool'].sum()),shape=K.load(K.HERE/'role_logic.py','_r64_shape').shape([x['worst_phase_excess'] for x in cells]) if finite_in_pool else '不足')
                windows[window]=curves
                del m,score;gc.collect()
        K.save(path,dict(factor=r['name'],pass_no=pass_no,H=list(selected),windows=windows,files=files,selection_input=False,status='computed' if len(windows)==2 else 'pending_evidence'))
        receipts.append(K.Q.fingerprint(path))
    K.save(root/f'pass{pass_no}_summary.json',dict(records=receipts,H=list(selected),selection_input=False))
    if pass_no==2:merge(root,records)

def merge(root,records):
    receipts=[]
    for r in records:
        windows={};sources=[]
        for p in (1,2):
            path=root/r['name']/f'pass{p}.json';value=K.read(path);sources.append(K.Q.fingerprint(path))
            for fp in value['files']:
                if K.sha(fp['path'])!=fp['sha256']:raise ValueError('R64_merge_input_changed')
            for w,curves in value['windows'].items():windows.setdefault(w,{}).update(curves)
        for w,curves in list(windows.items()):
            values={h:[x['worst_phase_excess'] for x in c['cells']] for h,c in curves.items()}
            known=all(c.get('finite_in_pool',1)>0 for c in curves.values())
            windows[w]=dict(by_H=curves,decay_shape=decay(values) if known else 'pending_evidence',shape=curves.get('20',{}).get('shape','不足'))
        path=root/r['name']/'result.json'
        K.save(path,dict(factor=r['name'],windows=windows,sources=sources,selection_input=False,status='computed' if len(windows)==2 and all(len(w['by_H'])==5 and w['decay_shape']!='pending_evidence' for w in windows.values()) else 'pending_evidence'))
        receipts.append(K.Q.fingerprint(path))
    K.save(root/'result.json',dict(records=receipts,H=list(HS),selection_input=False,usage='descriptive_only_H_selection_remains_W2_pick_h_v2'))
