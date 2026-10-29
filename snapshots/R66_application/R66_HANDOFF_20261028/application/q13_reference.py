from pathlib import Path
import json,csv
import numpy as np
from fractions import Fraction
def reference_gate(root,window,score,dates,codes,b,u,market,vector,engine,reference):
    """First 60 sessions/30 sorted codes, all 3 phases; daily Fraction and vector checks."""
    gate=root/'reference'/window;terminal=gate/'gate.json'
    if terminal.exists():return json.loads(terminal.read_text(encoding='utf-8'))
    gate.mkdir(parents=True,exist_ok=True)
    n=min(60,len(dates));cc=codes[:30];days=dates[:n];ss=score[:n,:len(cc)]
    mm={k:v[:n,:len(cc)] for k,v in market.items()}
    bb=b.loc[b.date.isin(days)&b.code.isin(cc)];uu=u.loc[u.date.isin(days)&u.code.isin(cc)]
    lookup=dict(zip(days,range(n)));h=5;k=10
    def signal(date,context):
        row=lookup[date];eligible=set(context['universe'].loc[context['universe'].in_pool==True,'code'])
        ids=[j for j,c in enumerate(cc) if c in eligible and np.isfinite(ss[row,j])]
        ids.sort(key=lambda j:(-ss[row,j],cc[j]));return [cc[j] for j in ids[:k]]
    target=vector.weights(ss,mm['pool'],'concentrated',k)
    vv=vector.simulate_many(days,mm,target,h,checkpoint=E.wait_slot)['nav']
    ref_identity=Q.fingerprint(C.BASE/'Q12/reference.py');phases=[]
    for phase in range(h):
        path=gate/f'phase_{phase}';path.mkdir(exist_ok=True)
        if (path/'result.json').exists():phases.append(json.loads((path/'result.json').read_text(encoding='utf-8')));continue
        E.wait_slot();cfg=dict(start=days[0],end=days[-1],H=h,K=k,phase=phase,slot_weight='fixed_1_over_K',fee_per_side='0.0015',initial_cash='1000000',lookback_sessions=1)
        actual=engine.simulate(signal,cfg,bb,uu);expected=reference.reference(signal,cfg,bb,uu)
        cash={r['date']:r['cash'] for r in actual['cash']};nav={r['date']:r['nav'] for r in actual['nav']};shares={}
        from fractions import Fraction
        for row in actual['positions']:shares.setdefault(row['date'],{})[row['code']]=row['qty']
        diffs=[]
        for r in expected:
            day=r['date'];ds=max([abs(shares.get(day,{}).get(c,0)-r['positions'].get(c,0)) for c in set(shares.get(day,{}))|set(r['positions'])] or [0])
            diffs.append((abs(Fraction(str(cash[day]))-r['cash']),abs(Fraction(str(nav[day]))-r['nav']),ds))
        report=dict(daily_samples=len(expected),max_abs_cash_diff=float(max(x[0] for x in diffs)),max_abs_nav_diff=float(max(x[1] for x in diffs)),max_abs_share_diff=max(x[2] for x in diffs),scope='first60_sessions_first30_codes_all5phases_not_full_trajectory')
        persist(path/'independent_reconciliation.json',report)
        meta=dict(period=[days[0],days[-1]],release_manifest=Q.fingerprint(C.RELEASE/'manifest.json'),reference_implementation=ref_identity,reference_sha256=ref_identity['sha256'],reconciliation_file=str(path/'independent_reconciliation.json'),code_sha256=Q.fingerprint(C.BASE/'Q10/engine.py')['sha256'],config_sha256=E.config_hash(cfg),experiment_id=EXPERIMENT+'_'+window+'_p'+str(phase),adapter=Q.fingerprint(Path(__file__)),formal=False)
        persist(path/'run_meta.json',meta)
        admission=C.admission.admission_check(path)
        vector_diff=float(np.max(np.abs(vv[:,phase]-np.asarray([float(nav[d]) for d in days]))))
        if not (path/'daily_comparison.csv').exists():
            with (path/'daily_comparison.csv').open('x',encoding='utf-8',newline='') as f:
                out=csv.writer(f);out.writerow(['date','Q10_cash','reference_cash','Q10_nav','reference_nav','vector_nav'])
                for j,r in enumerate(expected):out.writerow([r['date'],str(cash[r['date']]),str(r['cash']),str(nav[r['date']]),str(r['nav']),str(vv[j,phase])])
        value=dict(phase=phase,admission=admission,max_vector_Q10_NAV_diff=vector_diff,pass_all=admission['pass'] and vector_diff<=1e-6,observed_fills=len(actual['fills']))
        Q.write(path/'result.json',value);phases.append(value)
    result=dict(pass_all=all(p['pass_all'] for p in phases),phases=phases,window=window,days=n,codes=len(cc),scope='supplemental_W0_W2_W3_sample_daily_reference_not_full_grid_reconciliation')
    Q.write(terminal,result);return result
