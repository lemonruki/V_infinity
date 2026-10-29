from pathlib import Path
import json,csv
import numpy as np
from fractions import Fraction
def sample_gate(root,mode,score,dates,codes,b,u,market,vector):
    path=root/'reference'/mode
    if (path/'result.json').exists():return json.loads((path/'result.json').read_text(encoding='utf-8'))
    path.mkdir(parents=True,exist_ok=True);n=min(80,len(dates));days=dates[:n];cc=codes[:30];ss=score[:n,:len(cc)];mm={k:v[:n,:len(cc)] for k,v in market.items()}
    bb=b.loc[b.date.isin(days)&b.code.isin(cc)];uu=u.loc[u.date.isin(days)&u.code.isin(cc)]
    private,independent=adapters(mode);_,original,original_reference=C.kernels()
    vv=vector.simulate_many(days,mm,target(ss,mm['pool'],mode),20,checkpoint=E.wait_slot)['nav']
    lookup={d:i for i,d in enumerate(days)}
    def signal(day,context):
        i=lookup[day];eligible=set(context['universe'].loc[context['universe'].in_pool==True,'code']);ids=[j for j,c in enumerate(cc) if c in eligible and np.isfinite(ss[i,j])];ids.sort(key=lambda j:(-ss[i,j],cc[j]));return [cc[j] for j in ids[:capacity(mode)(day,context['universe'])]]
    phases=[]
    for phase in (0,3,7,12,19):
        E.wait_slot();cfg=dict(start=days[0],end=days[-1],H=20,K=max(30,len(cc)),phase=phase,slot_weight='fixed_1_over_K',fee_per_side='0.0015',initial_cash='1000000',lookback_sessions=1)
        actual=private.simulate(signal,cfg,bb,uu);expected=independent.reference(signal,cfg,bb,uu)
        cash={r['date']:r['cash'] for r in actual['cash']};nav={r['date']:r['nav'] for r in actual['nav']};shares={}
        for r in actual['positions']:shares.setdefault(r['date'],{})[r['code']]=r['qty']
        diffs=[]
        for r in expected:
            day=r['date'];ds=max([abs(shares.get(day,{}).get(c,0)-r['positions'].get(c,0)) for c in set(shares.get(day,{}))|set(r['positions'])] or [0])
            diffs.append((abs(Fraction(str(cash[day]))-r['cash']),abs(Fraction(str(nav[day]))-r['nav']),ds))
        report=dict(daily_samples=len(expected),max_abs_cash_diff=float(max(r[0] for r in diffs)),max_abs_nav_diff=float(max(r[1] for r in diffs)),max_abs_share_diff=max(r[2] for r in diffs))
        p=path/str(phase);p.mkdir(exist_ok=True)
        # Q13 uses the unchanged registered reference only for Top30. The wide
        # variable-K Fraction adapter is an explicit additional validation, not
        # misrepresented as the byte-identical registered Q12 reference.
        admission=None
        if mode=='top30':
            exact=original.simulate(signal,cfg,bb,uu);original_expected=original_reference.reference(signal,cfg,bb,uu)
            if [r['nav'] for r in exact['nav']]!=[r['nav'] for r in actual['nav']]:raise ValueError('MF1_top30_adapter_not_original_equivalent')
            if [r['nav'] for r in original_expected]!=[r['nav'] for r in expected]:raise ValueError('MF1_original_reference_not_equivalent')
            if not (p/'independent_reconciliation.json').exists():Q.write(p/'independent_reconciliation.json',report)
            ref=Q.fingerprint(C.BASE/'Q12/reference.py')
            meta=dict(period=[days[0],days[-1]],release_manifest=Q.fingerprint(C.RELEASE/'manifest.json'),reference_implementation=ref,reference_sha256=ref['sha256'],reconciliation_file=str(p/'independent_reconciliation.json'),code_sha256=Q.fingerprint(C.BASE/'Q10/engine.py')['sha256'],config_sha256=E.config_hash(cfg),experiment_id='MF1_reference_top30_'+str(phase),formal=False)
            if not (p/'run_meta.json').exists():Q.write(p/'run_meta.json',meta)
            admission=C.admission.admission_check(p)
        vector_diff=float(np.max(np.abs(vv[:,phase]-np.asarray([float(nav[d]) for d in days]))))
        if not (p/'daily.csv').exists():
            with (p/'daily.csv').open('x',encoding='utf-8',newline='') as f:
                writer=csv.writer(f);writer.writerow(['date','cash','reference_cash','nav','reference_nav','vector_nav'])
                for j,r in enumerate(expected):writer.writerow([r['date'],str(cash[r['date']]),str(r['cash']),str(nav[r['date']]),str(r['nav']),vv[j,phase]])
        if not (p/'shares.csv').exists():
            with (p/'shares.csv').open('x',encoding='utf-8',newline='') as f:
                writer=csv.writer(f);writer.writerow(['date','code','Q10_qty','Fraction_qty'])
                for r in expected:
                    day=r['date']
                    for code in sorted(set(shares.get(day,{}))|set(r['positions'])):writer.writerow([day,code,shares.get(day,{}).get(code,0),r['positions'].get(code,0)])
        for name in ('orders','fills','rejections'):
            trace=p/('Q10_'+name+'.csv')
            if not trace.exists():
                keys=sorted({k for r in actual[name] for k in r})
                with trace.open('x',encoding='utf-8',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(actual[name])
        phases.append(dict(phase=phase,reconciliation=report,Q13=admission,vector_max_abs_NAV_diff=vector_diff,observed_fills=len(actual['fills']),passed=all(report[k]<=1e-9 for k in ('max_abs_cash_diff','max_abs_nav_diff','max_abs_share_diff')) and vector_diff<=1e-6 and (admission is None or admission['pass'])))
    result=dict(passed=all(r['passed'] for r in phases),mode=mode,phases=phases,scope='first80_prediction_period_sessions_first30_codes_phases0_3_7_12_19_not_full_real_trajectory',adapter_identity=json.loads((HERE/'ADAPTER_IDENTITIES.json').read_text(encoding='utf-8')))
    Q.write(path/'result.json',result);return result
