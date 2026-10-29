"""Scalar independent aggregation reference for the pinned fourteen recipes.
The original lagged IC statistics are inputs, not retrospectively refitted here.
"""
import math
from fractions import Fraction as F
import numpy as np
import kernel as K

def scalar(recipe,values,names,static,l60,l120):
    stat=l60 if recipe=='trailing_IC60' else l120 if recipe=='trailing_IC120' else static
    candidates=[i for i,v in enumerate(stat) if math.isfinite(v) and v>0]
    if recipe in ('top30_IC','top50_IC'):
        k=30 if recipe=='top30_IC' else 50;candidates=sorted(candidates,key=lambda i:(-stat[i],i))[:k]
    if recipe=='all_frozen_mean':candidates=list(range(len(values)))
    good=[i for i in candidates if math.isfinite(values[i])]
    if not good:return float('nan')
    v=[F(str(float(values[i]))) for i in good];n=len(v)
    if recipe=='median':
        s=sorted(v);return float(s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2)
    if recipe=='min_rank':return float(min(v))
    if recipe=='family_mean':
        families={x.split('_')[0] for x in names};means=[]
        for family in sorted(families):
            all_ids=[i for i,name in enumerate(names) if name.split('_')[0]==family]
            ids=[i for i in good if i in all_ids]
            if len(all_ids)>=3 and ids:means.append(sum(F(str(float(values[i]))) for i in ids)/len(ids))
        return float(sum(means)/len(means)) if means else float('nan')
    if recipe in ('IC_weighted','trailing_IC60','trailing_IC120'):
        den=sum(F(str(float(stat[i]))) for i in candidates)
        return float(sum(F(str(float(values[i])))*F(str(float(stat[i]))) for i in good)/den/n) if den else 0.
    if recipe in ('vote_top10','consensus_reverse'):
        answer=sum(values[i]>=.9 for i in good)/n;return -answer if recipe=='consensus_reverse' else answer
    if recipe=='borda_top30':return float(sum(x for x in v if x>=F('0.7'))/n)
    if recipe=='disagreement':
        if n<2:return float('nan')
        mean=sum(v)/n;return math.sqrt(float(max(F(0),sum(x*x for x in v)/n-mean*mean)))
    return float(sum(v)/n)

def validate(parent,work,factory):
    terminal=work/'recipe_reference.json'
    if terminal.exists():
        result=K.read(terminal)
        for r in result['identities']:
            if K.sha(r['path'])!=r['sha256']:raise ValueError('recipe_proof_input_changed')
        return result
    sources={p.stem:K.read(p) for p in sorted((parent/'rank_scores').glob('*.json'))};names=sorted(sources)
    with np.load(work/'ic.npz',allow_pickle=False) as z:stats={k:z[k] for k in ('static','L60','L120')}
    rows=[]
    for recipe,receipt in factory.items():
        K.wait()
        with np.load(receipt['path'],allow_pickle=False) as z:actual=z['score'].astype(float)
        where=np.argwhere(np.isfinite(actual));chosen=where[np.unique(np.linspace(0,len(where)-1,min(5,len(where)),dtype=int))] if len(where) else []
        samples=[]
        for t,j in chosen:
            values=[]
            for name in names:
                K.wait()
                with np.load(sources[name]['path'],allow_pickle=False) as z:values.append(float(z['ranks'][t,j]))
            expected=scalar(recipe,values,names,stats['static'][t],stats['L60'][t],stats['L120'][t])
            error=abs(expected-float(actual[t,j]));samples.append(dict(row=int(t),column=int(j),actual=float(actual[t,j]),expected=expected,error=error,matched=math.isfinite(error) and error<=1e-6))
        rows.append(dict(recipe=recipe,samples=samples,accepted=len(samples)==5 and all(x['matched'] for x in samples)))
    identities=[K.Q.fingerprint(work/'ic.npz'),K.Q.fingerprint(K.BASE/'RESCAN_NEXT/score_factory.py'),K.Q.fingerprint(K.HERE/'recipe_reference.py')]
    identities += [K.Q.fingerprint(r['path']) for r in factory.values()]
    result=dict(accepted=all(r['accepted'] for r in rows),recipes=rows,identities=identities,
        scope='five scalar Fraction aggregation samples PER recipe; lagged IC inputs separately pinned original implementation',
        float32_output_tolerance=1e-6)
    K.save(terminal,result);return result
