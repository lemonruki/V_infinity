"""One factor at a time; original signed rank order and immutable F-NEW parts.

Absent certified grids are pending evidence, NEVER zero-filled or labelled invalid.
"""
import gc
import numpy as np
import kernel as K
BASE=K.BASE
RANK=BASE/'RESCAN/families/R1/20261027T033006_604551/rank_scores'
WINDOWS={'W0':('20160101','20191231'),'W2':('20200101','20211231'),'W3':('20220101','20231229')}
_legacy=None
_last=(None,None)

def price_volume_class(record):
    """R63: source-domain class, never inferred from returns or panel availability."""
    if record.get('kind')=='F_NEW':return False
    fields=record.get('required_fields',[])
    nonprice_prefix=('fin_','holder_','ev_','top10_','unlock_','pledge_')
    category=str(record.get('category',record.get('family',''))).lower()
    return not (category in ('fundamental','financial','shareholder','event') or
                any(x.startswith(nonprice_prefix) for x in fields))

def legacy_score(record):
    global _legacy,_last
    if _legacy is None:
        K.wait();api,b,u,dates,codes,m,base=K.A.load()
        items,functions,_=K.A.catalog();_legacy=(dates,codes,base,items,functions)
        del api,b,u,m
    dates,codes,base,items,functions=_legacy
    if _last[0]!=record['name']:
        K.wait();full=K.A.score(record['name'],base,items,functions)
        cut=sum(d<='20211231' for d in dates)
        short=K.A.score(record['name'],K.A.truncate(base,cut),items,functions)
        if not np.allclose(full[:cut],short,rtol=0,atol=1e-10,equal_nan=True):raise K.Q.BoundaryError('legacy_W2_future_prefix_difference:'+record['name'])
        K.save(K.HERE/'runs/source_proofs'/(record['name']+'.json'),dict(
            factor=record['name'],matched=True,cutoff=dates[cut-1],tolerance=1e-10,
            formula=record['source'],input_manifest=K.Q.fingerprint(K.A.I.RELEASE/'manifest.json'),
            signed_raw_float64=True,old_traded_only_rank_cache_not_used_for_mine=True))
        _last=(record['name'],full)
    return dates,codes,_last[1]

def catalog():
    import orchestration as O
    mixed_source=O.mixed()
    supplement=mixed_source.install()['legacy_scores']
    K.sys.path.insert(0,str(BASE/'R1_NEW'));import contracts as C
    runtime,fn_frozen,identity=C.verify_source()
    items,_,frozen=K.A.catalog();out=[]
    ledger=BASE/'RESCAN/trials.jsonl'
    prior=[K.json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines() if line.strip()]
    prior=[r for r in prior if r.get('family')=='rescan_v2/R1' and r.get('event')=='registered' and K.Path(r['root']).resolve()==RANK.parent.resolve()]
    if len(prior)!=1:raise ValueError('unique_original_R1_rank_provenance_required')
    original=prior[0]['config']
    if original['frozen_files']!=frozen:raise ValueError('frozen_direction_differs_from_cached_R1')
    for name,r in sorted(items.items()):
        receipt=RANK/(name+'.json')
        # Raw-source requirements, not observed performance, fix window class.
        price=price_volume_class(r)
        parent=original['formula_sources'].get(name,{})
        provenance=parent.get('direction')==r['direction'] and parent.get('source')==r['source_identity']
        out.append(dict(name=name,price_volume=price,direction=r['direction'],kind='legacy',
            available=(receipt.exists() or name in supplement) and provenance,supplement_part=supplement.get(name),receipt=str(receipt) if receipt.exists() else None,
            required_fields=r['required_fields'],source=r['source_identity'],
            missing=[] if name in supplement else r.get('missing_published_grids',[]),bound_grids=r.get('missing_published_grids',[]) if name in supplement else [],family=r['category']))
    frozen=fn_frozen
    for r in frozen:
        name=r['id'];part=runtime['panel_parts'].get(name)
        out.append(dict(name=name,price_volume=False,direction=r['direction_prior'],
            kind='F_NEW',available=part is not None,part=part,discovery=r['discovery_eligible'],
            family=r['category'],missing=['top10_floatholders'] if name in ('FN43','FN45') else []))
    for r in out:
        # Actual training-only signed-rank signatures are grouped AFTER runs.
        # Do not infer selection aliases from a whole-period (includes W3) hash.
        r['alias_group']=r['name']
        r['selection_scope']='W2-only' if r['kind']=='legacy' and not r['price_volume'] else 'W2' if r['price_volume'] else 'W0+W2'
        r['W0_certified']=r['kind']=='F_NEW' and r['available']
    return out

def aligned(record,window,dates,codes):
    if not record['available']:return None,'missing_certified_source_grid'
    if record['kind']=='F_NEW':
        K.sys.path.insert(0,str(BASE/'R1_NEW'));import contracts as C
        return C.factor(record['part'],record['name'],dates,codes)*record['direction'],None
    if window=='W0':return None,'legacy_rank_cache_has_no_W0_certified_score'
    if record.get('supplement_part'):
        import orchestration as O;return O.mixed().legacy(record,dates,codes),None
    dd,cc,a=legacy_score(record);di={d:i for i,d in enumerate(dd)};ci={c:i for i,c in enumerate(cc)}
    if any(d not in di for d in dates) or any(c not in ci for c in codes):raise ValueError('raw_score_axis_coverage_mismatch')
    return a[np.ix_([di[d] for d in dates],[ci[c] for c in codes])],None

def windows(record):
    for w,(lo,hi) in WINDOWS.items():
        if w=='W0' and (record['price_volume'] or record.get('selection_scope')=='W2-only'):continue
        dates,codes,m,_=K.market(lo,hi)
        score,missing=aligned(record,w,dates,codes)
        if missing is None and np.any(np.isfinite(score)&m['pool']):yield w,dates,m,score
        del m,score;gc.collect()
