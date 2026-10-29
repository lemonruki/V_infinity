"""R62: deterministic selection CSV has no W3-derived fields or provenance."""
import csv,io,json
from pathlib import Path
import kernel as K
import role_logic as L

COLUMNS=['factor','role','status','price_volume','family','alias_group','selection_windows','selection_scope','selector','mine','decile_shape_W2','decay_shape_W2','median_phase_excess_W2','decay_usage','details']

def phase_medians(result,window):
    import numpy as np
    values={}
    for mode,selected in result.get('selected_H',{}).get('W2',{}).items():
        h=selected.get('H')
        for c in result.get('cells',[]):
            if c.get('window')==window and c.get('mode')==mode and c.get('H')==h and c.get('fee_per_side')==.0015:
                v=c.get('phase_excess',[])
                if v:values[mode]=dict(H=h,median=float(np.median(v)))
    return json.dumps(values,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def rows(records,results,full=False,portraits=None):
    out=[];aliases=L.alias_map(records,results,full)
    for record in sorted(records,key=lambda x:x['name']):
        r=L.roles(record,results.get(record['name'],{}),include_W3=full)
        if record.get('discovery') is False:r.update(role='',status='control_only',selector=False,mine=False,selection_windows=[],details={'reason':'frozen_MF1_control_not_strategy'})
        elif results.get(record['name'],{}).get('status')=='not_computable':r.update(role='',status='not_computable')
        portrait=(portraits or {}).get(record['name'],{}).get('windows',{})
        out.append(dict(factor=record['name'],role=r['role'],status=r['status'],
            price_volume=record['price_volume'],family=record['family'],alias_group=aliases[record['name']],
            selection_windows=json.dumps(r['selection_windows'],ensure_ascii=False),selection_scope=r.get('selection_scope',record.get('selection_scope','')),selector=r['selector'],mine=r['mine'],
            decile_shape_W2=portrait.get('W2',{}).get('shape','不足'),decay_shape_W2=portrait.get('W2',{}).get('decay_shape','pending_evidence'),median_phase_excess_W2=phase_medians(results.get(record['name'],{}),'W2'),decay_usage='description_only_never_pick_H',
            details=json.dumps(r['details'],ensure_ascii=False,sort_keys=True,separators=(',',':'))))
        if full:
            out[-1]['decile_shape_W3']=portrait.get('W3',{}).get('shape','不足')
            out[-1]['decay_shape_W3']=portrait.get('W3',{}).get('decay_shape','pending_evidence')
            out[-1]['median_phase_excess_W3']=phase_medians(results.get(record['name'],{}),'W3')
    return out

def encode(records,results,full=False,portraits=None):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=COLUMNS+(['decile_shape_W3','decay_shape_W3','median_phase_excess_W3'] if full else []),lineterminator='\n');w.writeheader();w.writerows(rows(records,results,full,portraits));return s.getvalue().encode('utf-8')

def build(root,records,mine_root):
    results={r['name']:K.read(mine_root/r['name']/'result.json') for r in records}
    portraits={}
    for r in records:
        p=K.HERE/'runs/portrait_r64'/r['name']/'result.json'
        if p.exists():portraits[r['name']]=K.read(p)
    root.mkdir(parents=True,exist_ok=True);items={}
    for suffix,full in [('W2',False),('FULL',True)]:
        path=root/('FACTOR_ROLE_TABLE_'+suffix+'.csv');data=encode(records,results,full,portraits)
        if path.exists() and path.read_bytes()!=data:raise ValueError('immutable_role_table_changed_use_new_release')
        if not path.exists():path.write_bytes(data)
        items[suffix]=dict(K.Q.fingerprint(path),selection_allowed=not full,
            uses_W3=full,known_roles=sum(x['status']=='evaluated' for x in rows(records,results,full)))
    manifest=dict(authority=['R-20261028-62','R-20261028-63','R-20261028-64'],role_table_version='v3-v21-R64-descriptive',calibration=__import__('orchestration').calibration_state(),tables=items,selection_input='W2',
        W2_source_windows='price_volume:W2; non_price:W0+W2; legacy uncertified W0 explicitly W2-only',
        FULL_usage='description_only_never_constituent_selection',
        MF1_features='unchanged_frozen60_plus7_missing_flags_NO_role_filter',
        missing_evidence_is_not_invalid=True,
        portrait_summary=K.Q.fingerprint(K.HERE/'runs/portrait_r64/result.json'),
        portrait_release=K.Q.fingerprint(K.HERE.parent/'RELEASE.json'),
        holding_period_selection='unchanged_W2_pick_h_v2_no_decay_input')
    K.save(root/'manifest.json',manifest);return manifest

def selection(path):
    path=Path(path);m=K.read(path.parent/'manifest.json');r=m['tables']['W2']
    if path.name!='FACTOR_ROLE_TABLE_W2.csv' or path.resolve()!=Path(r['path']).resolve():raise ValueError('FULL_or_unregistered_role_table_forbidden')
    if r['uses_W3'] or not r['selection_allowed'] or K.sha(path)!=r['sha256']:raise ValueError('W2_role_identity_or_scope_changed')
    with path.open(encoding='utf-8',newline='') as f:data=list(csv.DictReader(f))
    for row in data:
        if 'W3' in row['selection_windows'] or 'W3' in row['details']:raise ValueError('W3_in_selection_evidence')
    return data,K.Q.fingerprint(path)
