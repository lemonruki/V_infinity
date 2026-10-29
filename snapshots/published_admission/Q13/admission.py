"""Q13 four publication checks. Descriptive result on any failure; no writes."""
from pathlib import Path
from hashlib import sha256
import json,math,re
RELEASE_MANIFEST=Path(r'D:\stockdb\data_release\mvp_2020_2023_v1\manifest.json')
REFERENCE=Path(r'D:\stockdb\review\gpt_queue\Q12\reference.py')
RELEASE_MANIFEST_V11=Path(r'D:\stockdb\data_release\mvp_2020_2023_v1.1\manifest.json')
POOL_REFERENCE=Path(r'D:\stockdb\review\gpt_queue\R44\pool_reference.py')
RELEASE_MANIFEST_V2=Path(r'D:\stockdb\data_release\mvp_201506_2023_v2\manifest.json')
V2_SHA='4657bdb22931a5017ebb3b11aebd05d29982c98bd2ee5dba3a8f5348a9ecfede'
V11_SHA='c04aecf5fc7eb8c67800dee9b7129e7518def360d1d4252e9903417b34954843'

def v2_verified(published):
    """Metadata only. Does not authorize a data read or bypass S10."""
    try:
        if Path(published['path']).resolve()!=RELEASE_MANIFEST_V2.resolve():return False
        if published['sha256']!=V2_SHA or digest(RELEASE_MANIFEST_V2)!=V2_SHA:return False
        m=json.loads(RELEASE_MANIFEST_V2.read_text(encoding='utf-8'))
        if m['version']!='mvp_201506_2023_v2' or m['publication_status']!='published':return False
        if m['period']!=['20150601','20231229'] or m['evaluation_period']!=['20160101','20231229']:return False
        w=m['warmup_2015']
        if w['read'] is not True or w['evaluation_allowed'] is not False or w['period']!=['20150601','20151231'] or w['observed_session_dates']!=146:return False
        parent=m['parent_manifest']
        if Path(parent['path']).resolve()!=RELEASE_MANIFEST_V11.resolve() or parent['sha256']!=V11_SHA or digest(RELEASE_MANIFEST_V11)!=V11_SHA:return False
        for name in ('W0_manifest','checks','reader'):
            item=m[name]
            if not sha(item['sha256']) or digest(item['path'])!=item['sha256']:return False
        checks=json.loads(Path(m['checks']['path']).read_text(encoding='utf-8'))
        rows=checks['truncation']
        return len(rows)==220 and all(row.get('matched') is True for row in rows)
    except Exception:return False
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def sha(value):return isinstance(value,str) and bool(re.fullmatch(r'[0-9a-f]{64}',value))
def admission_check(result_dir):
    root=Path(result_dir);failures=[]
    try:meta=json.loads((root/'run_meta.json').read_text(encoding='utf-8'))
    except Exception as e:return {'pass':False,'failures':['run_meta_unreadable:'+type(e).__name__]}
    # Do not open a reconciliation report for a forbidden period.
    period=meta.get('period') or []
    published=meta.get('release_manifest') or {}
    try:is_v2=Path(published.get('path','')).resolve()==RELEASE_MANIFEST_V2.resolve()
    except Exception:is_v2=False
    lower='20160101' if is_v2 else '20200101'
    if not isinstance(period,(list,tuple)) or len(period)!=2 or not all(isinstance(x,str) and re.fullmatch(r'\d{8}',x) for x in period) or not lower<=period[0]<=period[1]<='20231229':return {'pass':False,'failures':['period_outside_design_cap']}
    try:
        chosen=Path(published['path']).resolve()
        ok=chosen==RELEASE_MANIFEST.resolve() and published['sha256']==digest(RELEASE_MANIFEST)
        if chosen==RELEASE_MANIFEST_V11.resolve():
            child=json.loads(RELEASE_MANIFEST_V11.read_text(encoding='utf-8'));parent=child['parent_manifest']
            ok=published['sha256']==digest(RELEASE_MANIFEST_V11) and child['version']=='mvp_2020_2023_v1.1' and child['publication_status']=='published' and Path(parent['path']).resolve()==RELEASE_MANIFEST.resolve() and parent['sha256']==digest(RELEASE_MANIFEST)=='f8a6cae82fccc185aa81b240962277ab3cf6c3fc7d3d8fd819c749cff1ef5145'
        if is_v2:ok=v2_verified(published)
    except Exception:ok=False
    if not ok:failures.append('release_manifest_sha')
    reference=meta.get('reference_implementation') or {}
    try:
        expected=POOL_REFERENCE if meta.get('reference_kind')=='monthly_pool_fixed_slots' else REFERENCE
        ok=Path(reference['path']).resolve()==expected.resolve() and reference['sha256']==meta.get('reference_sha256')==digest(expected)
    except Exception:ok=False
    if not ok:failures.append('reference_implementation_sha')
    try:
        path=Path(meta['reconciliation_file'])
        if path.resolve()!=(root/'independent_reconciliation.json').resolve():raise ValueError('fixed_reconciliation_path')
        data=json.loads(path.read_text(encoding='utf-8'))
        diffs=[float(data[k]) for k in ('max_abs_cash_diff','max_abs_nav_diff','max_abs_share_diff')]
        ok=int(data['daily_samples'])>=1 and all(math.isfinite(x) and abs(x)<=1e-9 for x in diffs)
    except Exception:ok=False
    if not ok:failures.append('independent_reconciliation')
    header=sha(meta.get('code_sha256')) and sha(meta.get('reference_sha256')) and isinstance(meta.get('experiment_id'),str) and bool(meta['experiment_id'].strip()) and sha(meta.get('config_sha256'))
    if not header:failures.append('required_header_fields')
    return {'pass':not failures,'failures':failures}
