"""Immutable partitioned v2 reader: W0 extension plus SHA-bound v1.1, no duplicate parent data."""
from pathlib import Path
import json,sys
sys.path.insert(0,r'D:\stockdb\review\gpt_queue\V2')
import v2_common as V
ROOT=V.TARGET
_MANIFEST=None

def ranges(start,end,purpose='evaluation',family=None):
    from datetime import datetime
    if not all(isinstance(x,str) and len(x)==8 and x.isdigit() for x in (start,end)):raise ValueError('YYYYMMDD_required')
    for x in (start,end):datetime.strptime(x,'%Y%m%d')
    if not '20150601'<=start<=end<='20231229':raise V.Q.BoundaryError('v2_range_no_pre201506_or_2024')
    if purpose not in ('warmup','evaluation','publication'):raise ValueError('usage_required')
    if purpose=='evaluation' and start<'20160101':raise V.Q.BoundaryError('2015_warmup_not_evaluation')
    if purpose=='warmup' and end>'20151231':raise V.Q.BoundaryError('warmup_only_2015H2')
    if purpose=='publication' and family!='v2_release':raise ValueError('publication_reader_reserved')
    parts=[]
    if start<='20191231':parts.append(('W0',start,min(end,'20191231')))
    if end>='20200101':parts.append(('parent',max(start,'20200101'),end))
    return parts

def load(table,family,start,end,fields=None,*,purpose='evaluation'):
    parts=ranges(start,end,purpose,family)
    if family not in {'v2_release','F_NEW','R1-new','MF1','M1'}:raise ValueError('v2_family_required')
    manifest=json.loads(Path(_MANIFEST or ROOT/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('version')!='mvp_201506_2023_v2' or manifest.get('publication_status')!='published':raise ValueError('v2_not_published')
    if manifest['parent_manifest']['sha256']!=V.PARENT_SHA:raise ValueError('v2_parent_binding')
    V.parent();frames=[]
    import pandas as pd
    for kind,lo,hi in parts:
        if kind=='parent':
            api=V.module(V.PARENT.parent/'vinf_release.py','_v2_parent_reader')
            api.parent()._guard(lo,hi,family)
            item=V.parent()['files'].get(table)
            if item is None:raise ValueError('v2_unknown_parent_table')
        else:
            partition=manifest['W0_manifest'];path=Path(partition['path'])
            if V.Q.fingerprint(path)['sha256']!=partition['sha256']:raise ValueError('v2_partition_binding')
            part=json.loads(path.read_text(encoding='utf-8'));item=part['files'].get(table)
            if item is None:raise ValueError('v2_unknown_table')
            V.authorize(family,lo,hi,usage=purpose)
        import duckdb
        from stable_arrow import fetch
        con=duckdb.connect(':memory:',config={'memory_limit':'2GB','threads':'2'})
        try:
            view="read_parquet('"+item['path'].replace("'","''")+"')"
            names=[r[0] for r in con.execute('DESCRIBE SELECT * FROM '+view).fetchall()]
            if fields is not None and (not isinstance(fields,(list,tuple)) or not fields or any(f not in names for f in fields)):raise ValueError('known_fields_required')
            quote=lambda x:'"'+x.replace('"','""')+'"'
            axis='date' if table in ('bars','universe_daily','suspended') else 'f_ann_date'
            frame=fetch(con,'SELECT '+','.join(quote(x) for x in (names if fields is None else fields))+' FROM '+view+' WHERE '+quote(axis)+' BETWEEN ? AND ? ORDER BY ALL',[lo,hi])
        finally:con.close()
        frames.append(frame)
    # Boundary periods are disjoint; no keep-last dedup that could silently rewrite revisions.
    result=pd.concat(frames,ignore_index=True).sort_values(list(frames[0].columns),kind='stable',na_position='last').reset_index(drop=True) if len(frames)>1 else frames[0]
    result.attrs.update(data_use=purpose,evaluation_allowed=purpose=='evaluation',warmup_period=['20150601','20151231'])
    return result

def available_at(frame,date):
    ranges(date,date,'warmup' if date<'20160101' else 'evaluation')
    if 'f_ann_date' not in frame:raise ValueError('f_ann_date_required')
    return frame.loc[(frame.f_ann_date.astype('string')<date).fillna(False)].copy()
