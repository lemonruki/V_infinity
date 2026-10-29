"""Additive v1.1 reader; fixed paths only. Parent files are never copied."""
from pathlib import Path
from hashlib import sha256
import importlib.util,json
ROOT=Path(r'D:\stockdb\data_release\mvp_2020_2023_v1.1')
PARENT=Path(r'D:\stockdb\data_release\mvp_2020_2023_v1')
PARENT_SHA='f8a6cae82fccc185aa81b240962277ab3cf6c3fc7d3d8fd819c749cff1ef5145'
TABLES={'bars','universe_daily','suspended','fin_income','fin_balancesheet','fin_cashflow','fina_indicator','forecast','express','stk_holdertrade','repurchase'}
_API=None
_MANIFEST=None
def parent():
    global _API
    if _API is None:
        spec=importlib.util.spec_from_file_location('_v11_parent',PARENT/'vinf_release.py');_API=importlib.util.module_from_spec(spec);spec.loader.exec_module(_API)
    return _API
def available_at(df,date):return parent().available_at(df,date)
def load(table,family,start,end,fields=None):
    api=parent();start=api._date(start);end=api._date(end)
    if start>end or not isinstance(family,str) or not family.strip():raise ValueError('ordered_dates_and_family_required')
    if table not in TABLES:raise ValueError('published_table_required')
    api._guard(start,end,family)
    manifest=json.loads((_MANIFEST or ROOT/'manifest.json').read_text(encoding='utf-8'))
    if manifest['version']!='mvp_2020_2023_v1.1' or manifest['publication_status']!='published':raise ValueError('v11_not_published')
    p=manifest['parent_manifest']
    if Path(p['path']).resolve()!=(PARENT/'manifest.json').resolve() or p['sha256']!=PARENT_SHA or sha256((PARENT/'manifest.json').read_bytes()).hexdigest()!=PARENT_SHA:raise ValueError('parent_manifest_identity')
    if table not in ('stk_holdertrade','repurchase'):return api.load(table,family,start,end,fields)
    import duckdb
    con=duckdb.connect(':memory:',config={'memory_limit':'2GB','threads':'2'})
    try:
        path=ROOT/(table+'.parquet');entry=manifest['files'][table]
        if Path(entry['path']).resolve()!=path.resolve():raise ValueError('event_fixed_path')
        view="read_parquet('"+str(path).replace("'","''")+"')"
        names=[x[0] for x in con.execute('DESCRIBE SELECT * FROM '+view).fetchall()]
        if fields is not None and (not isinstance(fields,(list,tuple)) or not fields or any(x not in names for x in fields)):raise ValueError('known_fields_required')
        quote=lambda n:'"'+n.replace('"','""')+'"'
        return con.execute('SELECT '+','.join(map(quote,fields or names))+' FROM '+view+' WHERE f_ann_date BETWEEN ? AND ? ORDER BY ALL',[start,end]).fetchdf()
    finally:con.close()
