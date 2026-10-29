"""Q6 immutable Parquet reader. No API/network/SQL-source or writable connection."""
from pathlib import Path
import importlib.util,json,re
ROOT=Path(r'D:\stockdb\data_release\mvp_2020_2023_v1')
_MANIFEST=None
_PROTOCOL=None
TABLES={'bars','universe_daily','suspended','fin_income','fin_balancesheet','fin_cashflow','fina_indicator','forecast','express'}
def _date(value):
    if not isinstance(value,str) or not re.fullmatch(r'\d{8}',value):raise ValueError('YYYYMMDD_string_required')
    if not '20200101'<=value<='20231229':raise ValueError('release_date_cap_20231229')
    return value
def _guard(start,end,family):
    global _PROTOCOL
    path=Path(r'D:\stockdb\vinf_factors\vinf\research\protocol.py')
    if _PROTOCOL is None:
        spec=importlib.util.spec_from_file_location('_mvp_release_existing_protocol',path)
        _PROTOCOL=importlib.util.module_from_spec(spec);spec.loader.exec_module(_PROTOCOL)
    _PROTOCOL.guard_range(start,end,unseal=False,purpose='mvp_release_read',study=family)
def load(table,family,start,end,fields=None):
    start=_date(start);end=_date(end)
    if start>end:raise ValueError('ordered_period_required')
    if not isinstance(family,str) or not family.strip():raise ValueError('family_required')
    if table not in TABLES:raise ValueError('published_table_required')
    _guard(start,end,family)
    manifest=json.loads((_MANIFEST or ROOT/'manifest.json').read_text(encoding='utf-8'))
    if manifest['version']!='mvp_2020_2023_v1' or table not in manifest['files']:raise ValueError('published_manifest_table_required')
    import duckdb
    con=duckdb.connect(':memory:',config={'memory_limit':'2GB','threads':'2'})
    try:
        path=ROOT/(table+'.parquet')
        view="read_parquet('"+str(path).replace("'","''")+"')"
        names=[r[0] for r in con.execute('DESCRIBE SELECT * FROM '+view).fetchall()]
        if fields is not None and (not isinstance(fields,(list,tuple)) or not fields or any(n not in names for n in fields)):raise ValueError('known_fields_required')
        selected=list(fields) if fields is not None else names
        quote=lambda n:'"'+n.replace('"','""')+'"'
        date_col='date' if table in ('bars','universe_daily','suspended') else 'f_ann_date'
        sql='SELECT '+','.join(quote(n) for n in selected)+' FROM '+view+' WHERE '+quote(date_col)+' BETWEEN ? AND ? ORDER BY ALL'
        return con.execute(sql,[start,end]).fetchdf()
    finally:con.close()
def available_at(df,date):
    date=_date(date)
    if 'f_ann_date' not in df.columns:raise ValueError('f_ann_date_required')
    values=df['f_ann_date'].astype('string')
    return df.loc[(values<date).fillna(False)].copy()
