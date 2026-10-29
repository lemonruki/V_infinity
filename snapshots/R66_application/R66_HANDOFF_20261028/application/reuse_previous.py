"""Reuse only pinned unchanged role results. Never select a source by W3 return."""
import kernel as K
_mine=None;_portraits=None
def index(kind):
 root=K.BASE/'ROLE_PIPELINE_20261028/runs'/kind;summary=root/'result.json'
 if not summary.exists():return {}
 rows=K.read(summary)['records'];out={}
 for row in rows:
  receipt=row['result'] if kind=='mine' else row
  path=K.Path(receipt['path']);name=path.parent.name
  if path.resolve().parent.parent!=root.resolve():raise ValueError('prior_role_receipt_path')
  out[name]=receipt
 return out
def mine(record):
 global _mine
 if record.get('supplement_part'):return None
 if _mine is None:_mine=index('mine')
 receipt=_mine.get(record['name'])
 if not receipt:return None
 if K.sha(receipt['path'])!=receipt['sha256']:raise ValueError('prior_role_result_changed')
 value=K.read(receipt['path']);old=value.get('record',{})
 if value.get('status')!='computed':return None
 for key in ('kind','direction','price_volume','selection_scope'):
  if old.get(key)!=record.get(key):return None
 if record['kind']=='F_NEW' and old.get('part')!=record.get('part'):return None
 if record['kind']=='legacy' and old.get('source')!=record.get('source'):return None
 required=('W2',) if record['price_volume'] or record.get('selection_scope')=='W2-only' else ('W0','W2')
 if any(w not in value.get('window_rank_signatures',{}) for w in required):return None
 return dict(value,reused_from=receipt,reuse_rule='same_signed_source_and_window_scope_only_no_return_selection')
def portrait(record):
 global _portraits
 if record.get('supplement_part'):return None
 mine_result=K.HERE/'runs/mine'/record['name']/'result.json'
 if not mine_result.exists() or 'reused_from' not in K.read(mine_result):return None
 if _portraits is None:_portraits=index('portrait')
 r=_portraits.get(record['name'])
 if r is None:return None
 if K.sha(r['path'])!=r['sha256']:raise ValueError('prior_portrait_changed')
 return dict(K.read(r['path']),reused_from=r)
