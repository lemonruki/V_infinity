"""Post-review-only mechanical observation. Never install code or write live accounts."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import hashlib,importlib.util,json,os,shutil,sys,time,uuid
ROOT=Path(__file__).resolve().parents[2];PROD=Path(r'D:\stockdb\vinf_factors');WORK=ROOT/'zcode_shadow';BJ=timezone(timedelta(hours=8))
ACCOUNTS=(('main_300k',300000),('main_500k',500000))
def fp(path):
 p=Path(path);data=p.read_bytes();return dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def approval():
 path=ROOT/'REVIEW_APPROVAL.json'
 if not path.exists():return dict(status='NOT_READY',reason='R93_rereview_not_approved')
 v=read(path);publication=ROOT/'PUBLICATION_RECEIPT.json'
 if not publication.exists():return dict(status='NOT_READY',reason='revision_not_published')
 if v.get('approved') is not True or v.get('reviewed_commit')!=read(publication)['commit'] or v.get('release_sha256')!=fp(ROOT/'RELEASE.json')['sha256']:
  return dict(status='FAIL',reason='review_approval_identity_mismatch')
 for item in read(ROOT/'RELEASE.json')['files']:
  if fp(item['path'])!=item:return dict(status='FAIL',reason='issued_artifact_changed')
 sys.path.insert(0,str(ROOT));from check_delivery import judge
 if judge(ROOT)['status']!='PASS':return dict(status='FAIL',reason='acceptance_identity_changed')
 return dict(status='PASS',approval=fp(path))
def registry_check():
 # Source candidate only. verify() has no quota-consuming guard invocation.
 sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
 import registry_tool
 from vinf.research import protocol as P
 if Path(P.__file__).resolve()!=ROOT/'vinf/research/protocol.py':raise RuntimeError('candidate_protocol_import_identity')
 paths=[Path(P.UNSEAL_REGISTRY),Path(P.chain_path()),Path(P.UNSEAL_LOG_P),Path(P.EXPERIMENTS_P)]
 before={str(p):fp(p) if p.exists() else None for p in paths}
 result=registry_tool.verify()
 after={str(p):fp(p) if p.exists() else None for p in paths}
 status='NOT_READY' if before!=after else 'PASS' if not result['problems'] else 'FAIL'
 out=ROOT/'zcode_registry'/datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f')/'result.json'
 write(out,dict(status=status,verification=result,before=before,after=after,files_observed_unchanged=before==after,writes_performed=False));print(out);return 0 if status=='PASS' else 2 if status=='NOT_READY' else 1
def copy_file(source,target):
 source=Path(source);target=Path(target)
 if source.is_symlink():raise ValueError('symlink_source_rejected')
 if source.stat().st_size>16*1024**2:raise ValueError('bounded_small_file_copy_limit')
 before=fp(source);target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb') as f:f.write(source.read_bytes())
 if fp(source)!=before or fp(target)['sha256']!=before['sha256']:raise RuntimeError('source_changed_during_copy')
 return dict(source=before,target=fp(target))
def build_runtime(runtime):
 # Union is essential: auction/prod_reliability/audit are new PR files and
 # therefore do not exist in the not-yet-upgraded production tree.
 sources=[]
 for directory in ('vinf','scripts'):
  relatives=set()
  for tree in (PROD,ROOT):
   relatives.update(p.relative_to(tree) for p in (tree/directory).rglob('*.py') if '__pycache__' not in p.parts)
  for rel in sorted(relatives):
   p=PROD/rel;overlay=ROOT/rel;source=overlay if overlay.exists() else p
   tree=ROOT if overlay.exists() else PROD
   if not source.resolve().is_relative_to(tree.resolve()):raise ValueError('runtime_source_reparse_escape')
   record=copy_file(source,runtime/rel);record['production_source']=fp(p) if p.exists() else None
   record['production_path']=str(p);sources.append(record)
 return sources
def prepare():
 if '092000'<=datetime.now(BJ).strftime('%H%M%S')<'221100':print('NOT_READY_prepare_after_evening_close_or_before_0920');return 2
 if WORK.exists():raise FileExistsError('shadow_workspace_already_exists_no_reset')
 checks=sorted((ROOT/'zcode_registry').glob('*/result.json'))
 if not checks or read(checks[-1]).get('status')!='PASS':print('NOT_READY_registry_check_required');return 2
 for account,_ in ACCOUNTS:
  rows=(PROD/'accounts'/account/'fills.jsonl').read_text('utf-8-sig').splitlines()
  last=json.loads(next(line for line in reversed(rows) if line.strip()))
  if last.get('nav') is None or (last.get('state') or {}).get('nav_pending',False):print('NOT_READY_production_latest_close_not_final');return 2
 runtime=WORK/'runtime';sources=build_runtime(runtime)
 snapshots=[]
 for account,_ in ACCOUNTS:
  for name in ('plans.jsonl','fills.jsonl','state.json'):
   p=PROD/'accounts'/account/name
   if p.exists():snapshots.append(copy_file(p,WORK/'accounts'/account/name))
 write(WORK/'PREPARED.json',dict(sources=sources,account_copies=snapshots,production_modified=False,review=approval()))
 print(WORK/'PREPARED.json');return 0
def sync_plans():
 for account,_ in ACCOUNTS:
  source=PROD/'accounts'/account/'plans.jsonl';target=WORK/'accounts'/account/'plans.jsonl'
  before=fp(source);raw=source.read_bytes();old=target.read_bytes() if target.exists() else b''
  if fp(source)!=before or not raw.startswith(old):raise ValueError('production_plan_not_stable_append_only')
  with target.open('ab') as f:f.write(raw[len(old):])
def production_snapshot(folder):
 result=[]
 for account,_ in ACCOUNTS:
  for name in ('plans.jsonl','fills.jsonl','state.json'):
   source=PROD/'accounts'/account/name
   if source.exists():result.append(copy_file(source,folder/account/name))
 return result
def run_phase(phase):
 now=datetime.now(BJ);day=now.strftime('%Y%m%d')
 if phase=='am' and not '092530'<=now.strftime('%H%M%S')<='092700':print('NOT_READY_natural_0926_window');return 2
 if phase=='pm' and not '1655'<=now.strftime('%H%M')<'2135':print('NOT_READY_after_fill_pm_before_plan');return 2
 if not (WORK/'PREPARED.json').exists():print('NOT_READY_prepare_first');return 2
 for record in read(WORK/'PREPARED.json')['sources']:
  prod=Path(record['production_path']);observed=fp(prod) if prod.exists() else None
  if fp(record['target']['path'])!=record['target'] or observed!=record['production_source']:
   print('NOT_READY_shadow_or_production_source_changed');return 2
 # Real seal checks remain intact. No quota/path/caller spoofing or unseal patch.
 runtime=WORK/'runtime';sys.path[:0]=[str(runtime),str(runtime/'scripts')]
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 os.environ['VINF_NOTIFY']='off';os.environ['VINF_OPS_ROOT']=str(WORK/'ops')
 from vinf.ops import jobs as J,notify
 from vinf.bt import planfill as PF
 from vinf.research import protocol as P
 from vinf.data.core import connect_ro
 import importlib
 R=importlib.import_module('research_engine')
 if Path(R.__file__).resolve()!=(runtime/'scripts/research_engine.py').resolve():raise ValueError('shadow_research_engine_import_identity')
 for m in (J,PF,P):
  if not Path(m.__file__).resolve().is_relative_to(runtime):raise ValueError('shadow_runtime_import_identity')
 c=connect_ro()
 try:
  c.execute('PRAGMA query_only=ON');row=c.execute("SELECT is_open FROM trade_cal WHERE exchange='SSE' AND cal_date=?",(day,)).fetchone()
 finally:c.close()
 if not row or int(row[0])!=1:print('NOT_READY_not_known_trade_day');return 2
 PF.LEDGER_DIR=str(WORK/'accounts');PF.DRYRUN_LEDGER_DIR=str(WORK/'accounts/_dryrun')
 J.AUCTION_FULL_DIR=str(WORK/'quotes');notify.ALERTS_FILE=str(WORK/'ops/status/ALERTS.md')
 Path(notify.ALERTS_FILE).parent.mkdir(parents=True,exist_ok=True)
 folder=WORK/'days'/day/phase;folder.mkdir(parents=True,exist_ok=False)
 before=production_snapshot(folder/'production_before');sync_plans()
 try:
  if phase=='am':
   collected=J.job_auction_full({})
   write(folder/'collection.json',collected)
   if any(s.get('ok') is False for s in collected.get('steps',[])):raise RuntimeError('shadow_new_format_collection_failed')
   target=now.replace(hour=9,minute=27,second=0,microsecond=0)
   while datetime.now(BJ)<target:time.sleep(max(0,min(10,(target-datetime.now(BJ)).total_seconds())))
   result=J.job_fill_am(dict(started_at=datetime.now(BJ).isoformat()))
  else:result=J.job_fill_pm(dict(started_at=datetime.now(BJ).isoformat()))
  status='PASS' if all(s.get('ok') is not False for s in result.get('steps',[])) else 'FAIL'
  write(folder/'result.json',dict(status=status,phase=phase,day=day,result=result,production_before=before,production_after=production_snapshot(folder/'production_after'),production_install=False))
 except Exception as e:
  import traceback
  (folder/'stderr.log').write_text(traceback.format_exc(),encoding='utf-8')
  write(folder/'result.json',dict(status='FAIL',phase=phase,day=day,error_type=type(e).__name__,reason=str(e),partial_shadow_outputs_preserved=True));raise
 print(folder/'result.json');return 0 if status=='PASS' else 1
def last_final(path,day):
 rows=[]
 with Path(path).open(encoding='utf-8-sig') as f:
  for line in f:
   if line.strip():
    r=json.loads(line)
    if r.get('date')==day and r.get('nav') is not None and not (r.get('state') or {}).get('nav_pending',False):rows.append(r)
 return rows[-1] if rows else None
def compare_rows(production,candidate):
 if production is None or candidate is None:return dict(status='NOT_READY',reason='final_nav_row_missing')
 def holding(r):return sorted((str(p['code']),int(p['shares'])) for p in (r.get('state') or {}).get('positions',r.get('positions',[])))
 out={}
 for name,a,b in [('cash',(production.get('state') or {}).get('cash'),(candidate.get('state') or {}).get('cash')),('positions',holding(production),holding(candidate)),('nav',production.get('nav'),candidate.get('nav'))]:
  out[name]=dict(production=a,candidate=b,equal=a==b)
 # Final PM rows omit AM executions. Collect daily AM+PM fields separately in compare().
 return dict(status='MATCH' if all(x['equal'] for x in out.values()) else 'DIFFERENCES_REQUIRE_REVIEW',fields=out)
def compare():
 reports=[]
 for folder in sorted((WORK/'days').glob('20*')):
  day=folder.name;am=folder/'am/result.json';pm=folder/'pm/result.json'
  if not am.exists() or not pm.exists() or read(am).get('status')!='PASS' or read(pm).get('status')!='PASS':continue
  for account,_ in ACCOUNTS:
   prod=folder/'pm/production_after'/account/'fills.jsonl';shadow=WORK/'accounts'/account/'fills.jsonl'
   row=compare_rows(last_final(prod,day),last_final(shadow,day));row.update(day=day,account=account,production=fp(prod),candidate=fp(shadow))
   executions={}
   for name,path in [('production',prod),('candidate',shadow)]:
    daily=[json.loads(x) for x in path.read_text('utf-8-sig').splitlines() if x.strip()];daily=[x for x in daily if x.get('date')==day]
    executions[name]=[v for r in daily for v in r.get('executions',[])] if any('executions' in r for r in daily) else None
   row['executions']=dict(executions,equal=executions['production']==executions['candidate'],status='UNOBSERVABLE_PRODUCTION_EXECUTIONS' if executions['production'] is None else 'OBSERVED')
   row['difference_explanation']='review each difference against quotes, missing_by_reason, deferred book and execution/valuation sources; not auto-accepted'
   reports.append(row)
 days=sorted({r['day'] for r in reports if sum(s['day']==r['day'] and s.get('status')!='NOT_READY' for s in reports)==2});status='NOT_READY' if len(days)<2 else 'READY_FOR_REVIEW'
 out=WORK/'comparison'/datetime.now(BJ).strftime('%Y%m%dT%H%M%S_%f')/'result.json'
 write(out,dict(status=status,trade_days=days,required_trade_days=2,accounts=reports,installation_approved=False));print(out);return 2 if status=='NOT_READY' else 0
def main():
 gate=approval()
 if gate['status']!='PASS':print(json.dumps(gate,ensure_ascii=False));return 2 if gate['status']=='NOT_READY' else 1
 mode=sys.argv[1] if len(sys.argv)>1 else ''
 if mode=='registry':return registry_check()
 if mode=='prepare':return prepare()
 if mode in ('am','pm'):return run_phase(mode)
 if mode=='compare':return compare()
 raise ValueError('fixed_mode_required')
if __name__=='__main__':raise SystemExit(main())
