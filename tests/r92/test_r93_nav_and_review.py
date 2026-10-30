import ast,importlib.util,io,json,types
from pathlib import Path
import pytest
from vinf.bt import planfill as PF
from vinf.bt.frozen import FrozenLedger
from test_r92_auction_integration import executor,phase,DAYS,NOW
ROOT=Path(__file__).resolve().parents[2]
def helper():
 p=ROOT/'tools/review/r93_shadow.py';spec=importlib.util.spec_from_file_location('_r93_shadow_checks',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_null_nav_chain_phase_restore_and_final_zero_are_compatible(tmp_path,phase):
 ex=executor(tmp_path);ex.ledger.append_plan(DAYS[0],[],now=NOW)
 ex.ledger.append_fill(DAYS[1],[],None,[],now=NOW,state=dict(cash=300000,positions=[],inception_dec=DAYS[0],nav_pending=True,rebalance=True))
 assert ex.ledger.verify_chain('fills')==(True,0) and PF._am_exec_line_exists(ex.ledger,DAYS[1])
 assert not PF._day_already_marked(ex.ledger,DAYS[1],'nav_only')
 ex.restore_from_ledger({DAYS[0]:0});assert ex.eng.cash==300000
 ex.ledger.append_fill(DAYS[1],[],0,[],now=NOW,state=dict(cash=0,positions=[],nav_pending=False,rebalance=True))
 assert ex.ledger.verify_chain('fills')==(True,0) and PF._day_already_marked(ex.ledger,DAYS[1],'nav_only')
 assert helper().last_final(ex.ledger.fill_file,DAYS[1])['nav']==0

def test_notifications_read_plans_not_pending_fills(tmp_path,monkeypatch):
 from vinf.ops import notify
 ledger=FrozenLedger('fixture',root=tmp_path);ledger.append_plan(DAYS[0],[],now=NOW)
 ledger.append_fill(DAYS[1],[],None,[],now=NOW)
 monkeypatch.setattr(notify,'ACCOUNTS_DIR',str(tmp_path))
 lines=notify._plan_summary_lines('fixture',accounts=(('fixture',300000),))
 assert lines and any(DAYS[0] in line for line in lines)

def test_r9_raw_observer_preserves_null_without_numeric_cast(tmp_path):
 source=Path(__file__).parent/'nav_readers/r9_checkpoint_source.py'
 tree=ast.parse(source.read_text('utf-8'))
 node=next(n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='TP' and ast.literal_eval(n.test.comparators[0])=='0927')
 raw=json.dumps(dict(date=DAYS[1],nav=None,state=dict(nav_pending=True)))+'\n';lines=[]
 ns=dict(TP='0927',TODAY=DAYS[1],log=lines.append,json=json,os=__import__('os'),
         glob=types.SimpleNamespace(glob=lambda p:['fixture/fills.jsonl'] if p.endswith('fills.jsonl') else []),
         open=lambda *a,**k:io.StringIO(raw),job_latest=lambda name:('nonexistent',{}),grep_p0=lambda paths:[])
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
 assert any('"nav": null' in line for line in lines)

def test_shadow_missing_nav_is_NOT_READY_and_difference_is_explicit():
 m=helper();assert m.compare_rows(None,{})['status']=='NOT_READY'
 a=dict(nav=300000,state=dict(cash=100,positions=[]));b=dict(nav=300001,state=dict(cash=101,positions=[]))
 r=m.compare_rows(a,b);assert r['status']=='DIFFERENCES_REQUIRE_REVIEW' and not r['fields']['nav']['equal']
 assert m.compare_rows(a,a)['status']=='MATCH'

def test_known_unapproved_review_gate_cannot_start_real_work(tmp_path,monkeypatch):
 m=helper();monkeypatch.setattr(m,'ROOT',tmp_path)
 assert m.approval()['status']=='NOT_READY'

def test_shadow_runtime_union_includes_new_modules_and_keeps_production_bytes(tmp_path,monkeypatch):
 m=helper();prod=tmp_path/'production';candidate=tmp_path/'candidate';runtime=tmp_path/'runtime'
 for root,rel,value in [(prod,'vinf/existing.py','old'),(prod,'scripts/dependency.py','dependency'),
                        (candidate,'vinf/existing.py','new'),(candidate,'vinf/new_auction.py','new module')]:
  p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf-8')
 monkeypatch.setattr(m,'PROD',prod);monkeypatch.setattr(m,'ROOT',candidate)
 records=m.build_runtime(runtime)
 assert (runtime/'vinf/new_auction.py').read_text()=='new module' and (runtime/'vinf/existing.py').read_text()=='new'
 assert (runtime/'scripts/dependency.py').read_text()=='dependency' and (prod/'vinf/existing.py').read_text()=='old'
 assert next(r for r in records if r['target']['path'].endswith('new_auction.py'))['production_source'] is None
