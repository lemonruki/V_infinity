import copy
from datetime import datetime, timezone, timedelta
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import types
from unittest.mock import patch
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vinf.bt.engine2 import Engine2,ExecConfig
from vinf.bt.executor import ProductionExecutor
from vinf.bt.frozen import FrozenLedger
from vinf.bt import planfill as PF
from vinf.ops import prod_reliability as R
from vinf.ops import jobs as J,runner

TZ=timezone(timedelta(hours=8))
NOW=datetime(2023,1,6,22,0,tzinfo=TZ)
DAYS=['20230102','20230103','20230104','20230105','20230106']

def base():
    return dict(dates=list(DAYS),codes=np.array(['600001','600002']),T=5,N=2,
        raw_open=np.full((5,2),10.),raw_close=np.full((5,2),11.),
        amount=np.full((5,2),1e9),total_mv=np.full((5,2),5e10),
        traded=np.ones((5,2),bool),delist=np.zeros((5,2),bool),
        one_word_up=np.zeros((5,2),bool),one_word_dn=np.zeros((5,2),bool),
        limit_up_open=np.zeros((5,2),bool),open_le_dn=np.zeros((5,2),bool),
        st_kind=np.zeros((5,2),np.uint8),board=np.array([2,2]),dividends=[])

@pytest.fixture(autouse=True)
def forbid_production_db(monkeypatch):
    real=sqlite3.connect
    def isolated(path,*args,**kwargs):
        if str(path) != ':memory:':
            raise AssertionError('test attempted real database: '+str(path))
        return real(path,*args,**kwargs)
    monkeypatch.setattr(sqlite3,'connect',isolated)

@pytest.fixture
def phase(monkeypatch):
    monkeypatch.setattr(ProductionExecutor,'cal_offset',lambda self,d:DAYS.index(d))
    monkeypatch.setattr('vinf.bt.frozen._prev_trade_date',lambda d:DAYS[DAYS.index(d)-1])

def test_null_nav_is_not_zero_and_closing_is_final(tmp_path,phase):
    ledger=FrozenLedger('test',root=tmp_path)
    ledger.append_fill(DAYS[1],[],None,[],now=NOW,state={'nav_pending':True})
    ledger.append_fill(DAYS[1],[],300000,[],now=NOW,state={'nav_pending':False})
    entries=[json.loads(x) for x in Path(ledger.fill_file).read_text().splitlines()]
    assert entries[0]['nav'] is None and entries[0]['nav_status']=='pending_close'
    assert entries[1]['nav']==300000 and entries[1]['nav_status']=='final'
    assert ledger.verify_chain('fills')==(True,0)

def test_old_chain_is_not_rewritten(tmp_path):
    ledger=FrozenLedger('test',root=tmp_path)
    payload=dict(ts=NOW.isoformat(),date=DAYS[0],trades=[],nav=0,n_positions=0,positions=[])
    h=ledger._make_hash('genesis',payload)
    raw=(json.dumps(dict(**payload,prev='genesis',hash=h))+'\n').encode()
    Path(ledger.fill_file).write_bytes(raw)
    ledger.append_fill(DAYS[1],[],None,[],now=NOW)
    assert Path(ledger.fill_file).read_bytes().startswith(raw)
    assert ledger.verify_chain('fills')==(True,0)

def test_actual_buy_execution_day_and_fee_not_decision_day(tmp_path,phase):
    b=base();ledger=FrozenLedger('test',root=tmp_path)
    ex=ProductionExecutor(b,ExecConfig(capital=300000),ledger,K=1,H=3,inception_date=DAYS[0])
    rec=ex.day(1,plan_codes=['600001'],close_px_available=False)
    assert rec['nav'] is None and rec['nav_status']=='pending_close'
    assert rec['trades']==[] # closed-trade compatibility retained
    fill,=rec['executions']
    assert fill['side']=='BUY' and fill['execution_date']==DAYS[1]
    assert fill['shares']%100==0 and fill['amount']==fill['shares']*fill['price']
    assert fill['fee']>0 and fill['execution_id']
    ex.write_day(rec,now=NOW)
    closing=ex.day(1,plan_codes=None,close_px_available=True,apply_events=False)
    assert closing['executions']==[]
    ex.write_day(closing,now=NOW)
    lines=[json.loads(s) for s in Path(ledger.fill_file).read_text().splitlines()]
    assert sum(len(x['executions']) for x in lines)==1

def test_sell_and_add_have_complete_cash_events():
    b=base();eng=Engine2(b,ExecConfig(capital=300000))
    eng.fill_day([0],0,K=1)
    eng.fill_day([1],1,K=1)
    assert [x['side'] for x in eng.executions]==['BUY','SELL','BUY']
    want=300000+sum(x['amount']-x['fee'] if x['side']=='SELL' else -x['amount']-x['fee'] for x in eng.executions)
    assert eng.cash==pytest.approx(want,abs=1e-8)

def seed_held(root):
    ledger=FrozenLedger('test',root=root)
    ledger.append_plan(DAYS[0],['600001'],now=NOW)
    ledger.append_fill(DAYS[1],[],310000,[dict(code='600001',shares=10000)],now=NOW,
        state=dict(cash=200000,positions=[dict(code='600001',shares=10000,px_in=10,cost=100000,buy_date=DAYS[0])],
                   inception_dec=DAYS[0],nav_pending=False,rebalance=True))
    return ledger

def test_missing_yesterday_plan_nonrebalance_mark_still_written(tmp_path,phase):
    ledger=seed_held(tmp_path)
    rec,_=PF.execute_day_for_account('test',300000,DAYS[1],DAYS[2],None,base=base(),
                                    ledger_root=tmp_path,H=3,nav_only=True,now=NOW)
    assert rec['nav']==310000 and rec['nav_status']=='final'
    assert rec['executions']==[] and ledger.verify_chain('fills')[0]

def test_missing_plan_rebalance_must_stop_without_append(tmp_path,phase):
    ledger=seed_held(tmp_path);before=Path(ledger.fill_file).read_bytes()
    with pytest.raises(ValueError,match='换仓日'):
        PF.execute_day_for_account('test',300000,DAYS[3],DAYS[4],None,base=base(),
                                   ledger_root=tmp_path,H=3,nav_only=True,now=NOW)
    assert Path(ledger.fill_file).read_bytes()==before

def test_missing_plan_nonrebalance_am_does_not_fail(tmp_path,phase):
    seed_held(tmp_path)
    assert PF.execute_day_for_account('test',300000,DAYS[1],DAYS[2],{},base=base(),ledger_root=tmp_path,H=3)==(None,None)

def test_read_timeout_retry_then_single_write():
    events=[];sleeps=[];reads=[];writes=[]
    def read():
        reads.append(1)
        if len(reads)<2:raise sqlite3.OperationalError('database is locked')
        return 9
    value=R.read_retry(read,label='test',sleep=sleeps.append,emit=events.append)
    writes.append(value)
    assert len(reads)==2 and sleeps==[60] and writes==[9] and len(events)==2

def test_read_retries_exhaust_with_three_saved_attempts():
    events=[];sleeps=[]
    def read():raise TimeoutError('sqlite read deadline')
    with pytest.raises(TimeoutError):R.read_retry(read,label='test',sleep=sleeps.append,emit=events.append)
    assert sleeps==[60,60] and len(events)==3

def test_non_timeout_does_not_retry():
    sleeps=[]
    with pytest.raises(sqlite3.OperationalError,match='no such table'):
        R.read_retry(lambda:(_ for _ in ()).throw(sqlite3.OperationalError('no such table')),
                     label='test',sleep=sleeps.append,emit=lambda _:None)
    assert sleeps==[]

def test_shared_budget_does_not_outlive_parent():
    sleeps=[];token=R._deadline.set(80)
    try:
        with pytest.raises(TimeoutError,match='insufficient_budget'):
            R.read_retry(lambda:(_ for _ in ()).throw(TimeoutError()),label='test',clock=lambda:0,
                         sleep=sleeps.append,emit=lambda _:None)
    finally:R._deadline.reset(token)
    assert sleeps==[]

def test_sql_progress_interrupts_and_connection_closes():
    con=sqlite3.connect(':memory:')
    with pytest.raises(sqlite3.OperationalError,match='interrupted'):
        with R.bounded_connection(con,query_seconds=0):
            con.execute('WITH RECURSIVE x(a) AS (VALUES(0) UNION ALL SELECT a+1 FROM x WHERE a<1000000) SELECT SUM(a) FROM x').fetchone()
    with pytest.raises(sqlite3.ProgrammingError):con.execute('select 1')

def test_alert_deduplicates_and_preserves_other_runs(tmp_path):
    rec=dict(job='plan',exit_code=4,ended_at=NOW.isoformat(),exit_reason='bad')
    assert R.record_production_failure(tmp_path,rec)
    assert not R.record_production_failure(tmp_path,rec)
    assert R.record_production_failure(tmp_path,{**rec,'ended_at':(NOW+timedelta(seconds=1)).isoformat()})
    assert not R.record_production_failure(tmp_path,{**rec,'job':'news_collect'})
    assert len((tmp_path/'status/ALERTS_PROD.md').read_text().splitlines())==2

def write_start(root,job,stamp=None):
    p=root/'logs'/job/'20230106_093000.log';p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(f'[{job}] 开始 {stamp or NOW.isoformat()}（timeout=300s）\n',encoding='utf-8')

def test_start_missing_multiple_and_idempotent(tmp_path):
    write_start(tmp_path,'fill_am')
    a=R.check_required_starts(tmp_path,NOW)
    R.check_required_starts(tmp_path,NOW)
    assert a['fill_am']['started'] and sum(x['started'] for x in a.values())==1
    assert len((tmp_path/'status/ALERTS_PROD.md').read_text().splitlines())==3

def test_stale_start_and_latest_not_startup_proof(tmp_path):
    write_start(tmp_path,'plan','2023-01-05T21:35:00+08:00')
    p=tmp_path/'status/plan/latest.json';p.parent.mkdir(parents=True)
    p.write_text(json.dumps(dict(started_at=NOW.isoformat(),exit_code=0)))
    assert not R.check_required_starts(tmp_path,NOW)['plan']['started']

def test_explicit_unseal_alternative_generic_and_corrupt_do_not_count(tmp_path):
    p=tmp_path/'unseal.jsonl'
    p.write_text('\n'.join(['bad',json.dumps(dict(event='start',job='plan',ts=NOW.isoformat())),
        json.dumps(dict(purpose='forward_execution',ts=NOW.isoformat()))]),encoding='utf-8')
    a=R.check_required_starts(tmp_path,NOW,unseal_file=p)
    assert a['plan']['started'] and not a['fill_am']['started']

def test_alerts_top_of_morning_and_evening_report(tmp_path,monkeypatch):
    # Do not call SMTP or holdings/plan/data readers.
    from vinf.ops import notify
    R.record_production_failure(tmp_path,dict(job='plan',exit_code=4,ended_at=NOW.isoformat(),exit_reason='bad'))
    monkeypatch.setattr(notify,'ALERTS_FILE',str(tmp_path/'status/ALERTS.md'))
    monkeypatch.setattr(notify,'now_cn',lambda:NOW)
    monkeypatch.setattr(notify,'_plan_summary_lines',lambda *a,**k:[])
    monkeypatch.setattr(notify,'_system_status_line',lambda:'status')
    monkeypatch.setattr(notify,'_holdings_today',lambda:[])
    monkeypatch.setattr('vinf.bt.frozen._prev_trade_date',lambda _:DAYS[3])
    monkeypatch.setattr(notify,'_send_email',lambda subject,body,*a,**k:body)
    assert notify.send_morning_report().startswith('【生产关键告警】')
    assert notify.send_evening_report().startswith('【生产关键告警】')

def test_runner_new_failure_routes_to_critical_file(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'OPS_ROOT',str(tmp_path))
    monkeypatch.setattr(runner,'_write_summary',lambda:None)
    # Avoid unrelated mail policy/legacy alerts while testing actual runner integration.
    monkeypatch.setattr(runner,'_append_alert',lambda _:None)
    from vinf.ops import notify
    monkeypatch.setattr(notify,'on_job_exit',lambda _:None)
    runner._write_status('plan',dict(job='plan',started_ts='20230106_213500',started_at=NOW.isoformat(),
                                   ended_at=NOW.isoformat(),exit_code=4,exit_reason='read timeout'))
    assert (tmp_path/'status/ALERTS_PROD.md').is_file()

def qa_input():
    import pandas as pd
    return pd.DataFrame([dict(code='sh600001',slot='1500',close=10.,vol=100.,amount=1000.)])

def qa_connection(rows=()):
    con=sqlite3.connect(':memory:')
    con.execute('CREATE TABLE daily(ts_code TEXT, trade_date TEXT, close TEXT, vol TEXT, amount TEXT)')
    con.executemany('INSERT INTO daily VALUES(?,?,?,?,?)',rows)
    return con

@pytest.mark.parametrize('rows,reason',[
    ([], 'source_missing_for_date'),
    ([('600001.SH','20230105','10','1','1')], 'source_missing_for_date'),
    ([('600002.SH','20230106','10','1','1')], 'code_key_mismatch')])
def test_empty_comparison_is_not_fail_or_pass(rows,reason):
    from vinf.data.bars5m import qa_vs_daily
    con=qa_connection(rows)
    try:out=qa_vs_daily(qa_input(),con,'20230106')
    finally:con.close()
    assert out['n_cmp']==0 and out['pass'] is None and out['qa_status']=='not_executed'
    assert out['qa_reason']==reason
    result=R.synthesize_status(out,True)
    assert result['status']=='质检未执行' and not result['quality_accepted']

@pytest.mark.parametrize('close,expected',[(10,True),(12,False)])
def test_nonempty_comparison_keeps_strict_bad_value_gate(close,expected):
    from vinf.data.bars5m import qa_vs_daily
    con=qa_connection([('600001.SH','20230106',str(close),'1','1')])
    try:out=qa_vs_daily(qa_input(),con,'20230106')
    finally:con.close()
    assert out['n_cmp']==1 and out['pass'] is expected
    assert R.synthesize_status(out,True)['ok'] is expected

def test_incomplete_close_is_not_masked_by_empty_qa():
    assert not R.synthesize_status(dict(n_cmp=0,qa_status='not_executed'),False)['ok']

def test_real_job_wrappers_have_shared_read_budgets():
    assert hasattr(J.job_plan,'__wrapped__') and hasattr(J.job_fill_pm,'__wrapped__')
    assert J.JOBS['plan'].timeout_s==600 and J.JOBS['fill_pm'].timeout_s==300

def test_plan_real_prepare_retries_without_replaying_append(tmp_path,monkeypatch):
    import pandas as pd
    from vinf.data import core
    sleeps=[];calls=[]
    def load_base(*args,**kwargs):
        calls.append(kwargs)
        if len(calls)==1:raise TimeoutError('sqlite preparation timeout')
        return base()
    monkeypatch.setitem(sys.modules,'research_engine',types.SimpleNamespace(load_base=load_base))
    monkeypatch.setitem(sys.modules,'vinf.data.integrity',types.SimpleNamespace(integrity_gate=lambda *a:(True,{})))
    monkeypatch.setitem(sys.modules,'vinf.factors',types.ModuleType('vinf.factors'))
    monkeypatch.setitem(sys.modules,'vinf.factors.store',types.SimpleNamespace(
        load_store2=lambda **k:pd.DataFrame([dict(code='600001',score_v2=1.),dict(code='600002',score_v2=2.)])))
    monkeypatch.setattr(core,'connect_ro',lambda:sqlite3.connect(':memory:'))
    monkeypatch.setattr('vinf.bt.engine2.augment_base',lambda b,c:b)
    monkeypatch.setattr(PF,'_window_start',lambda *a,**k:DAYS[0])
    monkeypatch.setattr(PF,'_code_names',lambda *a:{})
    monkeypatch.setattr(PF,'_next_trade_date',lambda *a:'20230109')
    monkeypatch.setattr(PF,'read_retry',lambda f,**k:R.read_retry(f,**k,sleep=sleeps.append))
    plan,ledger=PF.plan_next_day('test',300000,decision_date=DAYS[-1],ledger_root=tmp_path)
    assert len(calls)==2 and sleeps==[60] and len(plan['targets'])==2
    assert len(Path(ledger.plan_file).read_text().splitlines())==1

def test_fill_pm_real_read_retry_does_not_repeat_account_writes(tmp_path,monkeypatch):
    calls=[];writes=[];sleeps=[]
    def connect(*a,**k):
        calls.append(1)
        if len(calls)==1:raise sqlite3.OperationalError('database is locked')
        con=qa_connection([('600001.SH',DAYS[-1],'10','1','1')])
        return con
    realconnect=sqlite3.connect
    def local_memory_connect(*a,**k):
        if a[0]==':memory:':return realconnect(*a,**k)
        return connect(*a,**k)
    monkeypatch.setattr(J,'now_cn',lambda:NOW)
    monkeypatch.setattr(J,'_prev_trade_date',lambda *a:DAYS[-2])
    monkeypatch.setattr(sqlite3,'connect',local_memory_connect)
    monkeypatch.setattr(J,'read_retry',lambda f,**k:R.read_retry(f,**k,sleep=sleeps.append))
    monkeypatch.setattr(PF,'execute_day_for_account',lambda account,*a,**k:(writes.append(account),None))
    result=J.job_fill_pm({})
    assert len(calls)==2 and sleeps==[60] and writes==['main_300k','main_500k']
    assert result['steps'][0]['ok']

def test_runner_empty_qa_is_skip_not_ok_or_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'OPS_ROOT',str(tmp_path))
    monkeypatch.setattr(runner,'_git_commit',lambda:'synthetic')
    monkeypatch.setattr(runner,'_mem_ok',lambda *a:(True,'synthetic'))
    monkeypatch.setattr(runner,'_write_status',lambda *a:None)
    spec=runner.JobSpec('synthetic_empty_qa',lambda rec:{'steps':[dict(name='synthesize',ok=True,qa_status='not_executed')]},30)
    assert runner.run_job(spec)==2
