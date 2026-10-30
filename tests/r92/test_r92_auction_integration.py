import copy,csv,json,sqlite3
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import pytest
from vinf.bt import auction as A,auction_io as IO,planfill as PF
from vinf.bt.engine2 import Engine2,ExecConfig
from vinf.bt.executor import ProductionExecutor
from vinf.bt.frozen import FrozenLedger
TZ=timezone(timedelta(hours=8));DAYS=['20230102','20230103','20230104','20230105','20230106']
NOW=datetime(2023,1,3,9,27,tzinfo=TZ)
def base(days=1):
    shape=(days,4)
    return dict(T=days,N=4,dates=DAYS[:days],codes=np.array(['600001','600002','600003','600004']),raw_open=np.full(shape,10.),raw_close=np.full(shape,12.),amount=np.full(shape,1e9),total_mv=np.full(shape,1e10),traded=np.ones(shape,bool),one_word_up=np.zeros(shape,bool),one_word_dn=np.zeros(shape,bool),limit_up_open=np.zeros(shape,bool),open_le_dn=np.zeros(shape,bool),delist=np.zeros(shape,bool),st_kind=np.zeros(shape,np.uint8),board=np.full(4,2),dividends=[])
def quotes():return {str(c):dict(px=10.,name='普通公司',bid1_px=10.,ask1_px=10.1,bid1_vol=100,ask1_vol=100) for c in base()['codes']}
def no_match(q):return dict(q,px=0.,bid1_px=10.,ask1_px=10.1,bid1_vol=100,ask1_vol=100)
@pytest.fixture
def phase(monkeypatch):
    monkeypatch.setattr(ProductionExecutor,'cal_offset',lambda self,d:DAYS.index(str(d)))
    monkeypatch.setattr(ProductionExecutor,'next_exchange_date',lambda self,d:DAYS[DAYS.index(str(d))+1])
    monkeypatch.setattr('vinf.bt.frozen._prev_trade_date',lambda d:DAYS[DAYS.index(str(d))-1])
def executor(tmp_path,days=1,**cfg):return ProductionExecutor(base(days),ExecConfig(capital=300000,**cfg),FrozenLedger('unit',root=tmp_path),K=2,H=3,inception_date=DAYS[0])
def test_three_states_do_not_trust_legacy_proxy():
    assert A.classify(dict(px=0,bid1_px=10,ask1_px=11),None)['status']=='no_auction_match'
    assert A.classify(dict(px=0,suspended=True),None)['status']=='missing_quote'
    assert A.classify(dict(px=10,suspended=True),None)['status']=='matched_quote'
    assert A.classify(dict(px=10),True)['status']=='suspended'
@pytest.mark.parametrize('all_fixes',[False,True])
def test_real_executor_no_match_backfills_and_matches_actual_engine(tmp_path,phase,all_fixes):
    flags={k:all_fixes for k in ('fix_limit_open','fix_sell_defer','fix_susp_mark','fix_delist_lookback')}
    ex=executor(tmp_path,**flags);q=quotes();q['600001']=no_match(q['600001']);t=ex.append_execution_day(DAYS[1],q)
    reference=Engine2(copy.deepcopy(ex.base),copy.deepcopy(ex.cfg));reference.fill_day([0,1,2,3],0,K=2)
    rec=ex.day(t,plan_codes=list(q),close_px_available=False)
    assert ex.eng.positions==reference.positions and ex.eng.cash==reference.cash
    assert rec['executions']==[dict(x,execution_id=rec['executions'][i]['execution_id']) for i,x in enumerate(reference.executions)]
    assert [p['code'] for p in rec['positions']]==['600002','600003']
    assert rec['nav'] is None and all(p['valuation_price'] is None for p in rec['positions'])
    assert ex.base['limit_up_open'].shape==ex.base['one_word_up'].shape and ex.base['open_le_dn'].shape==ex.base['one_word_dn'].shape
    # Close data is introduced only for this later PM invocation.
    ex.base['raw_close'][t,:]=12.;reference.b['raw_close'][t,:]=12.
    closing=ex.day(t,plan_codes=None,close_px_available=True,apply_events=False)
    assert closing['nav']==reference.nav_at(t) and not closing['executions']
def test_missing_quote_skips_and_backfills_without_blocking_account(tmp_path,phase):
    ex=executor(tmp_path);q=quotes();q['600001']=dict(px=0,name='普通公司');t=ex.append_execution_day(DAYS[1],q)
    rec=ex.day(t,plan_codes=list(q),close_px_available=False)
    assert [p['code'] for p in rec['positions']]==['600002','600003'] and rec['nav'] is None
    assert [v['side'] for v in rec['executions']]==['BUY','BUY']
def test_true_close_valuation_source_is_written_in_real_ledger(tmp_path,phase):
    ex=executor(tmp_path,days=2);ex.eng.positions=[dict(j=0,shares=100,px_in=10.,cost=1000.,buy_t=0)];ex.eng.cash=299000.;ex.base['traded'][1,0]=False
    rec=ex.day(1,plan_codes=None,close_px_available=True)
    assert rec['nav']==300200 and rec['positions'][0]['valuation_price']==12. and rec['positions'][0]['valuation_source']=='daily.raw_close'
    ex.write_day(rec,now=NOW);raw=json.loads(Path(ex.ledger.fill_file).read_text('utf-8'))
    assert raw['positions'][0]['valuation_price']==12. and raw['state']['positions'][0]['valuation_source']=='daily.raw_close' and ex.ledger.verify_chain('fills')[0]
def test_deferred_sell_persists_then_sells_once_on_next_nonrebalance_am(tmp_path,phase):
    ex=executor(tmp_path);ex.eng.positions=[dict(j=0,shares=100,px_in=10.,cost=1000.,buy_t=0)];ex.eng.cash=299000
    q=quotes();q['600001']=no_match(q['600001']);t=ex.append_execution_day(DAYS[1],q)
    rec=ex.day(t,plan_codes=['600002','600003'],close_px_available=False);ex.write_day(rec,now=NOW)
    entry=next(iter(rec['r89_deferred_book'].values()));assert entry['next_attempt_date']==DAYS[2] and entry['reason']=='no_auction_match'
    fresh=ProductionExecutor(base(2),ex.cfg,ex.ledger,K=2,H=3,inception_date=DAYS[0]);fresh.restore_from_ledger({d:i for i,d in enumerate(DAYS[:2])})
    assert fresh.has_due_deferred(DAYS[2]);t=fresh.append_execution_day(DAYS[2],quotes());second=fresh.day(t,plan_codes=None,close_px_available=False)
    assert not second['rebalance'] and second['am_events_applied'] and second['deferred_events']==[dict(code='600001',status='sold')]
    assert not any(p['code']=='600001' for p in second['positions']) and not second['r89_deferred_book'] and [f['side'] for f in second['executions']]==['SELL']
    fresh.write_day(second,now=NOW+timedelta(days=1))
    assert PF._am_exec_line_exists(ex.ledger,DAYS[2]) and PF._day_already_marked(ex.ledger,DAYS[2],'execute')
def test_due_sell_reblocks_updates_next_official_date_without_same_day_retry(tmp_path,phase):
    ex=executor(tmp_path,days=2);ex.eng.positions=[dict(j=0,shares=100,px_in=10.,cost=1000.,buy_t=0)];ex.eng.cash=299000
    identity=A.key(ex.eng,ex.eng.positions[0]);ex.r89_deferred_book={identity:dict(code='600001',buy_date=DAYS[0],reason='no_auction_match',last_attempt_date=DAYS[0],next_attempt_date=DAYS[2])}
    q=quotes();q['600001']=no_match(q['600001']);t=ex.append_execution_day(DAYS[2],q);rec=ex.day(t,close_px_available=False)
    assert rec['deferred_events'][0]['status']=='deferred' and ex.r89_deferred_book[identity]['next_attempt_date']==DAYS[3] and not ex.has_due_deferred(DAYS[2]) and not rec['executions']
def test_ledger_restore_never_silently_drops_a_holding(tmp_path):
    ex=executor(tmp_path);ex.ledger.append_fill(DAYS[1],[],300000,[],now=NOW,state=dict(cash=299000,positions=[dict(code='600001',shares=100,px_in=10,cost=1000,buy_date='20200101')]))
    with pytest.raises(ValueError,match='no_silent_drop'):ex.restore_from_ledger({DAYS[0]:0})
def test_official_calendar_not_weekday_guess():
    con=sqlite3.connect(':memory:');con.execute('CREATE TABLE trade_cal(exchange,cal_date,is_open)');con.executemany('INSERT INTO trade_cal VALUES(?,?,?)',[('SSE','20230106','1'),('SSE','20230109','0'),('SSE','20230110','1')]);assert A.next_exchange_date(con,'20230106')=='20230110';con.close()
def test_AM_crosscheck_does_not_read_same_day_1650_future_rows():
    con=sqlite3.connect(':memory:');con.execute('CREATE TABLE suspend_d(ts_code,trade_date,suspend_type,suspend_timing)');con.executemany('INSERT INTO suspend_d VALUES(?,?,?,?)',[('600001.SH',DAYS[0],'S',''),('600002.SH',DAYS[1],'S','')]);traced=[];con.set_trace_callback(traced.append)
    value=A.suspension_context(con,DAYS[0],DAYS[1],NOW)
    assert not value['truth'] and value['query_date']==DAYS[0] and not value['current_report_read'] and all(DAYS[1] not in q for q in traced)
    assert A.suspension_context(con,DAYS[0],DAYS[1],NOW.replace(hour=17))['truth']['600002'] is True;con.close()
def test_D3_pool_threshold_twelve_thirteen_and_one_missing():
    q={str(600000+i):dict(name='普通公司',px=0,bid1_px=10,ask1_px=11) for i in range(12)};states={c:A.classify(v,None) for c,v in q.items()};assert A.pool_summary(q,states)['status']=='WITHIN_REFERENCE'
    q['600999']=dict(name='普通公司',px=0,bid1_px=10,ask1_px=11);states['600999']=A.classify(q['600999'],None);assert A.pool_summary(q,states)['status']=='ALERT'
    states['600999']=dict(status='missing_quote');assert 'missing_quote_expected_zero' in '|'.join(A.pool_summary(q,states)['reasons'])
    q['300001']=dict(name='普通公司');states['300001']=dict(status='missing_quote');q['600888']=dict(name='*ST风险');states['600888']=dict(status='missing_quote');assert A.pool_summary(q,states)['counts']['missing_quote']==1

def test_confirmed_suspension_remains_distinct_but_is_outside_D3_reference():
    q={'600001':dict(name='普通公司',px=0)};states={'600001':A.classify(q['600001'],True)}
    result=A.pool_summary(q,states)
    assert result['status']=='ALERT' and result['counts']['suspended']==1 and result['counts']['missing_quote']==0
def snapshot(tmp_path,*,px=0,bid=0,ask=0,source_day='2023-01-03',source_time='09:25:00'):
    path=tmp_path/'auction_full_20230103_0926.csv';row=dict(code='600001',name='普通公司',auction_px=px,bid1_px=bid,ask1_px=ask,bid1_vol=100,ask1_vol=100,at_limit_up=0,at_limit_down=0,limit_up=11,limit_down=9,suspended=1,ts=NOW.replace(minute=26).isoformat(),quote_date=source_day,quote_time=source_time)
    with path.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    return path
def test_missing_retries_preserve_original_then_accept_current_auction_only(tmp_path):
    path=snapshot(tmp_path);before=path.read_bytes();at=[NOW];calls=[]
    def fetch(codes):
        calls.append(codes);return {'600001':dict(name='普通公司',price=10,bid1_px=10,ask1_px=10.1,bid1_vol=100,ask1_vol=100,quote_date='2023-01-03',quote_time='09:25:00')},[]
    value=IO.prepare(path,DAYS[1],official=dict(truth={}),required_codes=['600001'],fetch=fetch,clock=lambda:at[0],sleep=lambda n:at.__setitem__(0,at[0]+timedelta(seconds=n)))
    assert calls==[['600001']] and value['states']['600001']['status']=='matched_quote' and path.read_bytes()==before
    audit=IO.archive_attempt(tmp_path,DAYS[1],dict(retries=value['retries']));assert Path(audit['path']).exists()
def test_stale_retry_response_and_continuous_auction_never_used(tmp_path):
    path=snapshot(tmp_path);calls=[]
    def fetch(codes):calls.append(1);return {'600001':dict(price=10,quote_date='2023-01-02',quote_time='15:00:00')},[]
    value=IO.prepare(path,DAYS[1],official=dict(truth={}),required_codes=['600001'],fetch=fetch,clock=lambda:NOW,sleep=lambda n:None);assert len(calls)==2 and value['states']['600001']['status']=='missing_quote'
    calls.clear();IO.prepare(path,DAYS[1],official=dict(truth={}),required_codes=['600001'],fetch=fetch,clock=lambda:NOW.replace(hour=9,minute=30),sleep=lambda n:None);assert not calls
def test_no_match_packet_not_retried_as_missing(tmp_path):
    path=snapshot(tmp_path,bid=10,ask=11);value=IO.prepare(path,DAYS[1],official=dict(truth={}),required_codes=['600001'],fetch=lambda c:(_ for _ in ()).throw(AssertionError('no_match_should_not_retry')),clock=lambda:NOW,sleep=lambda n:None)
    assert value['states']['600001']['status']=='no_auction_match' and not value['retries']
def test_wrong_file_day_and_changed_date_cannot_be_used(tmp_path):
    path=snapshot(tmp_path,px=10,source_day='2023-01-02');assert IO.read_csv(path,DAYS[1])[0]['600001']['source_valid'] is False
    with pytest.raises(ValueError):IO.read_csv(path,DAYS[2])

def test_real_snapshot_producer_never_substitutes_open_for_zero_auction_price(tmp_path,monkeypatch):
    from vinf.ops import jobs as J
    import vinf.timeutil
    at=NOW.replace(minute=26);monkeypatch.setattr(J,'now_cn',lambda:at)
    monkeypatch.setattr(vinf.timeutil,'iso_cn',lambda:at.isoformat())
    monkeypatch.setattr(J,'AUCTION_FULL_DIR',str(tmp_path))
    monkeypatch.setattr(J,'_auction_universe',lambda:(['600001'],set()))
    q=dict(name='普通公司',open=10.,price=0.,prev_close=10.,high=0.,low=0.,vol=0.,amt=0.,
           bid1_px=10.,ask1_px=11.,bid1_vol=100,ask1_vol=100,quote_date='2023-01-03',quote_time='09:25:00')
    monkeypatch.setattr(J,'_auction_fetch_quotes',lambda codes:({'600001':q},[]))
    monkeypatch.setattr(J,'_stk_limit_day',lambda today:({'600001':(11.,9.)},'synthetic'))
    result=J.job_auction_full({})
    # Tiny fixture deliberately does not satisfy production's >=4500 rows.
    assert result['metrics']['rows']==1
    parsed,_=IO.read_csv(tmp_path/'auction_full_20230103_0926.csv',DAYS[1])
    assert parsed['600001']['px']==0 and A.classify(parsed['600001'],None)['status']=='no_auction_match'

def test_sina_parser_preserves_provider_date_and_clock():
    from vinf.ops.jobs import _parse_sina_hq
    fields=['0']*33;fields[0]='普通公司';fields[6]='10';fields[7]='11';fields[10]='100';fields[20]='100';fields[30]='2023-01-03';fields[31]='09:25:00'
    parsed=_parse_sina_hq('var hq_str_sh600001="'+','.join(fields)+'";')['600001']
    assert parsed['quote_date']=='2023-01-03' and parsed['quote_time']=='09:25:00'

@pytest.mark.parametrize('quote_state',['no_auction_match','missing_quote'])
def test_real_fill_am_two_accounts_uses_book_backfill_and_appends_once(tmp_path,phase,monkeypatch,quote_state):
    from vinf.ops import jobs as J,notify
    from vinf.data import core
    monkeypatch.setattr(J,'now_cn',lambda:NOW)
    monkeypatch.setattr(J,'_prev_trade_date',lambda d:DAYS[0])
    folder=tmp_path/'auction';folder.mkdir();path=folder/'auction_full_20230103_0926.csv'
    records=[]
    for code,q in quotes().items():
        absent=code=='600001' and quote_state=='missing_quote'
        records.append(dict(code=code,name='普通公司',auction_px=0 if code=='600001' else 10,bid1_px=0 if absent else 10,ask1_px=0 if absent else 10.1,bid1_vol=0 if absent else 100,ask1_vol=0 if absent else 100,at_limit_up=0,at_limit_down=0,limit_up=11,limit_down=9,suspended=1 if code=='600001' else 0,ts=NOW.replace(minute=26).isoformat(),quote_date='2023-01-03',quote_time='09:25:00'))
    with path.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    monkeypatch.setattr(J,'AUCTION_FULL_DIR',str(folder));monkeypatch.setattr(PF,'LEDGER_DIR',str(tmp_path/'accounts'))
    for acc in ('main_300k','main_500k'):
        ledger=FrozenLedger(acc,root=PF.LEDGER_DIR);ledger.append_plan(DAYS[0],list(quotes()),now=NOW-timedelta(hours=12))
    def memory_connection():
        c=sqlite3.connect(':memory:');c.execute('CREATE TABLE suspend_d(ts_code,trade_date,suspend_type,suspend_timing)');return c
    monkeypatch.setattr(core,'connect_ro',memory_connection)
    monkeypatch.setattr(J,'_auction_fetch_quotes',lambda codes:({},[]) if quote_state=='missing_quote' else (_ for _ in ()).throw(AssertionError('valid_no_match_is_not_missing')))
    monkeypatch.setattr(J.time,'sleep',lambda seconds:None)
    monkeypatch.setattr(notify,'send_alert',lambda *a,**k:None)
    original=PF.execute_day_for_account
    def actual_with_fixture(*args,**kwargs):return original(*args,base=base(),**kwargs)
    monkeypatch.setattr(PF,'execute_day_for_account',actual_with_fixture)
    result=J.job_fill_am(dict(started_at=NOW.isoformat()))
    assert result['steps'][0]['ok'] and result['steps'][0]['n_accounts']==2
    assert result['steps'][0]['D3_pool']['counts'][quote_state]==1
    if quote_state=='missing_quote':
        alerts=(tmp_path/'ops/status/ALERTS_PROD.md').read_text('utf-8')
        assert '600001' in alerts and 'unusable_price_or_insufficient_book' in alerts
    before={}
    for acc in ('main_300k','main_500k'):
        ledger=FrozenLedger(acc,root=PF.LEDGER_DIR);rows=Path(ledger.fill_file).read_text('utf-8').splitlines();assert len(rows)==1
        row=json.loads(rows[0]);assert '600001' not in [p['code'] for p in row['positions']]
        assert row['nav'] is None and row['state']['auction_observation']['audit']['sha256'];before[acc]=Path(ledger.fill_file).read_bytes()
    repeated=J.job_fill_am(dict(started_at=NOW.isoformat()))
    assert repeated['steps'][0]['ok']
    for acc,raw in before.items():assert Path(FrozenLedger(acc,root=PF.LEDGER_DIR).fill_file).read_bytes()==raw

def test_retry_nonrebalance_PM_does_not_double_apply_events(tmp_path,phase,monkeypatch):
    # A pending AM line from a deferred sell must suppress PM dividends too.
    ledger=FrozenLedger('unit',root=tmp_path);ledger.append_plan(DAYS[0],['600001'],now=NOW-timedelta(hours=12))
    ledger.append_fill(DAYS[2],[],None,[],now=NOW+timedelta(days=1),state=dict(cash=300000,positions=[],rebalance=False,nav_pending=True,am_events_applied=True,inception_dec=DAYS[0],r89_deferred_book={}))
    called=[];monkeypatch.setattr(Engine2,'_dividends_at',lambda self,t:called.append(t))
    rec,_=PF.execute_day_for_account('unit',300000,DAYS[1],DAYS[2],None,base=base(3),ledger_root=tmp_path,H=3,nav_only=True,now=NOW+timedelta(days=1))
    assert rec['nav']==300000 and not called
