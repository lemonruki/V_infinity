import json,sqlite3
from pathlib import Path
import pytest
from test_r92_auction_integration import executor,quotes,phase,DAYS,NOW,base
from vinf.bt import auction as A,auction_io as IO
from vinf.bt.executor import ProductionExecutor

@pytest.mark.parametrize('kind',['missing_quote','suspended'])
def test_missing_or_presumed_sell_defers_while_other_trades_continue(tmp_path,phase,kind):
 ex=executor(tmp_path);ex.eng.positions=[dict(j=0,shares=100,px_in=10.,cost=1000.,buy_t=0)];ex.eng.cash=299000
 q=quotes();q['600001']=dict(px=0,name='普通公司',bid1_px=0,ask1_px=0,bid1_vol=0,ask1_vol=0)
 if kind=='suspended':q['600001']['official_suspended']=dict(classification='presumed_continuing',report_date=DAYS[0],table='suspend_d')
 t=ex.append_execution_day(DAYS[1],q);rec=ex.day(t,plan_codes=['600002','600003'],close_px_available=False)
 assert any(p['code']=='600001' for p in rec['positions']) and any(x['side']=='BUY' for x in rec['executions'])
 entry=next(iter(ex.r89_deferred_book.values()));assert entry['reason']==kind and entry['next_attempt_date']==DAYS[2]
 ex.write_day(rec,now=NOW)
 fresh=ProductionExecutor(base(2),ex.cfg,ex.ledger,K=2,H=3,inception_date=DAYS[0]);fresh.restore_from_ledger({d:i for i,d in enumerate(DAYS[:2])})
 t=fresh.append_execution_day(DAYS[2],quotes());r=fresh.day(t,close_px_available=False)
 assert r['deferred_events']==[dict(code='600001',status='sold')] and not fresh.r89_deferred_book

def test_presumed_continuing_requires_prior_full_S_and_valid_zero_empty_packet():
 c=sqlite3.connect(':memory:');c.execute('CREATE TABLE suspend_d(ts_code,trade_date,suspend_type,suspend_timing)')
 c.executemany('INSERT INTO suspend_d VALUES(?,?,?,?)',[('600001.SH',DAYS[0],'S',''),('600002.SH',DAYS[0],'S','09:30-10:00'),('600003.SH',DAYS[0],'R','')])
 traces=[];c.set_trace_callback(traces.append);official=A.suspension_context(c,DAYS[0],DAYS[1],NOW);c.close()
 assert set(official['presumptions'])=={'600001'} and not official['truth'] and all(DAYS[1] not in s for s in traces)
 p=official['presumptions']['600001'];empty=dict(px=0,bid1_px=0,ask1_px=0,bid1_vol=0,ask1_vol=0,source_valid=True)
 value=A.classify(empty,p);assert value['status']=='suspended' and value['classification']=='presumed_continuing' and value['evidence']['report_date']==DAYS[0]
 assert A.classify(dict(empty,px=10),p)['status']=='matched_quote'
 assert A.classify(dict(empty,bid1_px=10,ask1_px=11,bid1_vol=100,ask1_vol=100),p)['status']=='no_auction_match'
 assert A.classify(dict(empty,source_valid=False),p)['status']=='missing_quote'
 assert A.classify({},p)['status']=='missing_quote'

def test_repeated_missing_sell_keeps_book_and_does_not_stop_account(tmp_path,phase):
 ex=executor(tmp_path,days=2);ex.eng.positions=[dict(j=0,shares=100,px_in=10.,cost=1000.,buy_t=0)];ex.eng.cash=299000
 identity=A.key(ex.eng,ex.eng.positions[0]);ex.r89_deferred_book={identity:dict(code='600001',buy_date=DAYS[0],reason='missing_quote',last_attempt_date=DAYS[0],next_attempt_date=DAYS[2])}
 q=quotes();q['600001']=dict(px=0);t=ex.append_execution_day(DAYS[2],q);r=ex.day(t,close_px_available=False)
 assert r['deferred_events']==[dict(code='600001',status='deferred',reason='missing_quote')]
 assert ex.r89_deferred_book[identity]['next_attempt_date']==DAYS[3] and not r['executions']
