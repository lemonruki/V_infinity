"""Q10 daily close decision -> next observed session open. Decimal cash; no raw DB."""
from pathlib import Path
from decimal import Decimal,ROUND_FLOOR
from hashlib import sha256
from datetime import datetime
import json,math,sys,uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Q1'))
import q1 as Q
D=lambda x:Decimal(str(x))
def finite(value):
    try:return value is not None and math.isfinite(float(value))
    except (TypeError,ValueError):return False
def lots(value):return int((value/100).to_integral_value(rounding=ROUND_FLOOR))*100
def sellable(batches,date):return sum(qty for bought,qty in batches if bought<date)
def block(bar,side):
    if bar is None or not finite(bar.get('open')) or not finite(bar.get('hfq_open')):return 'missing_open'
    if bool(bar.get('suspended')):return 'suspended'
    bound=bar.get('up_limit' if side=='BUY' else 'down_limit')
    if finite(bound) and ((D(bar['open'])>=D(bound)) if side=='BUY' else (D(bar['open'])<=D(bound))):return 'open_at_limit'
    return None
def simulate(signal_fn,config,bars,universe):
    """Signal sees only <=t history. Pending buys expire; blocked sells persist."""
    start,end=config['start'],config['end'];Q.check_dates(start,end)
    fee=D(config.get('fee_per_side','0.0015'));cash=D(config.get('initial_cash','1000000'))
    H=int(config.get('H',5));lookback=int(config.get('lookback_sessions',60))
    slot_weight=config.get('slot_weight','equal_selected')
    if slot_weight not in ('equal_selected','fixed_1_over_K'):raise ValueError('unknown_slot_weight')
    if slot_weight=='fixed_1_over_K' and (type(config.get('K')) is not int or config['K']<=0):raise ValueError('fixed_slot_weight_requires_positive_integer_K')
    sessions=sorted(d for d in universe['date'].unique() if start<=d<=end)
    bydate={date:frame.set_index('code').to_dict('index') for date,frame in bars.groupby('date',sort=False)}
    udate={date:frame.set_index('code').to_dict('index') for date,frame in universe.groupby('date',sort=False)}
    held={};buy_dates={};marks={};pending=None;sells={};sequence=0
    output={k:[] for k in ('orders','fills','rejections','positions','cash','nav')}
    def reject(date,code,side,reason,qty=0):output['rejections'].append(dict(date=date,code=code,side=side,reason=reason,qty=qty))
    for i,date in enumerate(sessions):
        today=bydate.get(date,{});states=udate.get(date,{})
        # A held stock cannot become unlisted before its earlier valid listing.
        for code in sorted(list(held)):
            if code in states and not bool(states[code]['listed']):
                output['fills'].append(dict(date=date,code=code,side='DELIST_ZERO',qty=held.pop(code),price=D(0),fee=D(0),cash_delta=D(0)))
                buy_dates.pop(code,None);sells.pop(code,None);marks.pop(code,None)
        wanted={}
        if pending is not None:
            picks,budgets=pending;codes=set(held)|set(picks)
            for code in sorted(codes):
                bar=today.get(code);price=D(bar['hfq_open']) if bar and finite(bar.get('hfq_open')) and D(bar['hfq_open'])>0 else None
                if price is None and code in picks:reject(date,code,'BUY','missing_open',0)
                desired=lots(budgets.get(code,D(0))/price) if price else (held.get(code,0) if code in picks else 0)
                wanted[code]=desired
                excess=max(0,held.get(code,0)-desired)
                if excess:sells[code]=max(sells.get(code,0),excess)
            pending=None
        # Sell first; the unresolved quantity remains across future sessions.
        for code in sorted(list(sells)):
            qty=min(sells[code],held.get(code,0),sellable(buy_dates.get(code,[]),date))
            if qty<=0:
                if held.get(code,0):reject(date,code,'SELL','T_plus_1',sells[code])
                else:sells.pop(code,None)
                continue
            reason=block(today.get(code),'SELL')
            if reason:reject(date,code,'SELL',reason,qty);continue
            price=D(today[code]['hfq_open']);value=price*qty;cost=value*fee;cash+=value-cost
            held[code]-=qty;sells[code]-=qty
            remaining=qty;newlots=[]
            for bought,available in buy_dates[code]:
                consume=min(available,remaining) if bought<date else 0;remaining-=consume
                if available-consume:newlots.append((bought,available-consume))
            buy_dates[code]=newlots
            output['fills'].append(dict(date=date,code=code,side='SELL',qty=qty,price=price,fee=cost,cash_delta=value-cost))
            if not held[code]:held.pop(code);buy_dates.pop(code,None)
            if not sells[code]:sells.pop(code,None)
        for code in sorted(wanted):
            requested=max(0,wanted[code]-held.get(code,0))
            if not requested:continue
            if code in sells:reject(date,code,'BUY','pending_sell_not_cancelled',requested);continue
            reason=block(today.get(code),'BUY')
            if reason:reject(date,code,'BUY',reason,requested);continue
            price=D(today[code]['hfq_open'])
            if price<=0:reject(date,code,'BUY','invalid_hfq_open',requested);continue
            affordable=max(0,lots(cash/(price*(1+fee))));qty=min(requested,affordable)
            if qty<requested:reject(date,code,'BUY','cash_shortfall',requested-qty)
            if not qty:continue
            value=price*qty;cost=value*fee;cash-=value+cost;held[code]=held.get(code,0)+qty
            buy_dates.setdefault(code,[]).append((date,qty))
            output['fills'].append(dict(date=date,code=code,side='BUY',qty=qty,price=price,fee=cost,cash_delta=-value-cost))
        nav=cash;liquidatable=cash;stale=0
        for code,qty in sorted(held.items()):
            bar=today.get(code)
            if bar and finite(bar.get('hfq_close')):marks[code]=D(bar['hfq_close']);is_stale=False
            else:
                if code not in marks and bar and finite(bar.get('hfq_open')):marks[code]=D(bar['hfq_open'])
                is_stale=True;stale+=1
            if code not in marks:raise ValueError('unvalued_position_'+date+'_'+code)
            mark=marks[code];nav+=qty*mark
            can_sell=bool(bar) and not bool(bar.get('suspended')) and finite(bar.get('close'))
            if can_sell and finite(bar.get('down_limit')):can_sell=D(bar['close'])>D(bar['down_limit'])
            available=sellable(buy_dates[code],date)
            if can_sell:liquidatable+=available*mark*(1-fee)
            output['positions'].append(dict(date=date,code=code,qty=qty,sellable_qty=available,close_mark=mark,stale_close=is_stale))
        output['cash'].append(dict(date=date,cash=cash));output['nav'].append(dict(date=date,nav=nav,liquidatable_nav=liquidatable,stale_positions=stale))
        due=(i%H==int(config.get('phase',0))) if config.get('rebalance_mode')!='month' else (i==0 or sessions[i-1][:6]!=date[:6])
        if due:
            past=[d for d in sorted(udate) if d<=date][-lookback:]
            history=bars.loc[bars['date'].isin(past)].copy()
            pool=universe.loc[universe['date']==date].copy()
            result=signal_fn(date,dict(bars=history,universe=pool,dates=past))
            if result is not None:
                picks=list(dict.fromkeys(result));eligible=set(pool.loc[pool['in_pool']==True,'code'])
                if any(c not in eligible for c in picks):raise ValueError('signal_selected_outside_current_pool')
                if slot_weight=='fixed_1_over_K' and len(picks)>config['K']:raise ValueError('selection_exceeds_fixed_K')
                denominator=config['K'] if slot_weight=='fixed_1_over_K' else len(picks)
                budgets={code:nav/denominator for code in picks} if picks else {}
                for code in sorted(set(held)|set(picks)):
                    sequence+=1;output['orders'].append(dict(date=date,order_id=sequence,code=code,side='TARGET',target_value=budgets.get(code,D(0)),eligible_after=date))
                pending=(picks,budgets)
        if cash<0:raise AssertionError('negative_cash')
    return output

SCHEMAS={'orders':'date VARCHAR,order_id BIGINT,code VARCHAR,side VARCHAR,target_value DECIMAL(38,12),eligible_after VARCHAR',
'fills':'date VARCHAR,code VARCHAR,side VARCHAR,qty BIGINT,price DECIMAL(38,12),fee DECIMAL(38,12),cash_delta DECIMAL(38,12)',
'rejections':'date VARCHAR,code VARCHAR,side VARCHAR,reason VARCHAR,qty BIGINT',
'positions':'date VARCHAR,code VARCHAR,qty BIGINT,sellable_qty BIGINT,close_mark DECIMAL(38,12),stale_close BOOLEAN',
'cash':'date VARCHAR,cash DECIMAL(38,12)','nav':'date VARCHAR,nav DECIMAL(38,12),liquidatable_nav DECIMAL(38,12),stale_positions BIGINT'}
def load_inputs(config):
    release_path=Q.RELEASE/'vinf_release.py'
    import importlib.util
    spec=importlib.util.spec_from_file_location('q10_published_reader',release_path);api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    history_start=config.get('history_start',Q.START);Q.check_dates(history_start,config['end'])
    bars=api.load('bars',config['family'],history_start,config['end'])
    u=api.load('universe_daily',config['family'],history_start,config['end'])
    return bars,u
def run(signal_fn,config):
    Q.check_dates(config['start'],config['end']);bars,u=load_inputs(config);result=simulate(signal_fn,config,bars,u)
    out=Q.BASE/'Q10'/('result_'+datetime.now(Q.BJ).strftime('%Y%m%dT%H%M%S_%f'));out.mkdir(parents=True)
    d=Q.duck_open(out)
    try:
        files={}
        for name,schema in SCHEMAS.items():
            d.execute('CREATE TABLE '+name+'('+schema+')');names=[x[0] for x in d.execute('SELECT * FROM '+name+' LIMIT 0').description]
            rows=[tuple(r[k] for k in names) for r in result[name]]
            if rows:d.executemany('INSERT INTO '+name+' VALUES('+','.join('?' for _ in names)+')',rows)
            files[name]=Q.parquet(d,'SELECT * FROM '+name+' ORDER BY ALL',out/(name+'.parquet'))
        canonical=json.dumps(config,sort_keys=True,separators=(',',':')).encode()
        meta=dict(period=[config['start'],config['end']],family=config['family'],config=config,config_sha256=sha256(canonical).hexdigest(),code_sha256=Q.fingerprint(Path(__file__))['sha256'],release_manifest=Q.fingerprint(Q.RELEASE/'manifest.json'),files=files,reference_sha256=None,experiment_id=config.get('experiment_id'),formal=False,assumptions=['Q10-hfq_price_accounting_units_with_100_unit_lots','Q10-phase0_unless_configured','Q10-open_at_bound_blocks','Q10-pending_sells_never_cancelled_by_new_target','Q10-missing_close_last_observed_mark_flagged'])
        Q.write(out/'run_meta.json',meta);return out
    finally:d.close()
