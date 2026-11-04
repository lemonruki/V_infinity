"""R89 isolated PR candidate. Caller validates source time and persists deferred book."""
import hashlib,json,math
def number(x):
    try:v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def classify(q,official_suspended):
    if official_suspended is True:return dict(status='suspended',suspended=True,reason='verified_suspension_table')
    if not q or q.get('source_valid') is False:return dict(status='missing_quote',suspended=False,reason='missing_or_invalid_packet')
    px=number(q.get('px'));bid=number(q.get('bid1_px'));ask=number(q.get('ask1_px'))
    if (isinstance(official_suspended,dict) and official_suspended.get('classification')=='presumed_continuing'
            and px==0 and all(number(q.get(k))==0 for k in ('bid1_px','ask1_px','bid1_vol','ask1_vol'))):
        return dict(status='suspended',suspended=True,reason='presumed_continuing',
                    classification='presumed_continuing',evidence=official_suspended)
    if px is not None and px>0:return dict(status='matched_quote',suspended=False,reason='valid_auction_price')
    if px==0 and bid is not None and ask is not None and bid>0 and ask>0 and all(number(q[k]) is not None and number(q[k])>0 for k in ('bid1_vol','ask1_vol') if k in q):
        return dict(status='no_auction_match',suspended=False,reason='two_sided_book_zero_auction_price')
    return dict(status='missing_quote',suspended=False,reason='unusable_price_or_insufficient_book')
def apply_quotes(engine,t,quotes,states):
    for j,code in enumerate(engine.b['codes']):
        code=str(code);q=quotes.get(code,{});status=states.get(code,{}).get('status','missing_quote')
        engine.b['traded'][t,j]=status=='matched_quote'
        engine.b['raw_open'][t,j]=float(q['px']) if status=='matched_quote' else float('nan')
        # These flags are actual auction observations, not later daily high/low.
        engine.b['one_word_up'][t,j]=bool(q.get('at_limit_up')) if status=='matched_quote' else False
        engine.b['one_word_dn'][t,j]=bool(q.get('at_limit_down')) if status=='matched_quote' else False
        for name,old in (('limit_up_open','one_word_up'),('open_le_dn','one_word_dn')):
            if name in engine.b:engine.b[name][t,j]=engine.b[old][t,j]
def key(engine,p):
    bought=p.get('buy_date') or str(engine.b['dates'][p['buy_t']])
    return hashlib.sha256(json.dumps([str(engine.b['codes'][p['j']]),bought,float(p['cost']).hex()]).encode()).hexdigest()
def schedule(engine,positions,states,book,date,next_date):
    live={key(engine,p):p for p in engine.positions}
    for k in list(book):
        if k not in live:book.pop(k)
    for p in positions:
        k=key(engine,p);code=str(engine.b['codes'][p['j']])
        state=states.get(code,dict(status='missing_quote',reason='missing_packet'))
        if k in live and state['status'] in ('no_auction_match','missing_quote','suspended'):
            if not next_date or next_date<=date:raise ValueError('known_next_exchange_session_required')
            book[k]=dict(code=code,buy_date=str(engine.b['dates'][p['buy_t']]),reason=state['status'],quote_reason=state.get('reason'),evidence=state.get('evidence'),last_attempt_date=date,next_attempt_date=next_date)
def fill(engine,t,targets,K,states,book,next_date):
    before=list(engine.positions)
    engine.fill_day(targets,t-1,K=K) # Actual unchanged Engine2 selection, sizing and fees.
    schedule(engine,before,states,book,str(engine.b['dates'][t]),next_date)
def retry_next_day(engine,t,states,book,next_date):
    """Called on non-rebalance AMs after events, before the old early-return path."""
    date=str(engine.b['dates'][t]);out=[]
    for p in list(engine.positions):
        k=key(engine,p);entry=book.get(k)
        if not entry or entry['next_attempt_date']>date or entry['last_attempt_date']==date:continue
        code=str(engine.b['codes'][p['j']])
        if engine._sell_one(p,t) is not None:
            engine.positions.remove(p);book.pop(k);out.append(dict(code=code,status='sold'))
        else:
            if not next_date or next_date<=date:raise ValueError('known_next_exchange_session_required')
            state=states.get(code,dict(status='missing_quote',reason='missing_packet'))
            entry.update(last_attempt_date=date,next_attempt_date=next_date,reason=state['status'],quote_reason=state.get('reason'),evidence=state.get('evidence'))
            out.append(dict(code=code,status='deferred',reason=state['status']))
    return out
def valuation_records(engine,t):
    out=[]
    for p in engine.positions:
        px=engine.b['raw_close'][t,p['j']]
        out.append(dict(code=str(engine.b['codes'][p['j']]),valuation_price=float(px) if math.isfinite(px) and px>0 else None,
                        valuation_source='daily.raw_close' if math.isfinite(px) and px>0 else 'missing_close_requires_existing_audited_fallback',
                        quote_reason='valuation_not_derived_from_auction_status'))
    return out

def next_exchange_date(con,date):
    row=con.execute("SELECT MIN(cal_date) FROM trade_cal WHERE exchange='SSE' AND CAST(is_open AS INTEGER)=1 AND cal_date>?",(str(date),)).fetchone()
    if not row or not row[0] or str(row[0])<=str(date):raise ValueError('next_official_exchange_session_unavailable')
    return str(row[0])

def suspension_context(con,decision_date,exec_date,asof):
    """suspend_d is same-day 16:50 data: never use its AM future snapshot.

    Prior full-day S plus a valid current zero/empty auction packet permits
    R93's presumed_continuing classification, never current-day confirmation.
    """
    from datetime import datetime
    for day in (decision_date,exec_date):datetime.strptime(str(day),'%Y%m%d')
    nowday=asof.strftime('%Y%m%d')
    if nowday!=str(exec_date):raise ValueError('suspension_asof_execution_day_mismatch')
    same_day_available=asof.strftime('%H%M')>='1650'
    query_date=str(exec_date) if same_day_available else str(decision_date)
    rows=con.execute('SELECT ts_code,suspend_type,suspend_timing FROM suspend_d WHERE trade_date=?',(query_date,)).fetchall()
    evidence={};truth={};presumptions={}
    for code,kind,timing in rows:
        code=str(code)[:6];evidence.setdefault(code,[]).append(dict(report_date=query_date,type=kind,timing=timing))
        if same_day_available:
            # Only unambiguous full-session suspensions prove auction suspension.
            if kind=='S' and not str(timing or '').strip():truth[code]=True
            elif code not in truth:truth[code]=None
    if not same_day_available:
        for code,items in evidence.items():
            if items and all(r['type']=='S' and not str(r['timing'] or '').strip() for r in items):
                presumptions[code]=dict(classification='presumed_continuing',table='suspend_d',report_date=query_date,
                    asof=asof.isoformat(),rows=items,condition='valid_current_auction_zero_price_and_empty_L1',confirmed_current_suspension=False)
    return dict(truth=truth,presumptions=presumptions,evidence=evidence,query_date=query_date,
                status='same_day_report_available' if same_day_available else 'AM_current_suspension_truth_not_yet_available',
                current_report_read=same_day_available,asof=asof.isoformat())

def pool_summary(quotes,states):
    """Contemporaneous CSV names, mainboard/non-ST only; no current-name backfill."""
    from vinf.data.st import classify as st_classify
    from .auction_thresholds import evaluate
    counts=dict(no_auction_match=0,missing_quote=0,suspended=0,matched_quote=0,other=0)
    examples={k:[] for k in counts}
    for code,q in quotes.items():
        if not str(code).startswith(('000','001','002','003','600','601','603','605')):continue
        name=q.get('name')
        status=states.get(code,{}).get('status','missing_quote')
        if not name:status='other'
        elif st_classify(name)>0:continue
        if status not in counts:status='other'
        counts[status]+=1
        if status!='matched_quote':examples[status].append(str(code))
    # The R91 baseline's exceptional pool observations were all no-match.
    # A newly confirmed suspension remains classified as suspension, but is
    # outside that alert baseline and must also be shown for review.
    result=evaluate(counts['no_auction_match'],counts['missing_quote'],counts['other']+counts['suspended'])
    return dict(result,counts=counts,codes=examples,scope='current_auction_snapshot_mainboard_non_ST',
                suspended_counts_are_confirmed_only=False,
                presumed_continuing_codes=sorted(c for c,s in states.items() if s.get('classification')=='presumed_continuing'))

def marked_positions(engine,t,close_available):
    rows=[]
    for p in engine.positions:
        j=p['j'];raw=engine.b.get('raw_close');value=raw[t,j] if raw is not None else float('nan')
        mode=engine.cfg.price_mode
        if not close_available:price=None;source='pending_close'
        elif engine.cfg.delist_zero and engine.b['delist'][t,j]:price=0.;source='delist_zero'
        elif math.isfinite(value) and value>0 and mode=='raw':price=float(value);source='daily.raw_close'
        else:
            px=engine._px_close(t,j)
            if math.isfinite(px):price=float(px);source='daily.hfq_close' if mode=='hfq' else 'daily.raw_close'
            elif engine.cfg.fix_susp_mark:price=float(engine._last_px_or_buy(j,t));source='last_known_close_or_buy'
            else:price=float(p['px_in']);source='buy_price_missing_close_fallback'
        rows.append(dict(code=str(engine.b['codes'][j]),shares=int(p['shares']),px_in=float(p['px_in']),
                         cost=float(p['cost']),buy_date=p.get('buy_date') or str(engine.b['dates'][p['buy_t']]),
                         valuation_price=price,valuation_source=source))
    return rows
