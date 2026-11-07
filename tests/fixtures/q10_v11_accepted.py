"""Q10 v1.1: raw-price lots, HFQ total-return equivalent units; no data reader.

Buy quantities are actual 100-share raw-price lots. Units=raw_shares/(hfq_open/raw_open).
Units*HFQ marks preserve total returns without treating HFQ prices as a lot cost.
Factor changes imply reinvested total-return equivalents, not a legal corporate-action
share register. Exact cash-dividend/bonus ledgers require a separate action contract.
"""
from decimal import Decimal,ROUND_FLOOR,localcontext
import math
D=lambda x:Decimal(str(x))
ENGINE_VERSION='Q10-1.1'
UNITS='raw_100shares_hfq_total_return_units_v1.1'
class Q:
    @staticmethod
    def check_dates(start,end):
        if len(start)!=8 or len(end)!=8 or not start.isdigit() or not end.isdigit() or start>end:
            raise ValueError('invalid_interval')

def finite(value):
    try:return value is not None and math.isfinite(float(value))
    except (TypeError,ValueError):return False

def lots(value):return int((value/100).to_integral_value(rounding=ROUND_FLOOR))*100

def sellable(batches,date):return sum(qty for bought,qty in batches if bought<date)

def block(bar,side):
    if bar is None or not finite(bar.get('open')) or not finite(bar.get('hfq_open')):return 'missing_open'
    if D(bar['open'])<=0 or D(bar['hfq_open'])<=0:return 'missing_open'
    if bool(bar.get('suspended')):return 'suspended'
    bound=bar.get('up_limit' if side=='BUY' else 'down_limit')
    if finite(bound) and ((D(bar['open'])>=D(bound)) if side=='BUY' else (D(bar['open'])<=D(bound))):return 'open_at_limit'
    return None

def _simulate(signal_fn,config,bars,universe):
    """Signal sees only <=t history. Pending buys expire; blocked sells persist."""
    start,end=config['start'],config['end'];Q.check_dates(start,end)
    fee=D(config.get('fee_per_side','0.0015'));cash=D(config.get('initial_cash','300000'))
    H=int(config.get('H',5));lookback=int(config.get('lookback_sessions',60))
    policy=config.get('lot_policy','raw_100_shares')
    if policy not in ('raw_100_shares','fractional_notional'):raise ValueError('unsupported_lot_policy')
    def factor(bar):
        if bar is None or not finite(bar.get('open')) or not finite(bar.get('hfq_open')) or D(bar['open'])<=0 or D(bar['hfq_open'])<=0:return None
        return D(bar['hfq_open'])/D(bar['open'])
    def desired_units(budget,bar):
        f=factor(bar)
        if f is None:return None
        return lots(budget/D(bar['open']))/f if policy=='raw_100_shares' else budget/D(bar['hfq_open'])
    def buy_units(units,bar):
        f=factor(bar)
        if f is None:return D(0)
        # Remove only sub-1e-24-share roundoff from inverse HFQ-unit conversion.
        raw=(units*f).quantize(D('1e-24'))
        return lots(raw)/f if policy=='raw_100_shares' else max(D(0),units)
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
                desired=desired_units(budgets.get(code,D(0)),bar) if price and factor(bar) else (held.get(code,0) if code in picks else 0)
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
            if policy=='raw_100_shares':
                # Partial target orders contain only executable raw-price lots.
                # The rounded-off odd tail stays held, not as an unfillable sell.
                if sells[code]<held[code]:
                    sells[code]=buy_units(sells[code],today[code])
                    if sells[code]<=0:
                        reject(date,code,'SELL','below_sell_lot',qty);sells.pop(code,None);continue
                    qty=min(sells[code],held[code],sellable(buy_dates.get(code,[]),date))
                if qty<held[code]:
                    qty=buy_units(qty,today[code])
                    if qty<=0:reject(date,code,'SELL','below_sell_lot',0);continue
            full_liquidation=qty==held[code]
            raw_sold=(qty*factor(today[code])).quantize(D('1e-24'))
            price=D(today[code]['hfq_open']);value=price*qty;cost=value*fee;cash+=value-cost
            held[code]-=qty;sells[code]-=qty
            remaining=qty;newlots=[]
            for bought,available in buy_dates[code]:
                consume=min(available,remaining) if bought<date else 0;remaining-=consume
                if available-consume:newlots.append((bought,available-consume))
            buy_dates[code]=newlots
            output['fills'].append(dict(date=date,code=code,side='SELL',qty=qty,price=price,fee=cost,cash_delta=value-cost,raw_qty=raw_sold,raw_price=D(today[code]['open']),full_liquidation=full_liquidation))
            if not held[code]:held.pop(code);buy_dates.pop(code,None);marks.pop(code,None)
            if not sells[code]:sells.pop(code,None)
        for code in sorted(wanted):
            requested=max(0,wanted[code]-held.get(code,0))
            if not requested:continue
            if code in sells:reject(date,code,'BUY','pending_sell_not_cancelled',requested);continue
            reason=block(today.get(code),'BUY')
            if reason:reject(date,code,'BUY',reason,requested);continue
            price=D(today[code]['hfq_open'])
            if price<=0:reject(date,code,'BUY','invalid_hfq_open',requested);continue
            requested=buy_units(requested,today[code])
            affordable=buy_units(cash/(price*(1+fee)),today[code]);qty=min(requested,affordable)
            if qty<requested:reject(date,code,'BUY','cash_shortfall',requested-qty)
            if not qty:continue
            value=price*qty;cost=value*fee;cash-=value+cost;held[code]=held.get(code,0)+qty
            buy_dates.setdefault(code,[]).append((date,qty))
            output['fills'].append(dict(date=date,code=code,side='BUY',qty=qty,price=price,fee=cost,cash_delta=-value-cost,raw_qty=(qty*factor(today[code])).quantize(D('1e-24')),raw_price=D(today[code]['open'])))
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
        output['cash'].append(dict(date=date,cash=cash));output['nav'].append(dict(date=date,nav=nav,liquidatable_nav=liquidatable,stale_positions=stale,invested_fraction=(nav-cash)/nav if nav else D(0)))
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
        if cash<0 and cash>D('-1e-24'):cash=D(0)
        if cash<0:raise AssertionError('negative_cash')
    return output

def simulate(signal_fn,config,bars,universe):
    with localcontext() as ctx:
        ctx.prec=50
        return _simulate(signal_fn,config,bars,universe)
