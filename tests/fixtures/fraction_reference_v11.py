"""Q12 independent Fraction ledger; imports no Q10 execution/accounting code."""
from fractions import Fraction
def number(value):return Fraction(str(value))
def reference(signal,settings,bars,pool):
    lot_policy=settings.get('lot_policy','raw_100_shares')
    fee=number(settings.get('fee_per_side','0.0015'));balance=number(settings.get('initial_cash','300000'))
    policy=settings.get('slot_weight','equal_selected')
    if policy not in ('equal_selected','fixed_1_over_K'):raise ValueError('unsupported_reference_slot_policy')
    capacity=settings.get('K') if policy=='fixed_1_over_K' else None
    if policy=='fixed_1_over_K' and (type(capacity) is not int or capacity<1):raise ValueError('reference_fixed_slots_require_K')
    days=sorted(x for x in pool.date.unique() if settings['start']<=x<=settings['end'])
    prices={x:f.set_index('code').to_dict('index') for x,f in bars.groupby('date',sort=False)}
    states={x:f.set_index('code').to_dict('index') for x,f in pool.groupby('date',sort=False)}
    quantity={};lots={};sale={};instruction=None;last_value={};trace=[]
    def valid(v):
        try:
            import math
            return v is not None and math.isfinite(float(v))
        except (ValueError,TypeError):return False
    def reason(day,code,buy):
        p=prices.get(day,{}).get(code)
        if not p or not valid(p.get('open')) or not valid(p.get('hfq_open')):return 'missing_open'
        if number(p['open'])<=0 or number(p['hfq_open'])<=0:return 'missing_open'
        if p.get('suspended'):return 'suspended'
        edge=p.get('up_limit' if buy else 'down_limit')
        if valid(edge) and ((number(p['open'])>=number(edge)) if buy else (number(p['open'])<=number(edge))):return 'limit'
        return None
    def round_lot(value):return int(value//100)*100
    def conversion(p):return number(p['hfq_open'])/number(p['open'])
    def units_for_value(value,p):
        if lot_policy=='fractional_notional':return value/number(p['hfq_open'])
        return round_lot(value/number(p['open']))/conversion(p)
    def units_for_purchase(units,p):
        return max(Fraction(0),units) if lot_policy=='fractional_notional' else round_lot(units*conversion(p))/conversion(p)
    for day_index,day in enumerate(days):
        events=[];current=prices.get(day,{})
        for code in list(quantity):
            if code in states.get(day,{}) and not states[day][code]['listed']:
                events.append(dict(kind='delist_zero',code=code,qty=quantity[code]));del quantity[code]
                lots.pop(code,None);sale.pop(code,None);last_value.pop(code,None)
        target={}
        if instruction is not None:
            targets=instruction
            for code in sorted(set(quantity)|set(targets)):
                p=current.get(code);q=quantity.get(code,0)
                px=number(p['hfq_open']) if p and valid(p.get('hfq_open')) else None
                desired=units_for_value(targets.get(code,Fraction(0)),p) if px and px>0 and valid(p.get('open')) and number(p['open'])>0 else (q if code in targets else 0)
                target[code]=desired
                if q>desired:sale[code]=max(sale.get(code,0),q-desired)
            instruction=None
        for code in sorted(list(sale)):
            available=sum(n for acquired,n in lots.get(code,[]) if acquired<day)
            sell=min(sale[code],quantity.get(code,0),available)
            if not sell:
                if not quantity.get(code,0):sale.pop(code,None)
                continue
            why=reason(day,code,False)
            if why:events.append(dict(kind='sell_rejected',code=code,reason=why));continue
            price=number(current[code]['hfq_open']);balance+=sell*price*(1-fee)
            quantity[code]-=sell;sale[code]-=sell;left=sell;kept=[]
            for acquired,n in lots[code]:
                take=min(n,left) if acquired<day else 0;left-=take
                if n>take:kept.append((acquired,n-take))
            lots[code]=kept;events.append(dict(kind='sell',code=code,qty=sell))
            if quantity[code]==0:del quantity[code];lots.pop(code,None);last_value.pop(code,None)
            if sale[code]==0:del sale[code]
        for code,desired in sorted(target.items()):
            needed=max(0,desired-quantity.get(code,0))
            if not needed or code in sale or reason(day,code,True):continue
            price=number(current[code]['hfq_open'])
            if price<=0:continue
            buy=min(units_for_purchase(needed,current[code]),units_for_purchase(balance/(price*(1+fee)),current[code]))
            if buy:
                balance-=buy*price*(1+fee);quantity[code]=quantity.get(code,0)+buy;lots.setdefault(code,[]).append((day,buy))
                events.append(dict(kind='buy',code=code,qty=buy))
        equity=balance
        for code,q in quantity.items():
            p=current.get(code)
            if p and valid(p.get('hfq_close')):last_value[code]=number(p['hfq_close'])
            elif code not in last_value and p and valid(p.get('hfq_open')):last_value[code]=number(p['hfq_open'])
            if code not in last_value:raise ValueError('unvalued_reference_position')
            equity+=q*last_value[code]
        trace.append(dict(date=day,cash=balance,positions=dict(quantity),nav=equity,events=events))
        due=(day_index%int(settings.get('H',5))==int(settings.get('phase',0))) if settings.get('rebalance_mode')!='month' else (day_index==0 or days[day_index-1][:6]!=day[:6])
        if due:
            history_days=[x for x in sorted(states) if x<=day][-int(settings.get('lookback_sessions',60)):]
            context=dict(bars=bars.loc[bars.date.isin(history_days)].copy(),universe=pool.loc[pool.date==day].copy(),dates=history_days)
            chosen=signal(day,context)
            if chosen is not None:
                chosen=list(dict.fromkeys(chosen));eligible=set(context['universe'].loc[context['universe'].in_pool==True,'code'])
                if any(code not in eligible for code in chosen):raise ValueError('reference_signal_outside_pool')
                if capacity is not None and len(chosen)>capacity:raise ValueError('reference_more_choices_than_slots')
                divisor=capacity if capacity is not None else len(chosen)
                instruction={code:equity/divisor for code in chosen} if chosen else {}
    return trace
