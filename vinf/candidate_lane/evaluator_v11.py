"""R48: batched phase portfolios; Q10 execution semantics, numpy state arrays.

v1.1 raw-price lots. Float64 is certified only by independent Fraction differential.
No old forward-return labels or analytical fee subtraction are used.
"""
from pathlib import Path
import sys,time
import numpy as np
class Q:
    @staticmethod
    def check_dates(start,end):
        if not start<=end:raise ValueError('invalid_dates')
H_GRID=(3,5,7,10,15,20,30)
K_GRID=(10,30)

def weights(scores,pool,kind,k=10,wide_fraction=.5):
    """Code columns must be lexically sorted, fixing ties before seeing returns."""
    scores=np.asarray(scores,float);pool=np.asarray(pool,bool)
    if scores.shape!=pool.shape:raise ValueError('scores_pool_shape_mismatch')
    out=np.zeros(scores.shape,float)
    for t in range(len(scores)):
        valid=pool[t]&np.isfinite(scores[t]);ids=np.flatnonzero(valid)
        ordered=ids[np.argsort(-scores[t,ids],kind='stable')]
        if kind=='concentrated':out[t,ordered[:k]]=1/k
        elif kind=='wide':
            # Upper half of finite eligible scores, not the lower 20%; equal weight.
            if not 0<wide_fraction<=1:raise ValueError('wide_fraction_outside_0_1')
            selected=ordered[:int(np.ceil(len(ordered)*wide_fraction))]
            if len(selected):out[t,selected]=1/len(selected)
        elif kind=='exclusion':
            selected=pool[t]&~np.isfinite(scores[t]);count=int(selected.sum())
            if count:out[t,selected]=1/count
        elif kind=='cash_exclusion':
            # Explicit diagnostic only, never the remaining_pool primary mode.
            count=int(pool[t].sum())
            if count:out[t,pool[t]&~np.isfinite(scores[t])]=1/count
        elif kind=='pool':
            count=int(pool[t].sum())
            if count:out[t,pool[t]]=1/count
        else:raise ValueError('unknown_weight_kind')
    return out

def size_match(targets,market):
    """Same-day total_mv deciles. Matched weights keep the strategy cash fraction."""
    result=np.zeros_like(targets)
    for t,row in enumerate(targets):
        ids=np.flatnonzero(market['pool'][t]&np.isfinite(market['mv'][t]))
        order=ids[np.argsort(market['mv'][t,ids],kind='stable')]
        bins=np.full(len(row),-1);bins[order]=np.minimum(9,np.arange(len(order))*10//max(1,len(order)))
        selected=row>0
        for decile in range(10):
            controls=(bins==decile)&~selected;mass=float(row[(bins==decile)&selected].sum())
            if controls.any() and mass:result[t,controls]=mass/int(controls.sum())
    return result

def simulate_many(dates,market,targets,h,fee=.0015,initial_cash=300000.,lot=100,benchmark=False,checkpoint=None):
    """All H phase portfolios together; close target -> next session open.

    Sell queues never cancelled by new targets; buys expire each session. Sell
    before buy ensures all lots being sold were acquired before today's date.
    Missing close uses only that portfolio's last held mark (or opening mark).
    """
    if len(dates)!=len(targets) or not 1<=h<=len(dates):raise ValueError('invalid_axis_or_H')
    if list(dates)!=sorted(set(dates)):raise ValueError('ordered_unique_sessions_required')
    Q.check_dates(dates[0],dates[-1])
    targets=np.asarray(targets,float)
    if np.any(~np.isfinite(targets)) or np.any(targets<0) or np.any(targets.sum(axis=1)>1+1e-10):raise ValueError('invalid_target_weights')
    n=targets.shape[1];qty=np.zeros((h,n));sales=np.zeros_like(qty);marks=np.full_like(qty,np.nan);cash=np.full(h,initial_cash);navs=np.empty((len(dates),h));held_slots=np.empty_like(navs);turnover=np.zeros(h);fees=np.zeros(h)
    budgets=None;pending_phase=None
    def rounded(x):return np.floor(np.maximum(x,0)/lot)*lot if lot else np.maximum(x,0)
    for t,day in enumerate(dates):
        if checkpoint is not None and t%32==0:checkpoint()
        op=market['hfq_open'][t];raw=market['open'][t];close=market['hfq_close'][t]
        state_present=market.get('state_present')
        gone=(qty>0)&(~market['listed'][t])
        if state_present is not None:gone&=state_present[t]
        qty[gone]=0;sales[gone]=0
        marks[gone]=np.nan
        price_ok=np.isfinite(op)&(op>0)&np.isfinite(raw)&(raw>0)
        factor=np.divide(op,raw,out=np.ones_like(op),where=price_ok)
        valid=np.isfinite(op)&np.isfinite(raw)&~market['suspended'][t]
        sell_ok=valid&(~np.isfinite(market['down_limit'][t])|(raw>market['down_limit'][t]))
        buy_ok=valid&price_ok&(~np.isfinite(market['up_limit'][t])|(raw<market['up_limit'][t]))
        wanted=None
        if pending_phase is not None:
            p=pending_phase;picked=budgets>0
            wanted=np.where(picked,qty[p],0.)
            target_ok=valid&price_ok if benchmark else price_ok
            wanted[target_ok]=rounded(budgets[target_ok]/raw[target_ok])/factor[target_ok] if lot else budgets[target_ok]/op[target_ok]
            sales[p]=np.maximum(sales[p],np.maximum(qty[p]-wanted,0))
        if lot:
            def raw_lot_units(units):
                shares=units*factor
                nearest=np.rint(shares/lot)*lot
                shares=np.where(np.abs(shares-nearest)<=1e-9,nearest,shares)
                return rounded(shares)/factor
            # Do not retain a fractional-lot target remainder as a sell queue.
            sales=np.where(sell_ok&(sales<qty),raw_lot_units(sales),sales)
        sold=np.where(sell_ok,np.minimum(sales,qty),0.)
        if lot:sold=np.where(sold<qty,raw_lot_units(sold),sold)
        value=sold*np.where(np.isfinite(op),op,0.)
        cash+=value.sum(axis=1)*(1-fee);fees+=value.sum(axis=1)*fee;turnover+=value.sum(axis=1)
        qty-=sold;sales-=sold
        marks[qty<=0]=np.nan  # R83: a new holding must not inherit an old holding mark.
        if wanted is not None:
            p=pending_phase;request=np.where(buy_ok&(sales[p]<=0),np.maximum(wanted-qty[p],0),0.)
            if lot:
                raw_request=request*factor
                near=np.rint(raw_request/lot)*lot
                raw_request=np.where(np.abs(raw_request-near)<=1e-9,near,raw_request)
                request=rounded(raw_request)/factor
            ids=np.flatnonzero(request>0)
            if len(ids):
                costs=request[ids]*op[ids]*(1+fee);prefix=np.cumsum(costs)
                # Full prefix, then exact stock-code priority for cash-constrained tail.
                full=int(np.searchsorted(prefix,cash[p],side='right'))
                if full:
                    selected=ids[:full];spent=float(costs[:full].sum());qty[p,selected]+=request[selected];cash[p]-=spent
                    notional=float((request[selected]*op[selected]).sum());fees[p]+=notional*fee;turnover[p]+=notional
                for j in ids[full:]:
                    amount=min(request[j],float(rounded(cash[p]/(raw[j]*(1+fee)))/factor[j] if lot else cash[p]/(op[j]*(1+fee))))
                    if amount<=0:continue
                    notional=amount*op[j];cash[p]-=notional*(1+fee);qty[p,j]+=amount;fees[p]+=notional*fee;turnover[p]+=notional
        held=qty>0;has_close=np.isfinite(close)
        update=held  # R83: no warm marks from days before the position existed.
        marks=np.where(update&has_close,close,marks)
        marks=np.where(update&~np.isfinite(marks)&np.isfinite(op),op,marks)
        if np.any(held&~np.isfinite(marks)):raise ValueError('unvalued_position_'+day)
        if np.any(cash < -1e-6):raise AssertionError('negative_cash')
        cash=np.maximum(cash,0.)
        nav=cash+np.where(held,qty*np.nan_to_num(marks,nan=0.),0.).sum(axis=1)
        navs[t]=nav;held_slots[t]=held.sum(axis=1)
        pending_phase=t%h;budgets=nav[pending_phase]*targets[t]
    return dict(nav=navs,average_held_slots=held_slots.mean(axis=0),turnover_notional=turnover,fees=fees,final_cash=cash.copy())

def annual(values,n):
    values=np.asarray(values,float)
    return np.where(values>0,np.power(np.maximum(values,0),243/max(n,1))-1,-1.)

def simulate_kind(dates,market,targets,h,kind,fee=.0015,checkpoint=None,initial_cash=300000.):
    """R53 broad modes are fractional equal-weight pools, never 100-share slots.

    Keep top-K simulate_many byte-for-byte unchanged. Scaling broad wealth to
    1 makes a no-fee complete selection identical to the same-H pool baseline.
    """
    if kind not in ('concentrated','wide','exclusion','cash_exclusion','pool'):raise ValueError('unknown_execution_kind')
    if kind=='concentrated':
        return simulate_many(dates,market,targets,h,fee,initial_cash,checkpoint=checkpoint),initial_cash
    return simulate_many(dates,market,targets,h,fee,1.,0,benchmark=True,checkpoint=checkpoint),1.

def evaluate(dates,market,scores,k,h,kind='concentrated',fee=.0015,controls=True,prepared=None):
    started=time.perf_counter();target=prepared['target'] if prepared is not None else weights(scores,market['pool'],kind,k)
    actual,initial=simulate_kind(dates,market,target,h,kind,fee)
    net=annual(actual['nav'][-1]/initial,len(dates));value=dict(K=k if kind=='concentrated' else None,H=h,kind=kind,annual_net=net.tolist(),average_held_slots=actual['average_held_slots'].tolist(),fee_per_side=fee,valuation='100share_topK' if kind=='concentrated' else 'fractional_broad_full_selected_equal_weight')
    if controls:
        pool=prepared['pool'] if prepared is not None else weights(scores,market['pool'],'pool',k)
        cache=prepared['pool_cache'] if prepared is not None else {}
        if h not in cache:cache[h]=simulate_many(dates,market,pool,h,0.,1.,0,benchmark=True)['nav'][-1]
        match_weights=prepared['matched'] if prepared is not None else size_match(target,market)
        matched=simulate_many(dates,market,match_weights,h,0.,1.,0,benchmark=True)
        excess=net-annual(cache[h],len(dates));same_size=net-annual(matched['nav'][-1],len(dates))
        value.update(phase_excess=excess.tolist(),size_matched_phase_excess=same_size.tolist(),worst_phase_excess=float(excess.min()),worst_size_matched_excess=float(same_size.min()),benchmark='same_H_phase_zero_fee_fractional_mainboard_pool',size_match='point_in_time_mv_deciles_nonselected_controls_cash_preserved')
    value['elapsed_seconds']=time.perf_counter()-started;return value

def grid(dates,market,scores,kind='concentrated'):
    result=[];pool=weights(scores,market['pool'],'pool');cache={}
    for k in (K_GRID if kind=='concentrated' else (None,)):
        target=weights(scores,market['pool'],kind,k);prepared=dict(target=target,matched=size_match(target,market),pool=pool,pool_cache=cache)
        result += [evaluate(dates,market,scores,k,h,kind,prepared=prepared) for h in H_GRID]
    return result
