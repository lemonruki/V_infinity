"""R62 two-table separation. W2 table construction never reads W3 fields."""
import numpy as np

def required_windows(record):
    # W2-only is an explicit R63 coverage scope, not a price/volume reclassification.
    return ('W2',) if record['price_volume'] or record.get('selection_scope')=='W2-only' else ('W0','W2')

def alias_map(records,results,full=False):
    import json
    groups={};out={}
    for record in sorted(records,key=lambda r:r['name']):
        required=list(required_windows(record))
        if full:required.append('W3')
        signatures=results.get(record['name'],{}).get('window_rank_signatures',{})
        if any(w not in signatures for w in required):out[record['name']]=record['name'];continue
        key=json.dumps({w:signatures[w] for w in required},sort_keys=True)
        groups.setdefault(key,[]).append(record['name'])
    for members in groups.values():
        for name in members:out[name]=min(members)
    return out

def window_pass(result,window,group):
    if group not in result.get('selected_H',{}).get(window,{}):
        return None,None,{'reason':'missing_selection_evidence'}
    selected=result.get('selected_H',{}).get(window,{}).get(group,{});h=selected.get('H')
    if h is None:return False,None,{'reason':'no_positive_W2_selected_H'}
    rows=[x for x in result.get('cells',[]) if x.get('window')==window and x.get('mode')==group and x.get('H')==h]
    normal=[x for x in rows if x['fee_per_side']==.0015];stress=[x for x in rows if x['fee_per_side']==.003]
    if len(normal)!=1 or len(stress)!=1:return None,h,{'reason':'missing_normal_or_double_fee'}
    a,b=normal[0],stress[0]
    numbers=dict(raw=a['worst_phase_excess'],size=a['worst_size_matched_excess'],double_fee_raw=b['worst_phase_excess'])
    return all(x>0 for x in numbers.values()),h,numbers

def w3_pass(result,group):
    if group not in result.get('selected_H',{}).get('W2',{}):return None,None,{'reason':'missing_W2_selection'}
    h=result.get('selected_H',{}).get('W2',{}).get(group,{}).get('H')
    if h is None:return False,None,{'reason':'no_W2_H'}
    clone=dict(result,selected_H={'W3':{group:{'H':h}}});return window_pass(clone,'W3',group)

def classify(selector,mine):
    if selector is None or mine is None:return '', 'pending_evidence'
    return ('双角色' if selector and mine else '选股器' if selector else '排雷器' if mine else '无效'),'evaluated'

def roles(record,result,include_W3=False):
    groups={'selector':('K10','K30','wide50'),'mine':('exclude10','exclude20')};by={};unknown=False
    required=required_windows(record)
    for kind,modes in groups.items():
        tested=[]
        for mode in modes:
            decisions=[window_pass(result,w,mode) for w in required]
            if include_W3:decisions.append(w3_pass(result,mode))
            valid=False if any(x[0] is False for x in decisions) else None if any(x[0] is None for x in decisions) else True
            tested.append(dict(mode=mode,pass_=valid,windows={w:dict(passed=x[0],H=x[1],metrics=x[2]) for w,x in zip(required+('W3',) if include_W3 else required,decisions)}))
        # Missing one mode cannot turn a demonstrated passing other mode false;
        # if none pass and one remains unknown, the role stays pending.
        by[kind]=True if any(x['pass_'] is True for x in tested) else None if any(x['pass_'] is None for x in tested) else False
        by[kind+'_details']=tested
    label,status=classify(by['selector'],by['mine'])
    return dict(factor=record['name'],role=label,status=status,selector=by['selector'],mine=by['mine'],details=by,selection_windows=list(required),includes_W3=include_W3,selection_scope=record.get('selection_scope','W2' if record['price_volume'] else 'W0+W2'))

def shape(curve):
    if len(curve)!=10 or not np.isfinite(curve).all():return '不足'
    c=np.asarray(curve);top=c[8:].mean();bottom=c[:2].mean();middle=c[4:6].mean()
    if middle>max(0,top,bottom):return '中间（中鼓型）'
    if top>0 and bottom<0:return '两端（单调型）'
    if top>0:return '顶部（选股型）'
    if bottom<0:return '底部（排雷型）'
    return '没有'
