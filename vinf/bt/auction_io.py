"""D3: source-preserving auction CSV reads/retries. No continuous-auction fallback."""
from datetime import datetime,timedelta
from pathlib import Path
import csv,hashlib,json,math,re,uuid
from .auction import classify,number

def fingerprint(path):
    path=Path(path);raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def _flag(value):return value is True or value==1 or value=='1'

def _valid_clock(value,day):
    try:
        stamp=datetime.fromisoformat(str(value));return stamp.strftime('%Y%m%d')==day and '092530'<=stamp.strftime('%H%M%S')<='092930'
    except (TypeError,ValueError):return False

def read_csv(path,day):
    path=Path(path);m=re.fullmatch(r'auction_full_(\d{8})_(\d{4})\.csv',path.name)
    if not m or m[1]!=str(day) or not '0925'<=m[2]<='0929':raise ValueError('auction_snapshot_identity_or_window_invalid')
    before=fingerprint(path);quotes={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            code=str(row.get('code','')).strip()
            if not re.fullmatch(r'\d{6}',code) or code in quotes:raise ValueError('invalid_or_duplicate_auction_code')
            dated=row.get('quote_date')
            source_clock=str(row.get('quote_time','')).replace(':','')
            valid=(_valid_clock(row.get('ts'),str(day)) and bool(dated) and dated.replace('-','')==str(day)
                   and bool(source_clock) and '092500'<=source_clock<='092930')
            quotes[code]=dict(px=number(row.get('auction_px')),bid1_px=number(row.get('bid1_px')),ask1_px=number(row.get('ask1_px')),
                bid1_vol=number(row.get('bid1_vol')),ask1_vol=number(row.get('ask1_vol')),name=row.get('name',''),
                at_limit_up=_flag(row.get('at_limit_up')),at_limit_down=_flag(row.get('at_limit_down')),
                limit_up=number(row.get('limit_up')),limit_down=number(row.get('limit_down')),source_valid=valid,
                legacy_suspended_proxy=_flag(row.get('suspended')),source=before,source_timestamp=row.get('ts'),quote_date=dated)
    if fingerprint(path)!=before:raise ValueError('auction_snapshot_changed_during_read')
    return quotes,before

def statuses(quotes,truth):return {code:classify(q,truth.get(code)) for code,q in quotes.items()}

def prepare(path,day,*,official,required_codes,fetch,clock,sleep,retry_seconds=5,max_retries=2):
    """Only missing packets retry, at most twice and strictly before 09:29:30."""
    quotes,source=read_csv(path,day);truth=dict(official.get('presumptions',{}));truth.update(official['truth']);events=[]
    for code in required_codes:
        if code not in quotes:quotes[code]=dict(name='',source_valid=False,source=source)
    states=statuses(quotes,truth)
    for attempt in range(1,max_retries+1):
        missing=sorted(code for code,state in states.items() if state['status']=='missing_quote')
        if not missing:break
        now=clock()
        if now.strftime('%Y%m%d')!=str(day) or not '092530'<=now.strftime('%H%M%S')<='092930':break
        deadline=now.replace(hour=9,minute=29,second=30,microsecond=0)
        if (deadline-now).total_seconds()<retry_seconds+25:break
        # One existing Sina batch per retry. Its HTTP socket timeout is 20s;
        # the shared transport also has a DNS retry. Therefore validate the
        # actual receive clock below instead of claiming a 20s wall deadline.
        # Relevant holdings/plan names precede incidental universe misses.
        required=set(required_codes)
        requested=sorted(missing,key=lambda code:(code not in required,code))[:800]
        sleep(retry_seconds);began=clock()
        observed,failures=fetch(requested);received=clock()
        in_window=received.strftime('%Y%m%d')==str(day) and received<=deadline
        for code,raw in observed.items():
            if code not in requested:continue
            q=dict(quotes.get(code,{}));px=number(raw.get('price'))
            quote_day=str(raw.get('quote_date','')).replace('-','')
            quote_time=str(raw.get('quote_time','')).replace(':','')
            # A retry must prove its source's date. Collector timestamps alone
            # are not proof that an upstream quote is fresh.
            valid=in_window and quote_day==str(day) and bool(quote_time) and '092500'<=quote_time<='092930'
            up=q.get('limit_up');dn=q.get('limit_down')
            q.update(px=px,bid1_px=number(raw.get('bid1_px')),ask1_px=number(raw.get('ask1_px')),
                bid1_vol=number(raw.get('bid1_vol')),ask1_vol=number(raw.get('ask1_vol')),name=raw.get('name',q.get('name','')),
                source_valid=valid,at_limit_up=bool(px and up and px>=up),at_limit_down=bool(px and dn and px<=dn),
                source_timestamp=received.isoformat(),quote_date=raw.get('quote_date'),retry_attempt=attempt)
            quotes[code]=q
        events.append(dict(attempt=attempt,started_at=began.isoformat(),received_at=received.isoformat(),requested=requested,
                           unattempted_missing=max(0,len(missing)-len(requested)),parsed_level1=observed,fetch_failures=failures,accepted_time_window=in_window))
        states=statuses(quotes,truth)
    for code,q in quotes.items():q['official_suspended']=truth.get(code)
    return dict(quotes=quotes,states=states,original_csv=source,retries=events,suspension_crosscheck=official)

def archive_attempt(folder,day,value):
    """New immutable sidecar, never overwrites the original 09:26 snapshot."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    target=folder/('fill_am_quote_audit_'+str(day)+'_'+uuid.uuid4().hex+'.json')
    with target.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
    return fingerprint(target)
