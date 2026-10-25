"""Q8 manual operational metadata only. Never creates tasks or starts jobs."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,ctypes,json,sys
ROOT=Path(r'D:\stockdb');OUT=ROOT/'review/gpt_queue/Q8';CAPTURE=ROOT/'ops/status/shadow_capture107'
BJ=timezone(timedelta(hours=8))
def evaluate(available,is_trade_day,exit_code,shadow_due=True):
    alerts=[]
    if available<4*1024**3:alerts.append('available_memory_below_4GiB')
    if exit_code==4:
        classification='chain_break' if is_trade_day else 'expected_non_trade_day'
        if is_trade_day:alerts.append('shadow_chain_break')
    elif exit_code==0:classification='healthy'
    elif exit_code is None:
        classification='unknown' if shadow_due else 'not_due'
        if shadow_due:alerts.append('shadow_receipt_missing_or_wrong_date')
    else:classification='unexpected_exit';alerts.append('shadow_unexpected_exit')
    return dict(level='ALERT' if alerts else 'OK',available_bytes=available,shadow_exit=exit_code,shadow_classification=classification,alerts=alerts)
def memory():
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=M();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('memory_read_failed')
    return m.available
def synthetic():
    cases=[(5*1024**3,True,0,'OK','healthy'),(3*1024**3,True,0,'ALERT','healthy'),(5*1024**3,True,4,'ALERT','chain_break'),(5*1024**3,False,4,'OK','expected_non_trade_day')]
    for available,trade,exit_code,level,classification in cases:
        r=evaluate(available,trade,exit_code);assert r['level']==level and r['shadow_classification']==classification
    return dict(synthetic_cases=4,passed=4)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--receipt',type=Path);args=parser.parse_args()
    now=datetime.now(BJ)
    if args.check:result=synthetic()
    else:
        sys.path.insert(0,str(ROOT));from foundation.exchange_calendar import query
        cal=query('SSE',now.date().isoformat(),now.date().isoformat(),now.isoformat())
        paths=[args.receipt] if args.receipt else sorted(CAPTURE.glob('*/completion.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        receipt=None;code=None
        for path in paths:
            v=json.loads(path.read_text(encoding='utf-8'));ended=datetime.fromisoformat(v['ended_at_utc']).astimezone(BJ)
            if ended.date()==now.date():receipt=str(path);code=v['exit_code'];break
        result=evaluate(memory(),bool(cal['rows'][0]['is_open']),code,now.strftime('%H:%M')>='21:55')
        result.update(receipt=receipt,calendar_bundle_sha256=cal['source_bundle_sha256'],market_values_read=False,scheduled_task_created=False)
    result['observed_at']=now.isoformat();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/('health_'+now.strftime('%Y%m%dT%H%M%S_%f')+'.json')
    with path.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(result=result,path=str(path)),ensure_ascii=False));return 2 if result.get('level')=='ALERT' else 0
if __name__=='__main__':raise SystemExit(main())
