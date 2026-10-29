"""R74/R75 regressions: realistic raw prices and a 512-name pool."""
from decimal import Decimal
import unittest
from test_candidate_lane_r73 import example,L

def large(n=512,cash='300000',mode='fixed_1_over_K',fee='0'):
    c,b=example(2);c['initial_cash']=cash
    for key,value in [('K',10),('mode',mode),('fees',dict(model='proportional_per_side',rate=fee))]:
        c[key]=dict(value=value,sha256=L.digest(value))
    ds=sorted({r['date'] for r in b['bars']});b['bars']=[];b['universe']=[]
    for d in ds:
        for j in range(n):
            raw=Decimal('23')+Decimal(j)*Decimal('.51');f=Decimal([3,12,50][j%3]);code=f'{j:06d}.SZ'
            b['bars'].append(dict(date=d,code=code,open=str(raw),close=str(raw),hfq_open=str(raw*f),hfq_close=str(raw*f),suspended=False,up_limit=str(raw*2),down_limit=str(raw/2)))
            b['universe'].append(dict(date=d,code=code,listed=True,in_pool=True,score=n-j,
                score_available_at=d[:4]+'-'+d[4:6]+'-'+d[6:]+'T15:00:00+08:00'))
    return c,b

class Regressions(unittest.TestCase):
    def test_512_realistic_raw_prices_benchmark_at_least_99pct_invested(self):
        for cash in ('300000','500000'):
            c,b=large(cash=cash);r=L.calculate(c,b,'20200108')
            self.assertGreaterEqual(r['benchmark_average_invested_fraction_after_seed'],.99)
            self.assertEqual(r['benchmark_seed_day_invested_fraction'],0)
            self.assertEqual(r['benchmark_nav'],Decimal(cash))
    def test_topK_lots_use_raw_open_at_300k(self):
        c,b=large();r=L.calculate(c,b,'20200108')
        first=next(f for f in r['daily']['fills'] if f['side']=='BUY' and f['code']=='000000.SZ')
        self.assertEqual(first['raw_qty'],1300);self.assertEqual(first['raw_price'],23);self.assertEqual(first['cash_delta'],-29900)
        for f in r['daily']['fills']:
            if f['side']=='BUY':self.assertEqual(f['raw_qty']%100,0)
    def test_benchmark_zero_fee_independent_of_candidate_fee(self):
        c,b=large(fee='.01');r=L.calculate(c,b,'20200108')
        self.assertEqual(r['benchmark_nav'],300000);self.assertLess(r['daily']['nav'][0]['nav'],300000)
    def test_broad_and_remaining_are_fractional_and_labelled(self):
        for mode in ('equal_selected','remaining_pool'):
            c,b=large(mode=mode);r=L.calculate(c,b,'20200108')
            self.assertEqual(r['lot_policy'],'fractional_notional')
            self.assertEqual(r['execution_feasibility'],'小账户不可执行，仅作信号跟踪')
            self.assertEqual(r['held_names'],512);self.assertLess(float(r['daily']['cash'][0]['cash']),1e-8)
    def test_account_scale_is_explicit_and_frozen(self):
        c,b=large(cash='1000000')
        with self.assertRaisesRegex(ValueError,'account_scale'):L.calculate(c,b,'20200108')
    def test_v1_units_not_accepted_for_new_account(self):
        c,b=large();v=c['execution']['value'];v['units']='Q10_hfq_100_units';c['execution']['sha256']=L.digest(v)
        with self.assertRaisesRegex(ValueError,'execution_units'):L.calculate(c,b,'20200108')

if __name__=='__main__':unittest.main(verbosity=2)
