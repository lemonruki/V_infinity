"""Synthetic only: no live accounts, calendar, registry or market-data reads."""
from pathlib import Path
from decimal import Decimal
import copy, importlib, json, sys, tempfile, types, unittest
ROOT=Path(__file__).resolve().parents[1]
if 'vinf' not in sys.modules:
    v=types.ModuleType('vinf');v.__path__=[str(ROOT/'vinf')];sys.modules['vinf']=v
else:sys.modules['vinf'].__path__.insert(0,str(ROOT/'vinf'))
from vinf.candidate_lane import lane as L

def example(n=1):
    raw=dict(factor=dict(name='frozen_score',implementation_sha256='a'*64),direction=1,K=2,H=1,mode='fixed_1_over_K',
        fees=dict(model='proportional_per_side',rate='0'),pool=dict(contract_sha256='b'*64),
        execution=dict(kernel_sha256=L.file_sha(ROOT/'vinf/candidate_lane/engine_v11.py'),
            implementation_sha256=L.file_sha(ROOT/'vinf/candidate_lane/lane.py'),units='raw_100shares_hfq_total_return_units_v1.1'))
    c=dict(candidate_id='alpha_test',start='20200102',initial_cash='300000',
        producer_contract_sha256='c'*64,review_approval_sha256='d'*64,
        **{k:dict(value=x,sha256=L.digest(x)) for k,x in raw.items()})
    sessions=['20200102','20200103','20200106','20200107','20200108']
    b=dict(asof=sessions[n-1],next_session=sessions[n],sessions=sessions,
        producer_contract_sha256='c'*64,factor_implementation_sha256='a'*64,pool_contract_sha256='b'*64,
        access=dict(purpose='forward_execution',read_end=sessions[n-1],unseal_record_sha256='e'*64),bars=[],universe=[])
    for i,date in enumerate(sessions[:n]):
        for code,score in [('A',1),('B',None)]:
            price=str(10+i)
            b['bars'].append(dict(date=date,code=code,open=price,close=price,hfq_open=price,hfq_close=price,
                suspended=False,up_limit='20',down_limit='1'))
            b['universe'].append(dict(date=date,code=code,listed=True,in_pool=True,score=score,score_available_at=date[:4]+'-'+date[4:6]+'-'+date[6:]+'T15:00:00+08:00'))
    return c,b

class Candidate(unittest.TestCase):
    def calc(self,n=2):
        c,b=example(n);return L.calculate(c,b,'20200108')
    def test_component_tamper_rejected(self):
        c,b=example();c['H']['value']=99
        with self.assertRaisesRegex(ValueError,'component_hash'):L.calculate(c,b,'20200108')
    def test_main_accounts_reserved(self):
        c,b=example();c['candidate_id']='main_300k'
        with self.assertRaisesRegex(ValueError,'reserved'):L.calculate(c,b,'20200108')
    def test_underfill_fixed_half_cash(self):
        r=self.calc();self.assertEqual(r['daily']['cash'][0]['cash'],Decimal('150400'))
        self.assertEqual(r['held_names'],1)
    def test_equal_selected_full_investment(self):
        c,b=example(2);c['mode']=dict(value='equal_selected',sha256=L.digest('equal_selected'))
        r=L.calculate(c,b,'20200108');self.assertEqual(r['daily']['cash'][0]['cash'],Decimal('0'))
    def test_remaining_pool_full_equal(self):
        c,b=example(2);c['mode']=dict(value='remaining_pool',sha256=L.digest('remaining_pool'))
        for r in b['universe']:r['score']=1
        r=L.calculate(c,b,'20200108');self.assertEqual(r['daily']['nav'][0]['nav'],r['benchmark_nav'])
    def test_no_same_day_fill(self):
        r=self.calc(1);self.assertEqual(r['daily']['fills'],[])
        self.assertEqual(r['next_plan']['execution_date'],'20200103')
    def test_future_asof(self):
        c,b=example(2)
        with self.assertRaisesRegex(ValueError,'future'):L.calculate(c,b,'20200102')
    def test_future_score_timestamp(self):
        c,b=example();b['universe'][0]['score_available_at']='2020-01-03T00:00:00+08:00'
        with self.assertRaisesRegex(ValueError,'future_information'):L.calculate(c,b,'20200108')
    def test_timezone_required(self):
        c,b=example();b['universe'][0]['score_available_at']='2020-01-02T15:00:00'
        with self.assertRaisesRegex(ValueError,'future_information'):L.calculate(c,b,'20200108')
    def test_calendar_no_guess(self):
        c,b=example();b['next_session']='20200106'
        with self.assertRaisesRegex(ValueError,'calendar'):L.calculate(c,b,'20200108')
    def test_missing_history(self):
        c,b=example(3);b['universe']=[x for x in b['universe'] if x['date']!='20200103']
        with self.assertRaisesRegex(ValueError,'gap'):L.calculate(c,b,'20200108')
    def test_future_row(self):
        c,b=example();b['bars'][0]['date']='20200103'
        with self.assertRaisesRegex(ValueError,'future_market'):L.calculate(c,b,'20200108')
    def test_duplicate_rejected(self):
        c,b=example();b['bars'].append(b['bars'][0])
        with self.assertRaisesRegex(ValueError,'duplicate'):L.calculate(c,b,'20200108')
    def test_provenance_required(self):
        c,b=example();b['access']['unseal_record_sha256']=None
        with self.assertRaisesRegex(ValueError,'unseal'):L.calculate(c,b,'20200108')
    def test_bad_factor_source(self):
        c,b=example();b['factor_implementation_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'factor_source'):L.calculate(c,b,'20200108')
    def test_suspension_blocks(self):
        c,b=example(2);b['bars'][2]['suspended']=True
        r=L.calculate(c,b,'20200108');self.assertEqual(r['daily']['fills'],[])
        self.assertEqual(r['daily']['rejections'][0]['reason'],'suspended')
    def test_limit_blocks(self):
        c,b=example(2);b['bars'][2]['up_limit']='11'
        r=L.calculate(c,b,'20200108');self.assertEqual(r['daily']['rejections'][0]['reason'],'open_at_limit')
    def test_fees_charged(self):
        c,b=example(2);f=dict(model='proportional_per_side',rate='0.0015');c['fees']=dict(value=f,sha256=L.digest(f))
        r=L.calculate(c,b,'20200108');self.assertGreater(r['daily']['fills'][0]['fee'],0)
    def test_weekly_same_pool_reference(self):
        c,b=example(3);c['mode']=dict(value='remaining_pool',sha256=L.digest('remaining_pool'))
        for row in b['universe']:row['score']=1
        r=L.calculate(c,b,'20200108');self.assertEqual(len(r['weekly_reports']),1)
        self.assertEqual(r['weekly_reports'][0]['excess'],0)
    def test_daily_commit_idempotent_and_chain(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'candidate_lane';c,b=example()
            first=L.commit_nightly(root,c,b,'20200108')
            self.assertEqual(L.commit_nightly(root,c,b,'20200108')['status'],'already_committed')
            c,b=example(2);second=L.commit_nightly(root,c,b,'20200108')
            self.assertEqual(L.read(second['journal'])['previous_sha256'],first['sha256'])
    def test_journal_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            c,b=example();root=Path(t)/'candidate_lane';r=L.commit_nightly(root,c,b,'20200108')
            p=Path(r['journal']);j=L.read(p);j['payload']['asof']='20200101';p.write_bytes(L.canonical(j))
            with self.assertRaisesRegex(ValueError,'chain_changed'):L.commit_nightly(root,c,b,'20200108')
    def test_missing_day_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            c,b=example();root=Path(t)/'candidate_lane';L.commit_nightly(root,c,b,'20200108');c,b=example(3)
            with self.assertRaisesRegex(ValueError,'out_of_order'):L.commit_nightly(root,c,b,'20200108')
    def test_revision_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            c,b=example();root=Path(t)/'candidate_lane';L.commit_nightly(root,c,b,'20200108');b['bars'][0]['close']='9'
            with self.assertRaisesRegex(ValueError,'revision'):L.commit_nightly(root,c,b,'20200108')
    def test_independent_candidate_locks(self):
        with tempfile.TemporaryDirectory() as t:
            c,b=example();root=Path(t)/'candidate_lane';one=L.commit_nightly(root,c,b,'20200108')
            home=Path(one['journal']).parent
            with L.candidate_lock(home):
                d=copy.deepcopy(c);d['candidate_id']='beta_test'
                self.assertEqual(L.commit_nightly(root,d,b,'20200108')['status'],'committed')
                with self.assertRaises(FileExistsError):L.commit_nightly(root,c,b,'20200108')
    def test_exclusive_write_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'record.json';L.write_exclusive(p,{'v':1})
            with self.assertRaises(FileExistsError):L.write_exclusive(p,{'v':2})
            self.assertEqual(L.read(p),{'v':1})
    def test_kernel_equals_v11_reference_segments(self):
        import ast
        source=(ROOT/'tests/fixtures/q10_v11_accepted.py').read_text(encoding='utf-8')
        self.assertEqual(L.file_sha(ROOT/'tests/fixtures/q10_v11_accepted.py'),json.loads((ROOT/'docs/candidate_lane_SOURCE_MAP.json').read_text())['sha256'])
        a=ast.parse(source);b=ast.parse((ROOT/'vinf/candidate_lane/engine_v11.py').read_text())
        for name in ('finite','lots','sellable','block','_simulate','simulate'):
            f=lambda tree:next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
            self.assertEqual(ast.dump(f(a)),ast.dump(f(b)))

if __name__=='__main__':unittest.main(verbosity=2)
