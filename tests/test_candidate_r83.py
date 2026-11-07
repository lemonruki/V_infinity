from decimal import Decimal
import unittest
from test_candidate_lane_r73 import example,L

class CandidateR83(unittest.TestCase):
    def fixture(self,mode):
        c,b=example(4);c['mode']=dict(value=mode,sha256=L.digest(mode));ds=sorted({r['date'] for r in b['bars']})
        for row in b['bars']:
            row.update(open='10',close='10',hfq_open='10',hfq_close='10')
            if row['code']=='A' and row['date']==ds[3]:row.update(open='12',hfq_open='12',close=None,hfq_close=None)
        for row in b['universe']:
            row['score']=1 if row['code']=='A' and row['date'] in (ds[0],ds[2]) else None
        return c,b
    def test_topK_after_full_exit_uses_reentry_open(self):
        c,b=self.fixture('fixed_1_over_K');r=L.calculate(c,b,'20200108')
        self.assertEqual(r['daily']['positions'][0]['close_mark'],12)
        self.assertEqual(r['daily']['nav'][0]['nav'],300000)
    def test_broad_after_full_exit_uses_reentry_open(self):
        c,b=self.fixture('equal_selected');r=L.calculate(c,b,'20200108')
        self.assertEqual(r['daily']['positions'][0]['close_mark'],12)
        self.assertEqual(r['daily']['nav'][0]['nav'],300000)
        self.assertIn('小账户不可执行',r['execution_feasibility'])

if __name__=='__main__':unittest.main(verbosity=2)
