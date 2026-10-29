from decimal import Decimal
import unittest
from test_candidate_lane_r73 import example,L

class CandidateR84(unittest.TestCase):
    def fixture(self,mode="fixed_1_over_K",full=False):
        c,b=example(3)
        c["mode"]=dict(value=mode,sha256=L.digest(mode))
        ds=sorted({row["date"] for row in b["bars"]})
        for row in b["bars"]:
            i=ds.index(row["date"]);raw=Decimal(10 if i<2 else 12);factor=Decimal(1) if i<2 else Decimal("1.03")
            row.update(open=str(raw),close=str(raw),hfq_open=str(raw*factor),hfq_close=str(raw*factor),up_limit="100")
        if full:
            for row in b["universe"]:
                if row["date"]!=ds[0]:row["score"]=None
        return c,b
    def test_raw_partial_sell_is_2900_not_2950(self):
        c,b=self.fixture();result=L.calculate(c,b,"20200108")
        sell=next(f for f in result["daily"]["fills"] if f["side"]=="SELL")
        self.assertEqual(sell["raw_qty"],2900);self.assertFalse(sell["full_liquidation"])
    def test_full_liquidation_preserves_15450_odd_tail(self):
        c,b=self.fixture(full=True);result=L.calculate(c,b,"20200108")
        sell=next(f for f in result["daily"]["fills"] if f["side"]=="SELL")
        self.assertEqual(sell["raw_qty"],15450);self.assertTrue(sell["full_liquidation"])
    def test_wide_fractional_policy_unchanged(self):
        c,b=self.fixture(mode="equal_selected");result=L.calculate(c,b,"20200108")
        self.assertEqual(result["lot_policy"],"fractional_notional")
        self.assertLessEqual(abs(result["benchmark_nav"]-result["daily"]["nav"][0]["nav"]),Decimal('1e-40'))

if __name__=="__main__":unittest.main()
