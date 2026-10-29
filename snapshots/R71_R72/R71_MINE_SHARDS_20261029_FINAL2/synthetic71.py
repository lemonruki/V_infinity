"""Synthetic numerical/process proof; no market values, real lease or trial write."""
from pathlib import Path
from datetime import date, timedelta
import hashlib, sys
import numpy as np
import primitives71 as P
import runtime71 as R

def compute(root, ids):
    O, roles, K, I, Portrait = R.native()
    K.wait = lambda: None
    O.wait = lambda: None
    K.real_engine_proof = lambda: dict(accepted=True, scope='synthetic_R71_no_business_reader')
    t, n = 32, 6
    x, j = np.arange(t)[:, None], np.arange(n)[None, :]
    op = 10 + j + .03 * x
    market = dict(open=op.copy(), close=op * (1 + .002 * ((x + j) % 3 - 1)),
        hfq_open=op.copy(), hfq_close=op * (1 + .002 * ((x + j) % 3 - 1)),
        pool=np.ones((t, n), bool), listed=np.ones((t, n), bool),
        state_present=np.ones((t, n), bool), suspended=np.zeros((t, n), bool),
        up_limit=np.full((t, n), np.nan), down_limit=np.full((t, n), np.nan),
        mv=np.broadcast_to(100 + j, (t, n)).copy())
    market['suspended'][4:6, 0] = True
    market['up_limit'][7, 1] = op[7, 1]
    market['listed'][13:, 2] = False
    market['pool'][13:, 2] = False
    def dates(window):
        return [(date(2020 if window == 'W2' else 2022, 1, 2) + timedelta(days=i)).strftime('%Y%m%d') for i in range(t)]
    def score(record):
        seed = int.from_bytes(hashlib.sha256(record['name'].encode()).digest()[:4], 'little')
        value = np.random.default_rng(seed).normal(size=(t, n))
        value[::3, :2] = 0.
        value[::5, 3] = np.nan
        return value
    def windows(record):
        for window in ('W2', 'W3'):
            yield window, dates(window), market, score(record)
    K.market = lambda start, end: (dates('W2' if start < '20220000' else 'W3'),
        [str(i) for i in range(n)], market, None)
    I.windows = windows
    I.aligned = lambda record, window, dd, cc: (score(record), None)
    records = [dict(name=i, kind='legacy', direction=1, price_volume=True, selection_scope='W2',
                    available=True, source={'synthetic_id': i}, family='synthetic', required_fields=['raw_close']) for i in ids]
    root = Path(root)
    for r in records:
        for stage in ('mine', 'pass1', 'pass2'):
            R.execute_units(roles, K, Portrait, [r], root / ('mine' if stage == 'mine' else 'portrait'), stage)
    if (root / 'portrait/pass1_summary.json').exists() or (root / 'portrait/result.json').exists():
        raise AssertionError('worker_wrote_global_summary')

if __name__ == '__main__':
    compute(Path(sys.argv[1]), sys.argv[2:])
