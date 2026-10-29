"""Unissued-package import test; no numerical work, queue or business reader."""
import runtime71 as R
import primitives71 as P

if __name__ == '__main__':
    O, roles, K, I, Portrait = R.native()
    import run_mine, reuse_previous
    plan, records = R.plan_check(roles)
    R.calculation_check(K)
    P.portrait_worker_function(Portrait.run)
    assert P.fp(reuse_previous.__file__)['sha256'] == '0c3a3ca1e2e795a2f43a876755e135b3903a112c95236c9f72b18fffb71d845b'
    print('cold_actual_worker_imports_passed; A=' + str(len(records)) + '; no_queue; no_business_values')
