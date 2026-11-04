# -*- coding: utf-8 -*-
"""R73 D02: same-repository C5; --identity-only never calls the market reader."""
from pathlib import Path
import hashlib, importlib, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(ROOT), str(ROOT / "scripts")]

def import_identity():
    records = {}
    for name in ("vinf.alpha.model", "research_engine", "vinf.research.protocol"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(ROOT):
            raise RuntimeError("C5_mixed_repository_import:" + name + ":" + str(path))
        records[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return dict(root=str(ROOT), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                modules=records, business_called=False)

def main():
    identity = import_identity()
    print(json.dumps(identity, ensure_ascii=False))
    if sys.argv[1:] == ["--identity-only"]:
        return 0
    import numpy as np  # noqa: E402
    import psutil  # noqa: E402

    PROC = psutil.Process()


    def rss_gb():
        return PROC.memory_info().rss / 1e9


    t0 = time.time()
    from vinf.data.core import connect_ro  # noqa: E402
    from vinf.bt.engine2 import augment_base  # noqa: E402
    import research_engine as RE  # noqa: E402 (worktree 副本)
    con = connect_ro()
    base = augment_base(RE.load_base(con, start="20200102", end="20231229",
                                     family="alpha_factory_v0"), con)
    try:
        con.execute("SELECT 1")
    except Exception:
        con = connect_ro()   # RE 关了连接——重开一个给 PITGrids
    print(f"base 加载 {time.time()-t0:.0f}s RSS={rss_gb():.2f}GB "
          f"T={base['T']} N={base['N']}", flush=True)

    # 扩展网格（PIT 特征需要）——连接保持开着（daily_basic 等方法惰性查询）
    from vinf.data.core import connect_ro  # noqa: E402
    from vinf.data.pit_grids import PITGrids  # noqa: E402
    con = connect_ro()
    pg = PITGrids(con, base["dates"], [str(c) for c in base["codes"]],
                  family="alpha_factory_v0", fin_history_start="20170102")
    print(f"PITGrids {time.time()-t0:.0f}s RSS={rss_gb():.2f}GB", flush=True)

    from vinf.alpha import registry as R  # noqa: E402
    import vinf.alpha.features_basic  # noqa: E402,E403
    import vinf.alpha.features_daily  # noqa: E402,E403
    import vinf.alpha.features_flow  # noqa: E402,E403
    import vinf.alpha.features_fin  # noqa: E402,E403

    # 合并 base + pit 网格
    merged = dict(base)
    for key in ("turnover_rate", "volume_ratio", "pe_ttm", "pb", "circ_mv"):
        merged[key] = pg.daily_basic(cols=(key,))[key]
    for k, v in pg.margin().items():
        if not k.endswith("__info"):
            merged[k] = v
    for k, v in pg.top10().items():
        if not k.endswith("__info"):
            merged[k] = v
    for k, v in pg.moneyflow().items():
        if not k.endswith("__info"):
            merged[k] = v
    for k, v in pg.limit_touch().items():
        if not k.endswith("__info"):
            merged[k] = v
    for k, v in pg.limit_list().items():
        if not k.endswith("__info"):
            merged[k] = v
    try:
        for k, v in pg.fin_metrics().items():
            if not k.endswith("__info"):
                merged[k] = v
    except Exception as e:
        print(f"  fin_metrics 跳过: {repr(e)[:80]}", flush=True)
    merged["margin_rzmre_lag"] = pg.margin(cols=("rzmre",))["margin_rzmre_lag"]

    feats = {}
    t1 = time.time()
    peak = rss_gb()
    for n in R.REGISTRY:
        try:
            feats[n] = R.REGISTRY[n].compute(merged).astype(np.float32)
            peak = max(peak, rss_gb())
        except Exception as e:
            print(f"  特征 {n} 失败: {repr(e)[:80]}", flush=True)
    print(f"特征计算 {len(feats)}/{len(R.REGISTRY)} {time.time()-t1:.0f}s "
          f"峰值RSS={max(peak, rss_gb()):.2f}GB", flush=True)

    from vinf.alpha import model as M  # noqa: E402
    from vinf.alpha.evaluate import default_universe  # noqa: E402
    U = default_universe(merged)

    t2 = time.time()
    score, meta = M.walk_forward_predict(
        merged, feats, lambda: M.Ridge(alpha=0.01), h=10,
        universe=U, first_test="20220104", block_days=60,
        last_test="20231229", holdout_family=None,
        family="alpha_factory_v0")
    wf_s = time.time() - t2
    print(f"walk_forward（Ridge L2, {len(feats)}特征, "
          f"{len(meta.get('blocks', []))} 块）: {wf_s:.0f}s, "
          f"峰值RSS={max(peak, rss_gb()):.2f}GB", flush=True)
    print("blocks:", [(b["test"], b["n_train"]) for b in meta.get("blocks", [])][:4], flush=True)
    print(f"总耗时 {time.time()-t0:.0f}s 最终RSS={rss_gb():.2f}GB", flush=True)
    con.close()

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
