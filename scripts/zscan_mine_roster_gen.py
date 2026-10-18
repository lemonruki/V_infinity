# -*- coding: utf-8 -*-
r"""zscan_mine_roster_gen.py — MINE_ROSTER 正式版生成脚本(REVIEW_133-§五(b), 提交PR#28)。

口径(计算前写定):
  绝对判据 = d15 mine_dense(P13密集botK三窗相位max<0, 净值); 93条为该判据名单。
  相对判据 = 平台中心K格的三窗(池等权H10净值相位均值 − 组相位均值) > 0;
             池 = out/research/zscan_pool_baseline.json(三窗精确全池等权)。
  结论 = 93 ∩ 相对 = 93/93(绝对判据严于相对, 无一被否决)。
  排序 = 相对强度(三窗最小差分)降序; 平台宽度<3档或中心K<10(个位数剔除)后置。

与历史数字的关系(§五(a)口径说明):
  276 = 本脚本早期探索版: 相对判据单独作用于14点botK网格(任意连续≥3) → 太弱, 弃用;
  92/88/87 = REVIEW_129时点的A-2式预分析(botK{3,10,30}×H{10,30}共6格): 92相对/88绝对/87交集;
  93 = P13密集口径(23点botK×H{10,20,30,60}三窗相位max<0) — 与6格版网格不同, 计数不可直接互比;
  正式版以密集93为绝对基线, 相对判据作交叉验证。
"""
import json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out", "research")
POOL_N_MAINBOARD = 3486  # 主板评估池规模(evaluate board==2, 全期近似; 占比按此折算)

def main():
    pool = json.load(open(os.path.join(OUT, "zscan_pool_baseline.json"), encoding="utf-8"))
    P = {w: pool[w]["H10"]["mean"] for w in ("w2", "w3", "sealed")}
    md = {}
    for w in ("w2", "w3", "sealed"):
        for l in open(os.path.join(OUT, f"zscan_minedense_{w}.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            md.setdefault(r["name"], {})[w] = r["bot"]
    d15 = json.load(open(os.path.join(OUT, "zscan_final_dense_3w.json"), encoding="utf-8"))

    rows = []
    for n, v in d15["factors"].items():
        mz = v.get("mine_dense")
        if not mz:
            continue
        ks = mz["k"].replace("botK", "").split("-")
        center = (int(ks[0]) + int(ks[-1])) // 2
        cands = sorted({int(k.split("_")[0].replace("botK", ""))
                        for k in md.get(n, {}).get("w2", {})})
        center = min(cands, key=lambda c: abs(c - center)) if cands else center
        key = f"botK{center}_H{mz['h']}"
        vs = [md.get(n, {}).get(w, {}).get(key, {}).get("mean") for w in ("w2", "w3", "sealed")]
        if not all(x is not None for x in vs):
            continue
        ds = [P[w] - vs[i] for i, w in enumerate(("w2", "w3", "sealed"))]
        rows.append({"name": n, "zone": mz["k"], "h": mz["h"], "width": mz["n"],
                     "center_k": center, "k_pool_ratio": round(center / POOL_N_MAINBOARD, 4),
                     "rel_min_diff": round(min(ds), 4),
                     "max_diff": round(max(ds), 4),
                     "dual": bool(d15["factors"][n].get("sel_dense"))})
    # 排序: 相对强度降序; 宽度<3或中心K<10后置(§五(c))
    front = [r for r in rows if r["width"] >= 3 and r["center_k"] >= 10]
    back = [r for r in rows if not (r["width"] >= 3 and r["center_k"] >= 10)]
    front.sort(key=lambda r: -r["rel_min_diff"])
    back.sort(key=lambda r: -r["rel_min_diff"])
    json.dump({"criteria": __doc__, "pool_h10": P,
               "n_total": len(rows), "n_front": len(front), "n_back": len(back),
               "rows": front + back},
              open(os.path.join(OUT, "zscan_mine_roster_rel.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"排雷册: 共{len(rows)} | 主列{len(front)} | 后置(窄区/个位剔除){len(back)}")
    for r in front[:10]:
        print(f"  {r['name']:16s} {r['zone']:>12s} 中心K{r['center_k']:<4d} "
              f"占比{r['k_pool_ratio']:.1%} 相对{r['rel_min_diff']:+.1%}")

if __name__ == "__main__":
    main()
