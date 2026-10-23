import numpy as np

def pick_h(grid, values):
    """v2（R-20261024-12）。平区间 = 含最大值、每档都 ≥ max(0, 0.5×最大值) 的最长连续档；没有正值 → None。
    平区间只有 1 档（孤峰）→ None。慢侧：两侧都有有限值时取较高一侧；平区间碰到左边界（最短 H）→ 慢侧 = 右；
    碰到右边界 → 不偏；两侧相等或有缺值 → 慢侧 = 右（取较长 H）。
    奇数档取中心再向慢侧偏一档（不出区间）；偶数档取两中心中靠慢侧的一档。结果不得等于峰值，除非区间内别无选择。"""
    v = np.array([np.nan if x is None else float(x) for x in values])
    trace = {"grid": list(grid), "values": [None if not np.isfinite(x) else float(x) for x in v], "rule": "pick_h_v2"}
    if not np.isfinite(v).any() or np.nanmax(v) <= 0:
        trace["reason"] = "没有正值，不选"
        return None, trace
    m = int(np.nanargmax(v))
    thr = max(0.0, 0.5 * float(v[m]))
    ok = np.isfinite(v) & (v >= thr)
    lo = hi = m
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    while hi + 1 < len(v) and ok[hi + 1]:
        hi += 1
    n = hi - lo + 1
    trace.update(peak=grid[m], threshold=thr, flat=[grid[lo], grid[hi]], n_flat=n)
    if n == 1:
        trace["reason"] = "孤峰（平区间仅 1 档），不选"
        return None, trace
    left_ok = lo - 1 >= 0 and np.isfinite(v[lo - 1])
    right_ok = hi + 1 < len(v) and np.isfinite(v[hi + 1])
    if hi + 1 >= len(v):
        slow = 0
    elif lo - 1 < 0:
        slow = 1
    elif left_ok and right_ok and v[lo - 1] > v[hi + 1]:
        slow = -1
    else:
        slow = 1
    if n % 2 == 1:
        c = lo + n // 2 + slow
    else:
        c = lo + n // 2 if slow >= 0 else lo + n // 2 - 1
    c = min(max(c, lo), hi)
    if c == m:  # 避开峰值：在区间内向慢侧（默认右）挪一档
        c2 = c + (slow if slow != 0 else 1)
        if lo <= c2 <= hi:
            c = c2
        elif lo <= c - (slow if slow != 0 else 1) <= hi:
            c = c - (slow if slow != 0 else 1)
    trace.update(slow_side=slow, picked=grid[c], picked_is_peak=bool(c == m))
    return grid[c], trace

if __name__ == "__main__":
    G = [3, 5, 7, 10, 15, 20, 30]
    cases = {
        "a191_095 K10 W2": ([.181, .132, .073, .098, -.043, -.043, -.054], 5),
        "a191_095 K30 W2": ([.116, .085, .058, .056, .075, .008, -.024], 7),
        "孤峰": ([-.1, -.1, -.1, -.1, .000314, -.1, -.1], None),
        "全负": ([-.1] * 7, None),
        "中间平台": ([.01, .05, .10, .09, .08, .02, .0], 10),
        "右边界平台": ([.0, .0, .0, .0, .08, .09, .10], 20),
        "含缺值": ([.1, None, .09, .0, .0, .0, .0], None),
    }
    bad = 0
    for k, (vals, want) in cases.items():
        got, tr = pick_h(G, vals)
        flag = "OK " if got == want else "BAD"
        bad += got != want
        print(flag, k, "->", got, "flat", tr.get("flat"), tr.get("reason", ""))
    raise SystemExit(bad)
