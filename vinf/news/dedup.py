# -*- coding: utf-8 -*-
"""去重（TASK_405N1 S2 + REVIEW_036 二.1 修正）。

- 同来源按原始 id（items 主键）；
- 跨来源按标题相似度归 dup_group——保留全部原始条目，不删；
- **组号全局唯一** = 连通分量的最小 item id（不再每次运行从 g000001 重来）；
- 调用方应把"本次新入库 + 近 24 小时已入库"一起传入（collector 已做），否则同一
  事件被不同来源在不同时段报道时归不到一组；
- 性能：按（日期桶 × 标题长度桶 ±1）分桶，桶内 quick_ratio 预筛再 ratio 精判
  （几千条/次不再是纯平方级）；union-find 归并保证传递性。
"""
import re
from difflib import SequenceMatcher

_SPLIT = re.compile(r"[\s\W＿－—·｜|：:，,。.!！?？\"'“”‘’()\[\]{}<>《》【】]+")


def normalize_title(title: str) -> str:
    """小写、去标点/空白、去常见来源后缀（｜财联社 等）。"""
    t = str(title or "")
    t = re.sub(r"[｜|]\s*[^｜|]{0,12}$", "", t)          # 尾部来源栏
    t = _SPLIT.sub("", t)
    return t.lower()


def title_sim(a: str, b: str) -> float:
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _quick(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).quick_ratio()


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)           # 组号=最小 id（全局唯一且稳定）


def assign_dup_groups(rows, threshold=0.90, day_key=None):
    """rows: [{"id","title",...}]（新条目 + 近 24h 已入库条目）。
    day_key: fn(row)→日期串（收集日；缺省全同桶）。桶=日 × 标题长度//16（±1 长度桶、
    ±1 日桶都互比，覆盖 24h 跨收集日的情形）；桶内 quick_ratio 预筛再精判；union-find
    归并保证传递性。返回 {id: dup_group}（单例组号=自身 id，全局唯一）。"""
    uf = _UF()
    buckets = {}                                          # (day, lb) -> [(id, norm)]
    days = set()
    for r in rows:
        norm = normalize_title(r["title"])
        if not norm:
            continue
        day = day_key(r) if day_key else "A"
        days.add(day)
        buckets.setdefault((day, len(norm) // 16), []).append((r["id"], norm))
        uf.find(r["id"])
    day_list = sorted(days)
    prev_day = {d: p for d, p in zip(day_list[1:], day_list[:-1])}
    for (day, lb), lst in buckets.items():
        cands = list(lst)
        for nd in (day, prev_day.get(day)):              # 同日 + 前一日（24h 窗口跨日）
            for nlb in (lb - 1, lb, lb + 1):
                key = (nd, nlb)
                if key == (day, lb) or key not in buckets:
                    continue
                cands += buckets[key]
        for id1, n1 in lst:
            for id2, n2 in cands:
                if id2 == id1 or abs(len(n1) - len(n2)) > 24:
                    continue
                if _quick(n1, n2) < threshold:
                    continue
                if SequenceMatcher(None, n1, n2).ratio() >= threshold:
                    uf.union(id1, id2)
    return {r["id"]: uf.find(r["id"]) for r in rows}
