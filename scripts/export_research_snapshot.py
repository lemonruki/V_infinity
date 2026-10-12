# -*- coding: utf-8 -*-
"""D1a：导出设计期研究快照（Zcode 在本机运行）。

    python scripts/export_research_snapshot.py --out <目录> [--pilot]

- 只导出设计期 20200102..20231229 的数据；family 固定为 research_snapshot，读取全部经过 S10 守卫；
- 封存硬约束写在 vinf/data/snapshot_export.py：任何一条不满足就整体失败，临时目录删除，不留半成品；
- --pilot：只导出一个约 50MB 的 base_grids 样本文件 + MANIFEST.json，用来试通上传和下载；
- 输出目录不能已存在（快照只写一次，不覆盖）。上传到数据仓库 lemonruki/V_infinity_data 由 Zcode 完成；
  代码仓库不放任何数据文件。
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None, con=None, loader=None):
    ap = argparse.ArgumentParser(description="导出设计期研究快照（≤ 20231229）")
    ap.add_argument("--out", required=True, help="输出目录（不能已存在）")
    ap.add_argument("--pilot", action="store_true", help="只导出约 50MB 的样本文件，试通上传和下载")
    ap.add_argument("--chunk-rows", type=int, default=None,
                    help="原始表每批读取的行数（也是分片的最大行数），默认 500000；内存紧张时调小")
    a = ap.parse_args(argv)
    from vinf.data import snapshot_export as X
    kw = {} if a.chunk_rows is None else {"chunk_rows": a.chunk_rows}
    own = con is None
    if own:
        from vinf.data.core import connect_ro
        con = connect_ro()
    t0 = time.time()
    try:
        m = X.export(con, a.out, family=X.FAMILY, loader=loader, pilot=a.pilot, **kw)
    finally:
        if own:
            con.close()
    total = sum(f["bytes"] for f in m["files"])
    print(f"[snapshot] {'pilot ' if m['pilot'] else ''}{len(m['files'])} 个文件，{total / 2**20:.1f} MB，"
          f"日期上限 {X.manifest_date_max(m)}，缺表 {m['missing_tables']}，{time.time() - t0:.0f}s → {a.out}")
    for t, d in (m.get("dropped_rows") or {}).items():
        print(f"[snapshot] 剔除 {t}：{d['condition']}，{d['rows']} 行（规则 {d['rule']}）")
    print(f"[snapshot] commit {m['commit']}：请打标签 snapshot-export-{(m['commit'] or '')[:7]} 并推送"
          "（云端推不了时先用 claude/snapshot-export-<短哈希> 分支保留）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
