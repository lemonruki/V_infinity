# -*- coding: utf-8 -*-
"""D1a：导出设计期研究快照（Zcode 在本机运行）。

    python scripts/export_research_snapshot.py --out <目录> [--pilot] [--chunk-rows N]
    python scripts/export_research_snapshot.py --check-only      # 只扫描，不写任何文件
    python scripts/export_research_snapshot.py --format 3 --out <目录> [--skip-extra-tables]   # 快照 v3

- 只导出设计期 20200102..20231229 的数据；family 固定为 research_snapshot，读取全部经过 S10 守卫；
  v2：daily 另导出 pre_close、vol、amount，新增 adj_factor 表；价格网格仍从 20200102 开始，没有预热段
  （D-SO2-1：2019 年不解封；预热段机制保留，见 docs/OPEN_DECISIONS.md D-D1-11）；
- 封存硬约束写在 vinf/data/snapshot_export.py：任何一条不满足就整体失败，临时目录删除，不留半成品；
- --check-only：只连本机库，按导出时同样的过滤和校验规则一次性扫描所有表、所有日期列，输出每个表各日期列的
  最大值、越线行数（剔除前 / 剔除后）、会被剔除的行数和 validate_frame 会报的错，不写任何文件；
- --pilot：只导出一个约 50MB 的 base_grids 样本文件 + MANIFEST.json，用来试通上传和下载；
- --format 3（SO-20261018-01 补充 10-18 02:55）：另导出创业板、科创板 2020–2023 的行情网格（只用于横截面排名，不进交易
  股票池），以及 E20、E26 需要的表（列名写在 vinf/data/snapshot_v3_tables.json，以 Zcode 从本机库确认的为准；还是占位时
  拒绝，--skip-extra-tables 先只导出行情部分）；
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
    ap.add_argument("--out", default=None, help="输出目录（不能已存在；--check-only 时不需要）")
    ap.add_argument("--check-only", action="store_true", help="只扫描、不写任何文件")
    ap.add_argument("--pilot", action="store_true", help="只导出约 50MB 的样本文件，试通上传和下载")
    ap.add_argument("--chunk-rows", type=int, default=None,
                    help="原始表每批读取的行数（也是分片的最大行数），默认 500000；内存紧张时调小")
    ap.add_argument("--format", type=int, choices=(2, 3), default=2, help="快照格式（默认 2；3 = 另含只用于排名的创业板、科创板）")
    ap.add_argument("--v3-tables", default=None, help="v3 新增表的列清单（默认 vinf/data/snapshot_v3_tables.json）")
    ap.add_argument("--skip-extra-tables", action="store_true", help="v3：新增表的列名还没确认时，先只导出行情部分")
    a = ap.parse_args(argv)
    if not a.check_only and not a.out:
        ap.error("需要 --out（或者用 --check-only 只扫描）")
    from vinf.data import snapshot_export as X
    kw = {} if a.chunk_rows is None else {"chunk_rows": a.chunk_rows}
    own = con is None
    if own:
        from vinf.data.core import connect_ro
        con = connect_ro()
    t0 = time.time()
    if a.check_only:
        try:
            rep = X.check_only(con, family=X.FAMILY, loader=loader, version=a.format, v3_tables_path=a.v3_tables, **kw)
        finally:
            if own:
                con.close()
        print(X.format_check(rep), end="")
        print(f"[check-only] {time.time() - t0:.0f}s", flush=True)
        return 0 if rep["ok"] else 1
    try:
        m = X.export(con, a.out, family=X.FAMILY, loader=loader, pilot=a.pilot, version=a.format,
                     v3_tables_path=a.v3_tables, skip_extra_tables=a.skip_extra_tables, **kw)
    finally:
        if own:
            con.close()
    total = sum(f["bytes"] for f in m["files"])
    print(f"[snapshot] {'pilot ' if m['pilot'] else ''}{len(m['files'])} 个文件，{total / 2**20:.1f} MB，"
          f"日期上限 {X.manifest_date_max(m)}，缺表 {m['missing_tables']}，{time.time() - t0:.0f}s → {a.out}")
    for t, d in (m.get("dropped_rows") or {}).items():
        print(f"[snapshot] 剔除 {t}：{d['condition']}，{d['rows']} 行，保留 {d['kept']} 行（规则 {d['rule']}）")
    print(f"[snapshot] commit {m['commit']}：请打标签 snapshot-export-{(m['commit'] or '')[:7]} 并推送"
          "（云端推不了时先用 claude/snapshot-export-<短哈希> 分支保留）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
