# -*- coding: utf-8 -*-
"""命令行入口。

用法：
  python -m vinf_factors build --start 20191202 --end 20260930 --adj hfq
  python -m vinf_factors validate --n 300 --seed 20261004 --adj-source sfp
"""
import sys, io, json, time

_STDOUT = None
if hasattr(sys.stdout, "buffer"):
    _STDOUT = sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)


def guard_trading_window():
    """交易日 16:30–21:30 禁止大批量读取（任务书规则 5）。"""
    import pandas as pd
    from . import data as D
    now = pd.Timestamp.now()
    hm = now.hour * 100 + now.minute
    today = now.strftime("%Y%m%d")
    con = D.connect_ro()
    cal = D.load_calendar(con)
    con.close()
    is_open = cal.loc[cal.cal_date == today, "is_open"]
    trading_today = (len(is_open) > 0 and str(is_open.iloc[0]) == "1")
    if trading_today and 1630 <= hm <= 2130:
        print(f"[GUARD] {today} 为交易日且当前 {hm} 处于 16:30-21:30，拒绝大批量读取")
        sys.exit(2)
    print(f"[GUARD] {now} trading_today={trading_today} -> OK")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    import argparse
    if cmd == "build":
        from .build import build
        ap = argparse.ArgumentParser(prog="vinf_factors build")
        ap.add_argument("--start", default="20191202")
        ap.add_argument("--end", default="20260930")
        ap.add_argument("--adj", default="hfq", choices=["bfq", "hfq", "qfq"])
        ap.add_argument("--out", default="out")
        ap.add_argument("--db", default=None)
        ap.add_argument("--chunk", type=int, default=600)
        ap.add_argument("--codes-file", default="")
        ap.add_argument("--qfq-ref-date", default="20260930")
        a = ap.parse_args(argv[1:])
        guard_trading_window()
        codes = None
        if a.codes_file:
            codes = [x.strip() for x in open(a.codes_file, encoding="utf-8") if x.strip()]
        kw = dict(start=a.start, end=a.end, base=a.adj, out_dir=a.out, chunk_size=a.chunk,
                  qfq_ref_date=a.qfq_ref_date)
        if a.db:
            from . import data as D
            kw["db_path"] = a.db
        if codes is not None:
            kw["codes"] = codes
        res = build(**kw)
        print("[BUILD RESULT]", json.dumps(res, ensure_ascii=False))
        return 0
    if cmd == "validate":
        import runpy, os
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "scripts", "07_validate.py")
        sys.argv = ["07_validate.py"] + argv[1:]
        runpy.run_path(script, run_name="__main__")
        return 0
    print(f"未知子命令: {cmd}\n{__doc__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
