# -*- coding: utf-8 -*-
"""bars5m_qa: REVIEW_122 修复——在 pull_1650 之后重跑 5 分钟线 QA.

根因: job_bars5m_collect 的 synthesize 在 pull_1650(16:50) 之前执行,
daily 表中当日数据尚未入库 → qa_vs_daily 查到 0 行 → n_cmp=0 每天失败.

修复: 新增独立任务 bars5m_qa, 注册在 pull_1650 完成后(约 17:05),
只重跑 QA 比对(不做采集/合成), 使用已有的 parquet 文件.

dry-run: --dry-run 模式只打印比对结果, 不写状态/不告警.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT_DIR = os.path.join(REPO, "out", "bars5m")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYYMMDD, 缺省今天")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from datetime import datetime
    day = a.date or datetime.now().strftime("%Y%m%d")

    parquet = os.path.join(OUT_DIR, f"year={day[:4]}", f"bars5m_{day}.parquet")
    if not os.path.exists(parquet):
        # 修复(事故#12): 非交易日无 parquet 是正常情况, 返回 0 让计划任务显示成功;
        # 交易日缺 parquet 仍返回 2(真实失败信号)。交易日历与 ops/runner._is_trade_day 同源。
        try:
            from vinf.data.core import connect_ro
            from vinf.news.sessions import TradeCalendar
            con = connect_ro()
            cal = TradeCalendar(con)
            is_td = day in cal.days
            con.close()
        except Exception as e:
            print(f"[bars5m_qa] 交易日历查询失败 {e!r}, 按交易日处理(返回2)")
            is_td = True
        if is_td:
            print(f"[bars5m_qa] {parquet} 不存在(交易日), 退出")
            return 2
        print(f"[bars5m_qa] {parquet} 不存在(非交易日 {day}), 正常跳过, 退出 0")
        return 0

    df = pd.read_parquet(parquet)
    print(f"[bars5m_qa] parquet: {len(df)}行 {df.code.nunique()}只")

    from vinf.data.bars5m import qa_vs_daily
    from vinf.data.core import connect_ro
    con = connect_ro()
    qa = qa_vs_daily(df, con, day)
    con.close()

    print(f"[bars5m_qa] n_cmp={qa['n_cmp']} coverage={qa['coverage_pct']:.1%} pass={qa['pass']}")
    if not a.dry_run:
        print(f"[bars5m_qa] 写状态...")
        # TODO: 注册到 ops jobs, 写 status JSON
    else:
        print(f"[bars5m_qa] dry-run, 不写状态")
    return 0 if qa['pass'] else 4

if __name__ == "__main__":
    sys.exit(main())
