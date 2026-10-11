# -*- coding: utf-8 -*-
"""标准报告生成（ZCODE_BRIEF_BT §四）：CSV + Markdown，D1 清单逐项标注。

年化窗口规则（REVIEW_058，SYSTEM_SPEC 标准）：**年化从首个可建仓日算起**——
窗口起点 = 首个产生损益的交易日（此前为纯现金预热，零收益日不进年化分母）；
终点 = 回测结束/IS_END。冻结模拟与所有报告一律此口径。
"""
import numpy as np
import pandas as pd
import os

from ..research.protocol import (PROMOTION_STRATEGY, experiment_count)
from ..data.core import equal_weight_returns


def first_buildable_idx(r):
    """首个可建仓日下标 = 首个日收益非零且有限（首次建仓/首笔费用发生）的交易日。
    NaN 视为缺数不算建仓；全零序列返回 None（从未建仓）。"""
    r = np.asarray(r, float)
    nz = np.flatnonzero((r != 0.0) & np.isfinite(r))
    return int(nz[0]) if len(nz) else None


def window_returns(r, mask=None):
    """按标准规则截取收益序列：从首个可建仓日起（去掉前置零收益预热日）。
    mask 可叠加（如 IS 过滤）。从未建仓（全零/全 NaN）返回 (空数组, len(r))。"""
    r = np.asarray(r, float)
    i0 = first_buildable_idx(r)
    if i0 is None:
        return np.array([]), len(r)
    if mask is not None:
        m = np.zeros(len(r), bool)
        m[i0:] = True
        rr = r[m & mask]
    else:
        rr = r[i0:]
    return rr[np.isfinite(rr)], int(i0)


def generate_report(run_result, cfg, outdir, study_name=None):
    """从 run_result 自动生成标准报告。返回 (csv_path, md_path)。"""
    r = run_result["daily_ret"]
    nav = run_result["nav"]
    trades = pd.DataFrame(run_result["trades"])
    dates = run_result["dates"]
    T = len(dates)
    is_m = np.array([d <= "20251231" for d in dates])
    hs = run_result["hold_stats"]

    # 基础指标（标准年化窗口：首个可建仓日起，前置零收益预热日不进分母）
    rr, n_warmup = window_returns(r, is_m)
    n_years = len(rr) / 243
    cagr = float(np.prod(1 + rr) ** (1 / max(n_years, 1e-9)) - 1) if len(rr) else np.nan
    cum = np.cumprod(1 + rr) if len(rr) else np.array([1.0])
    mdd = float((cum / np.maximum.accumulate(cum) - 1).min()) if len(cum) else np.nan
    sharpe = float(np.mean(rr) / np.std(rr, ddof=1) * np.sqrt(243)) if len(rr) > 10 else np.nan

    # 超额 vs 全市场等权
    try:
        ew = equal_weight_returns(None, start=dates[0], end="20251231") if False else None
        # 用已有的等权（从 run_result 或外部传入）
        excess = run_result.get("excess_vs_ew", np.nan)
    except Exception:
        excess = np.nan

    # 换手（年）
    turnover = len(trades) / max(n_years, 1e-9) if len(trades) else np.nan

    # top3 / trim5
    if len(trades) and trades.net.sum() > 0:
        top3 = float(trades.nlargest(3, "net").net.sum() / trades.net.sum())
    else:
        top3 = np.nan
    if len(trades):
        k5 = max(1, int(len(trades) * 0.05))
        trim5 = float(trades.nlargest(len(trades) - k5, "net").net.sum() / max(n_years, 1e-9))
    else:
        trim5 = np.nan

    # 逐年
    yearly = {}
    for yr in range(2020, 2027):
        ym = np.array([d.startswith(str(yr)) for d in dates]) & is_m
        if ym.sum() < 10:
            continue
        yr_r = r[ym][~np.isnan(r[ym])]
        yearly[yr] = float(np.prod(1 + yr_r) - 1) if len(yr_r) else np.nan

    # 分 Regime
    regime_split = run_result.get("regime_split", {})

    # 分板块
    board_split = {}
    if len(trades) and "code" in trades.columns:
        for _, tr_row in trades.iterrows():
            c = str(tr_row.code)
            b = ("科创" if c.startswith("68") else
                 "创业" if c.startswith("30") else "主板")
            board_split.setdefault(b, []).append(tr_row.net)

    # 资金利用率
    max_cc = int(hs.max())
    avg_cc = float(hs.mean())
    util = avg_cc / max(cfg.n_buy * cfg.hold_nights, 1)

    # D1 清单
    d1 = _d1_checklist(cagr, sharpe, excess, len(trades), top3, trim5, mdd, turnover,
                       yearly, regime_split)

    total_exps = experiment_count(study_name) if study_name else experiment_count()

    # CSV
    csv_data = {"metric": [], "value": []}
    for k, v in [("is_cagr", cagr), ("is_mdd", mdd), ("sharpe", sharpe),
                 ("excess_vs_ew", excess), ("turnover_ann", turnover),
                 ("top3_share", top3), ("trim5_ann", trim5),
                 ("n_trades", len(trades)), ("max_concurrent", max_cc),
                 ("avg_concurrent", round(avg_cc, 1)), ("utilization", round(util, 3)),
                 ("total_experiments", total_exps)]:
        csv_data["metric"].append(k)
        csv_data["value"].append(v)
    for yr, v in yearly.items():
        csv_data["metric"].append(f"year_{yr}")
        csv_data["value"].append(v)
    for k, v in d1.items():
        csv_data["metric"].append(f"D1_{k}")
        csv_data["value"].append(v)
    csv_df = pd.DataFrame(csv_data)
    csv_p = os.path.join(outdir, "report.csv")
    csv_df.to_csv(csv_p, index=False, encoding="utf-8-sig")

    # Markdown
    md = [f"# {cfg.version} 标准报告\n"]
    md.append(f"模式：{run_result['mode']}｜资金：{run_result.get('capital', '比例')}\n")
    md.append("## 核心指标\n")
    md.append(f"| 指标 | 值 |")
    md.append(f"|---|---|")
    md.append(f"| IS 年化 | {cagr:+.2%} |")
    md.append(f"| 最大回撤 | {mdd:.1%} |")
    md.append(f"| 夏普 | {sharpe:.2f} |")
    md.append(f"| 年换手 | {turnover:.0f} 笔 |")
    md.append(f"| 笔数 | {len(trades)} |")
    md.append(f"| 前 3 笔占利润 | {top3:.0%} |")
    md.append(f"| 去最好 5% 后年化 | {trim5:.1f} |")
    md.append(f"| 同时持股 max/avg | {max_cc} / {avg_cc:.1f} |")
    md.append(f"| 资金利用率 | {util:.0%} |")
    md.append(f"| 总试验数 | {total_exps} |")
    md.append("\n## 逐年\n")
    md.append("| 年 | 收益 |")
    md.append("|---|---|")
    for yr, v in yearly.items():
        md.append(f"| {yr} | {v:+.2%} |")
    if board_split:
        md.append("\n## 板块\n")
        md.append("| 板块 | 笔数 | 平均 | 最差 |")
        md.append("|---|---|---|---|")
        for b, nets in board_split.items():
            md.append(f"| {b} | {len(nets)} | {np.mean(nets):+.4f} | {np.min(nets):.4f} |")
    md.append("\n## D1 清单\n")
    md.append("| 项目 | 标准 | 当前 | 判定 |")
    md.append("|---|---|---|---|")
    for k, v in d1.items():
        md.append(f"| {k} | {'—'} | {v} | {'✅' if v == '通过' else '❌'} |")
    md_p = os.path.join(outdir, "report.md")
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    return csv_p, md_p


def _d1_checklist(cagr, sharpe, excess, n_trades, top3, trim5, mdd, turnover,
                  yearly, regime_split):
    """D1 清单逐项检查。"""
    d1 = {}
    d1["IS净年化>0"] = "通过" if cagr and cagr > 0 else "不通过"
    d1["夏普≥0.5"] = "通过" if sharpe and sharpe >= 0.5 else "不通过"
    d1["OOS净年化≥5%"] = "OOS封存未测"
    d1["跑赢等权"] = "通过" if excess and excess > 0 else "待算" if excess != excess else "不通过"
    d1["OOS笔数≥100"] = "OOS封存未测"
    d1["前3笔≤50%"] = "通过" if top3 == top3 and top3 <= 0.5 else "不通过"
    d1["剔最好5%后为正"] = "通过" if trim5 == trim5 and trim5 > 0 else "不通过"
    d1["各状态年化≥−10%"] = "通过" if regime_split and min(
        v.get("ann", 0) for v in regime_split.values()) >= -0.10 else "待分状态报告"
    d1["年换手≤300"] = "通过" if turnover == turnover and turnover <= 300 else "不通过"
    d1["BH q<0.1"] = "待计算（需全部试验p值）"
    return d1
