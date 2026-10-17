# -*- coding: utf-8 -*-
"""合成数据：带一个可观测的“真信号”，用来检验框架能否找回它、能否抓住未来函数。

C2 起底层改用 synth_base.make_synth_base：键、单位、旗标口径与真实 base 一致，并含停牌、
涨跌停、ST、退市、新股、S 前缀、除权等情形。前 10 只股票（clean_head）不植入事件。
C3b 起默认再用真实的 vinf.data.pit_grids.PITGrids，从合成原始表（synth_tables）构造
PIT 扩展网格并入 base，使登记表里的全部特征都能在合成 base 上计算。"""
import sqlite3

import numpy as np

from synth_base import make_synth_base
from synth_tables import make_synth_tables, load_into


def make_signal(T, N, rho=0.95, seed=7):
    """AR(1) 截面信号：s[t] = rho·s[t-1] + sqrt(1-rho²)·噪声，每只股票方差 1。"""
    rng = np.random.default_rng(seed)
    s = np.zeros((T, N))
    s[0] = rng.standard_normal(N)
    for t in range(1, T):
        s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    return s


def add_ext_grids(base, seed=7, truth=None):
    """用 PITGrids 从合成原始表构造扩展网格并入 base（就地修改并返回 base）。
    PITGrids 的窗口只取 ≤ SEAL3_TO（20231229）的交易日，所以不触发 holdout 检查、
    不需要任何屏蔽；之后的行（合成 base 为了测 holdout 守卫会越过封存线）填 NaN。"""
    from vinf.data.pit_grids import PITGrids
    from vinf.research.protocol import SEAL3_TO
    T, N = base["T"], base["N"]
    k = sum(1 for d in base["dates"] if d <= SEAL3_TO)
    con = load_into(sqlite3.connect(":memory:"), make_synth_tables(base, seed=seed, truth=truth))
    try:
        g = PITGrids(con, base["dates"][:k], base["codes"], family="synthetic_test")
        grids = {}
        grids.update(g.daily_basic())
        grids.update(g.moneyflow())
        grids.update(g.margin(("rzye", "rzmre")))
        grids.update(g.top10())
        grids.update(g.fin_metrics())
        grids.update(g.industry())                       # C8：sw_l1（事件研究对照组、中性化默认用它）
        grids.update(g.info_event_grids())               # R1b：E6、E7 事件网格
        grids.update(g.unlock_ahead())                   # R1b：E8
        grids.update(g.holder_number())                  # R1c：E2
        grids.update(g.lhb())                            # R1c：E3
        grids.update(g.survey())                         # R1c2：E11
        grids.update(g.repurchase())                     # R1c2：E12
        grids.update(g.cyq())                            # R1c2：E14
        if truth is not None:
            grids.update(g.limit_touch())
            grids.update(g.limit_list())
            grids.update(g.daily_hl())                   # R1c：E1
            grids.update(g.daily_vol())                  # 因子库：raw_vol
            grids.update(g.block_trade())                # R1c2：E13
    finally:
        con.close()
    for key, v in grids.items():
        full = np.full((T, N), np.nan)
        full[:k] = v
        base[key] = full
    return base


def make_base(T=1100, N=300, beta=0.004, rho=0.95, seed=7, start="2020-01-02", ext=True):
    """返回 (base, s)。第 t 天收盘到收盘的对数收益含 beta × s[t-1]（信号在 t-1 收盘可观测）。
    ext=True（默认）时并入 PIT 扩展网格。"""
    s = make_signal(T, N, rho=rho, seed=seed)
    base, truth = make_synth_base(T=T, N=N, seed=seed, start=start, signal=s, beta=beta)
    if ext:
        add_ext_grids(base, seed=seed, truth=truth)
    return base, s
