# -*- coding: utf-8 -*-
"""合成数据：带一个可观测的“真信号”，用来检验框架能否找回它、能否抓住未来函数。

C2 起底层改用 synth_base.make_synth_base：键、单位、旗标口径与真实 base 一致，并含停牌、
涨跌停、ST、退市、新股、S 前缀、除权等情形。前 10 只股票（clean_head）不植入事件。"""
import numpy as np

from synth_base import make_synth_base


def make_signal(T, N, rho=0.95, seed=7):
    """AR(1) 截面信号：s[t] = rho·s[t-1] + sqrt(1-rho²)·噪声，每只股票方差 1。"""
    rng = np.random.default_rng(seed)
    s = np.zeros((T, N))
    s[0] = rng.standard_normal(N)
    for t in range(1, T):
        s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    return s


def make_base(T=1100, N=300, beta=0.004, rho=0.95, seed=7, start="2020-01-02"):
    """返回 (base, s)。第 t 天收盘到收盘的对数收益含 beta × s[t-1]（信号在 t-1 收盘可观测）。"""
    s = make_signal(T, N, rho=rho, seed=seed)
    base, _ = make_synth_base(T=T, N=N, seed=seed, start=start, signal=s, beta=beta)
    return base, s
