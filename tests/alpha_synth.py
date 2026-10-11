# -*- coding: utf-8 -*-
"""合成数据：带一个可观测的“真信号”，用来检验框架能否找回它、能否抓住未来函数。"""
import numpy as np
import pandas as pd


def make_base(T=1100, N=300, beta=0.004, rho=0.95, seed=7, start="2020-01-02"):
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range(start, periods=T)]
    s = np.zeros((T, N))
    s[0] = rng.standard_normal(N)
    for t in range(1, T):
        s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    # 第 t 天的收盘到收盘收益由 t-1 天的信号驱动（信号在 t-1 收盘可观测）
    r = np.zeros((T, N))
    r[1:] = beta * s[:-1] + 0.02 * rng.standard_normal((T - 1, N))
    close = 50.0 * np.exp(np.cumsum(r, axis=0))
    on = 0.002 * rng.standard_normal((T, N))
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1] * np.exp(on[1:])
    amount = np.exp(rng.normal(18, 0.5, (T, N)))          # 元
    total_mv = np.exp(rng.normal(13, 0.8, (T, N)))        # 万元（约 4.4 亿 ~ 几百亿）
    total_mv = np.maximum(total_mv, 2e5)
    base = dict(dates=dates, T=T, N=N, codes=np.array([f"{600000 + i:06d}" for i in range(N)]),
                chfq=close, ohfq=open_, raw_close=close, raw_open=open_, amount=amount,
                total_mv=total_mv, traded=np.ones((T, N), bool), delist=np.zeros((T, N), bool),
                st_kind=np.zeros((T, N), int), board=np.full(N, 2))
    return base, s
