# -*- coding: utf-8 -*-
"""W5 衰减监控：把最近一段的 IC 和历史上同长度窗口的分布比较。"""
import numpy as np


def decay_status(ic, window=20, hist_min=120, z_alarm=-2.0, weeks_alarm=3,
                 step=5, expected_sign=1):
    """ic：逐日 IC（按时间顺序）。expected_sign：特征的预期方向（+1/-1）。
    每 step 天看一次最近 window 天的平均 IC（乘以 expected_sign 统一成“越大越好”），
    与此前所有同长度窗口均值的分布比较得到 z 值。
    连续 weeks_alarm 次 z ≤ z_alarm → alarm。"""
    if expected_sign not in (1, -1):
        raise ValueError("expected_sign 必须是 +1 或 -1")
    x = np.asarray(ic, float) * expected_sign
    T = len(x)
    zs = []
    for end in range(hist_min + window, T + 1, step):
        recent = np.nanmean(x[end - window:end])
        hist = np.array([np.nanmean(x[i - window:i])
                         for i in range(window, end - window + 1, step)])
        hist = hist[np.isfinite(hist)]
        if len(hist) < 10 or not np.isfinite(recent):
            continue
        sd = np.std(hist)
        zs.append((end - 1, float((recent - np.mean(hist)) / sd) if sd > 0 else 0.0))
    streak = 0
    for _, z in reversed(zs):
        if z <= z_alarm:
            streak += 1
        else:
            break
    return {"alarm": streak >= weeks_alarm, "streak": streak,
            "latest_z": zs[-1][1] if zs else np.nan, "n_checks": len(zs)}
