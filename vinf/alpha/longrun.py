# -*- coding: utf-8 -*-
"""开工令 SO-20261012-02（因子长跑）的试验上限：用户授权 AUTH:FACTORY-LONGRUN-700（取代 520）。

每个阶段一个 family，各自有上限；五个阶段合计 700。每次评估或训练前先按试验台账核对本阶段已用数 + 本次计划数
≤ 本阶段上限，超出直接 RuntimeError（用完即停，红线）。这份授权代替周预算（trials.WEEKLY_BUDGET）用于本开工令的五个阶段。
"""
from . import trials

AUTH = "AUTH:FACTORY-LONGRUN-700"
START_ORDER = "SO-20261012-02"
STAGES = {                                     # 阶段 → (family, 上限)
    "w2e": ("w2e_events_2020_2021", 15),
    "w3": ("w3_rolling_2022_2023", 30),
    "lib_w2": ("lib_w2_screen_2020_2021", 442),    # D-SO2-4（10-13 03:15）：从 450 挪 8 次给库内 W3（W2 实际用 359）
    "lib_w3": ("lib_w3_rolling_2022_2023", 93),    # D-SO2-4：85 → 93；合计 700 不变
    "combo": ("combo_grid_2022_2023", 120),
}
TOTAL = 700
assert sum(c for _, c in STAGES.values()) == TOTAL


def family(stage):
    return STAGES[stage][0]


def used(path, stage):
    return trials.family_total(path, family(stage))


def check_stage(path, stage, n_new):
    """本阶段已用 + n_new ≤ 上限，且五个阶段合计 ≤ TOTAL；返回本阶段已用数。超出 → RuntimeError（不跑）。"""
    if stage not in STAGES:
        raise ValueError(f"未知阶段 {stage}（{sorted(STAGES)}）")
    fam, cap = STAGES[stage]
    u = trials.family_total(path, fam)
    if u + int(n_new) > cap:
        raise RuntimeError(f"{stage}（{fam}）试验上限 {cap}：已用 {u}，本次 {n_new}，超出（{AUTH}）——停止")
    tot = sum(trials.family_total(path, f) for f, _ in STAGES.values())
    if tot + int(n_new) > TOTAL:
        raise RuntimeError(f"开工令 {START_ORDER} 合计上限 {TOTAL}：已用 {tot}，本次 {n_new}，超出——停止")
    return u


def ledger_summary(path):
    """{阶段: {family, cap, used}} 与合计（写进 PR 的累计试验数）。"""
    out = {s: {"family": f, "cap": c, "used": trials.family_total(path, f)} for s, (f, c) in STAGES.items()}
    return out, sum(v["used"] for v in out.values())
