# -*- coding: utf-8 -*-
"""家族的前推起始日（forward_start）登记表与读数窗口（审查方裁定 D-C7-1）。

- 已进入前推的家族登记 forward_start；它的监控只读 forward_start 及以后的数据（由生产通道提供）。
- 2024-01-01 到 2026-09-30 一律不读（封存段 + 已暴露段），所以 forward_start 不得早于 2026-10-01。
- 没有 forward_start 的家族只能在设计期 2020-01-01..2023-12-29 内回放。
- 登记表是 vinf/alpha/forward_starts.json；一经登记即冻结，不能改成别的日期（改动要用户签发、手工改文件并在 PR 说明）。
"""
import json
import os
import re

DESIGN_FROM, DESIGN_TO = "20200101", "20231229"
BLACKOUT_FROM, BLACKOUT_TO = "20240101", "20260930"
FORWARD_MIN = "20261001"
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forward_starts.json")

_DATE = re.compile(r"^\d{8}$")


def _check_date(d):
    d = str(d)
    if not _DATE.match(d):
        raise ValueError(f"forward_start 必须是 YYYYMMDD：{d!r}")
    if d < FORWARD_MIN:
        raise ValueError(f"forward_start {d} 早于 {FORWARD_MIN}：{BLACKOUT_FROM}..{BLACKOUT_TO} 一律不读")
    return d


def load_forward_starts(path=None):
    """{family: forward_start}；文件里每个日期都会重新校验。"""
    path = path or DEFAULT_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): _check_date(v) for k, v in raw.items()}


def forward_start(family, path=None):
    if not family:
        raise ValueError("需要显式传 family（S10）")
    return load_forward_starts(path).get(str(family))


def register_forward_start(family, date, path=None):
    """登记（冻结）一个家族的前推起始日。已登记同一日期时什么也不做；登记了别的日期则报错。"""
    if not family:
        raise ValueError("需要显式传 family（S10）")
    path = path or DEFAULT_PATH
    date = _check_date(date)
    cur = load_forward_starts(path)
    if family in cur:
        if cur[family] != date:
            raise PermissionError(f"family={family} 的 forward_start 已冻结为 {cur[family]}，不能改为 {date}")
        return cur
    cur[str(family)] = date
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(cur.items())), f, ensure_ascii=False, indent=2)
        f.write("\n")
    return cur


def read_window(family, asof_date, path=None):
    """family 在截止日 asof_date 可读的日期区间 (lo, hi)，两端都含；越界直接 PermissionError。"""
    asof_date = str(asof_date)
    fs = forward_start(family, path)
    if fs:
        if asof_date < fs:
            raise PermissionError(f"family={family} 的 forward_start 是 {fs}，截止日 {asof_date} 早于它；"
                                  "已进入前推的家族只读 forward_start 及以后的数据")
        lo, hi = fs, asof_date
    else:
        if asof_date > DESIGN_TO:
            raise PermissionError(f"family={family} 没有登记 forward_start，截止日 {asof_date} 越过封存线 "
                                  f"{DESIGN_TO}；只能在 {DESIGN_FROM}..{DESIGN_TO} 内回放")
        lo, hi = DESIGN_FROM, asof_date
    if lo <= BLACKOUT_TO and hi >= BLACKOUT_FROM:          # 防御：上面的规则保证不会发生
        raise PermissionError(f"读数区间 {lo}..{hi} 与 {BLACKOUT_FROM}..{BLACKOUT_TO} 重叠")
    return lo, hi
