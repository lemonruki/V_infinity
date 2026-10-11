# -*- coding: utf-8 -*-
"""试验登记：每次评估或训练都必须登记（family 必填），并检查每周预算。"""
import datetime as _dt
import json
import os

WEEKLY_BUDGET = 50


def register(study, family, factor, params, start, end, metrics, note="",
             n_configs=1, _fallback_path=None):
    """登记一次试验。n_configs：一组网格里的配置数（一组网格记一条，配置数写进 params）。
    优先写入 vinf.research.protocol 的 experiments.jsonl；测试时可指定 _fallback_path。"""
    if not family:
        raise ValueError("family 必填（S10 切分依据）")
    from vinf.timeutil import now_cn      # SYSTEM_SPEC v1.7 §3.1：禁裸本地时钟
    params = dict(params or {})
    params.update({"family": family, "n_configs": int(n_configs)})
    if _fallback_path is None:
        from vinf.research.protocol import register_experiment
        return register_experiment(study=study, factor=factor, params=params,
                                   start=start, end=end, metrics=metrics, note=note)
    rec = {"ts": now_cn().strftime("%F %T"), "study": study, "factor": factor,
           "params": params, "range": [str(start), str(end)], "metrics": metrics,
           "note": note, "source": "research", "for_tuning": True}
    with open(_fallback_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def week_usage(path, family=None, today=None):
    """本自然周（周一起）已登记的试验数（按 n_configs 累加）。"""
    today = today or _dt.date.today()
    monday = today - _dt.timedelta(days=today.weekday())
    n = 0
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    for ln in lines:
        if not ln.strip():
            continue
        r = json.loads(ln)
        try:
            d = _dt.datetime.strptime(str(r.get("ts", ""))[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        p = r.get("params", {})
        if d >= monday and (family is None or p.get("family") == family) \
                and r.get("source", "research") == "research":
            n += int(p.get("n_configs", 1))
    return n


def check_budget(path, n_new, family=None, budget=WEEKLY_BUDGET):
    used = week_usage(path, family)
    if used + n_new > budget:
        raise RuntimeError(f"本周试验预算不足：已用 {used}，本次 {n_new}，上限 {budget}")
    return used


def family_total(path, family):
    """本家族累计登记的试验配置数（不分周，按 n_configs 累加；只计 research 来源）。DSR 的试验次数用它。"""
    if not family:
        raise ValueError("family 必填")
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    for ln in lines:
        if not ln.strip():
            continue
        r = json.loads(ln)
        p = r.get("params", {})
        if p.get("family") == family and r.get("source", "research") == "research":
            n += int(p.get("n_configs", 1))
    return n
