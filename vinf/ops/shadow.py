# -*- coding: utf-8 -*-
"""影子前推（任务二，R-20261018-04：新候选样本外检验只剩 2026 一次性检验和影子前推）。

每晚在 A1016 计划（job_plan 21:35）之后由 job_shadow 运行，**独立进程、独立锁**：
1. 结算：对 accounts/shadow/<编号>/picks.jsonl 里持有期已结束的批次，按
   t+1 开盘价 → t+1+H 开盘价（后复权 ohfq，含分红送转）算收益，同时算同日
   主板等权股票池的收益作对照，写 returns.jsonl；
2. 选股：按冻结配置 config/shadow_v1.json 的各候选算当日（决策日 t）选股名单，
   写 picks.jsonl。

口径（与 CLAUDE.md 红线 6/7、A1016 Engine2 一致）：
- 股票池 = Engine2.plan_day 的 t 日口径：主板、非 ST（st_kind>0 剔除）、非 S 前缀、
  t 日有成交、t 日未退市、收盘价（未复权）≥ 2 元、总市值 ≥ 10 亿（ExecConfig 默认值）。
- t+1 停牌或开盘涨停（limit_up_open）→ 未成交（filled=False，不计入收益均值）；
  t+1 已退市同样未成交。
- 持有期内（t+2..t+1+H）退市 → 收益记 −1。
- 退出日停牌 → 按退出日及以前最近一个后复权收盘价计价（exit_suspended=True）。
- 费率 = A1016：佣金 FEE（万 2.5）+ 按日期的印花税/过户费（engine2.fees_at）+ 滑点
  ExecConfig.slip，买卖两侧都收。没有名义本金，最低佣金 5 元不计（30 万/10 只时
  单笔佣金 7.5 元，本来就不触发）。
- 主要指标：excess = ret_filled（候选已成交名字等权）− bench_ret（股票池已成交名字等权）。
  ret_slots（未成交名额按现金 0 收益、除以 K）只作描述。

隔离：只读 A1016 账本（确认当日计划已入账），不实例化 FrozenLedger（它会建目录），
不下单。写入只在 out_root（默认 accounts\\shadow）下，先写临时文件再改名。
"""
import hashlib
import importlib
import json
import os
import re

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(REPO_ROOT, "config", "shadow_v1.json")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
WINDOW_MIN_DAYS = 120                    # 与 plan_next_day 相同的最短窗口


# ---------- 配置 ----------

def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _canon_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def load_config(path=None):
    """读冻结配置并校验候选字段。返回 (cfg, sha256)。"""
    path = path or CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("channel") != "production_planfill":
        raise ValueError(f"影子配置 channel 必须是 production_planfill：{cfg.get('channel')!r}")
    seen = set()
    for c in cfg.get("candidates", []):
        cid = str(c.get("id", ""))
        if not _ID_RE.match(cid) or cid in seen:
            raise ValueError(f"候选编号非法或重复：{cid!r}")
        seen.add(cid)
        if int(c.get("K", 0)) < 1 or int(c.get("H", 0)) < 1:
            raise ValueError(f"候选 {cid} 的 K、H 必须 ≥ 1")
        if not c.get("features"):
            raise ValueError(f"候选 {cid} 没有 features")
        for fs in c["features"]:
            if int(fs.get("sign", 0)) not in (1, -1):
                raise ValueError(f"候选 {cid} 特征 {fs.get('name')} 的 sign 必须是 ±1")
        for m in c.get("modules", []):
            if not str(m).startswith("vinf.alpha."):
                raise ValueError(f"候选 {cid} 只能导入 vinf.alpha.* 模块：{m!r}")
    return cfg, file_sha256(path)


def _features_of(cand):
    """导入候选声明的模块（登记特征），返回 [(Feature, sign, weight)]。"""
    from vinf.alpha import registry
    for m in cand.get("modules", []):
        importlib.import_module(m)
    return [(registry.get(fs["name"]), int(fs["sign"]), float(fs.get("weight", 1.0)))
            for fs in cand["features"]]


# ---------- 股票池与打分（只用 t 日及以前的数据） ----------

def eligible_mask(base, t):
    """Engine2.plan_day 默认口径的 t 日主板股票池（ExecConfig 默认风控阈值）。"""
    from vinf.bt.engine2 import ExecConfig
    cfg = ExecConfig()
    ok = np.asarray(base["board"]) == 2
    ok &= ~(np.asarray(base["st_kind"][t]) > 0)
    if "s_prefix" in base:
        ok &= ~np.asarray(base["s_prefix"][t], bool)
    ok &= np.asarray(base["traded"][t], bool)
    ok &= ~np.asarray(base["delist"][t], bool)
    px = np.asarray(base["raw_close"][t], float)
    mv = np.asarray(base["total_mv"][t], float)
    ok &= np.isfinite(px) & (px >= cfg.risk_px_min)
    ok &= np.isfinite(mv) & (mv >= cfg.risk_mv_min_wan)
    return ok


def _pct_rank(x, mask):
    """mask 内的截面百分位（平均秩/有效数），其余 NaN。"""
    out = np.full(x.shape, np.nan)
    m = mask & np.isfinite(x)
    n = int(m.sum())
    if n == 0:
        return out
    v = x[m]
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    # 并列取平均秩
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    out[m] = (sums / cnt)[inv] / n
    return out


def candidate_score(base, t, feats, elig):
    """t 日综合分：单特征 = sign×值；多特征 = 各特征股票池内百分位×sign 的加权平均
    （缺失特征的权重按可用特征重新归一）。股票池外为 NaN。"""
    if len(feats) == 1:
        f, s, _ = feats[0]
        v = s * f.compute(base)[t]
        v[~elig] = np.nan
        return v
    num = np.zeros(base["N"])
    den = np.zeros(base["N"])
    for f, s, w in feats:
        r = _pct_rank(s * f.compute(base)[t], elig)
        ok = np.isfinite(r)
        num[ok] += w * r[ok]
        den[ok] += w
    out = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    out = np.round(out, 12)                 # 浮点求和次序造成的伪差异不影响并列判定
    out[~elig] = np.nan
    return out


def pick(base, t, cand):
    """返回 (picks[{code,rank,score}], n_eligible)。按分数降序、代码升序决定次序。"""
    feats = _features_of(cand)
    elig = eligible_mask(base, t)
    sc = candidate_score(base, t, feats, elig)
    codes = np.asarray(base["codes"]).astype(str)
    idx = np.flatnonzero(np.isfinite(sc))
    idx = idx[np.lexsort((codes[idx], -sc[idx]))][:int(cand["K"])]
    return ([{"code": codes[j], "rank": i + 1, "score": round(float(sc[j]), 10)}
             for i, j in enumerate(idx)], int(elig.sum()))


# ---------- 收益 ----------

def _fee_rates(d_in, d_out):
    from vinf.bt.engine2 import FEE, ExecConfig, fees_at
    slip = ExecConfig().slip
    _, tr_b = fees_at(d_in, "buy")
    st_s, tr_s = fees_at(d_out, "sell")
    return FEE + tr_b + slip, FEE + st_s + tr_s + slip


def stock_return(base, j, t, H):
    """单只股票 t 日决策、t+1 开盘买、t+1+H 开盘卖的净收益。
    返回 dict(filled, ret, flag)；调用方保证 t+1+H < T。"""
    e, x = t + 1, t + 1 + H
    if (not base["traded"][e, j]) or base["delist"][e, j]:
        return {"filled": False, "ret": None, "flag": "suspended_or_delisted_t1"}
    if base["limit_up_open"][e, j]:
        return {"filled": False, "ret": None, "flag": "limit_up_open_t1"}
    p_in = float(base["ohfq"][e, j])
    if not (np.isfinite(p_in) and p_in > 0):
        return {"filled": False, "ret": None, "flag": "no_open_t1"}
    if np.asarray(base["delist"][e + 1:x + 1, j], bool).any():
        return {"filled": True, "ret": -1.0, "flag": "delisted"}
    flag = "ok"
    p_out = float(base["ohfq"][x, j]) if base["traded"][x, j] else np.nan
    if not (np.isfinite(p_out) and p_out > 0):
        flag = "exit_suspended"
        p_out = np.nan
        for k in range(x, e - 1, -1):
            c = float(base["chfq"][k, j])
            if np.isfinite(c) and c > 0:
                p_out = c
                break
        if not np.isfinite(p_out):
            return {"filled": True, "ret": -1.0, "flag": "no_exit_price"}
    fb, fs = _fee_rates(base["dates"][e], base["dates"][x])
    return {"filled": True, "ret": p_out * (1 - fs) / (p_in * (1 + fb)) - 1.0, "flag": flag}


def cohort_returns(base, t, H, codes, K):
    """一个批次（决策日 t 的选股名单）的候选与对照收益。"""
    ci = {str(c): j for j, c in enumerate(np.asarray(base["codes"]).astype(str))}
    per = []
    for c in codes:
        r = stock_return(base, ci[c], t, H) if c in ci else \
            {"filled": False, "ret": None, "flag": "code_missing"}
        per.append(dict(code=c, **{k: (round(v, 10) if isinstance(v, float) else v)
                                   for k, v in r.items()}))
    filled = [p["ret"] for p in per if p["filled"]]
    bench = [stock_return(base, j, t, H) for j in np.flatnonzero(eligible_mask(base, t))]
    bfill = [b["ret"] for b in bench if b["filled"]]
    ret_filled = float(np.mean(filled)) if filled else None
    bench_ret = float(np.mean(bfill)) if bfill else None
    return {
        "per_stock": per,
        "n_filled": len(filled),
        "ret_filled": ret_filled,
        "ret_slots": float(np.sum(filled)) / K if K else None,
        "bench_ret": bench_ret,
        "bench_n": len(bench),
        "bench_n_filled": len(bfill),
        "excess": (ret_filled - bench_ret
                   if ret_filled is not None and bench_ret is not None else None),
    }


# ---------- 文件 ----------

def _read_jsonl(path):
    rows = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    return rows


def _append_jsonl_atomic(path, rows):
    """原内容 + 新行写临时文件再 os.replace（原有字节不变）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = b""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            old = f.read()
        if old and not old.endswith(b"\n"):
            old += b"\n"
    new = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(old + new.encode("utf-8"))
    os.replace(tmp, path)


def a1016_plan_for(date8, ledger_root, account="main_300k"):
    """只读：A1016 账本里 date8 的计划行（没有返回 None）。不建目录、不写文件。"""
    p = os.path.join(ledger_root, account, "plans.jsonl")
    if not os.path.isfile(p):
        return None
    hit = None
    with open(p, encoding="utf-8") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("date") == date8:
                hit = r
    return hit


def window_days(cfg):
    """加载窗口（开市日数）：覆盖最长回看与最长持有期。"""
    cands = cfg.get("candidates", [])
    if not cands:
        return WINDOW_MIN_DAYS
    lb = 0
    for c in cands:
        for f, _, _ in _features_of(c):
            lb = max(lb, int(f.lookback))
    hmax = max(int(c["H"]) for c in cands)
    return max(WINDOW_MIN_DAYS, lb + 20, hmax + 30)


# ---------- 每晚入口 ----------

def _step(name, ok, **kw):
    d = {"name": name, "ok": bool(ok)}
    d.update(kw)
    return d


def run_nightly(decision_date, load_base, *, config_path=None, out_root=None,
                a1016_ledger_root=None, lock_dir=None, now_iso=None):
    """job_shadow 调用。load_base(decision_date, n_days) -> base（生产走 jobs.py 的
    production_planfill 读取）。返回 runner 约定的 {"steps", "metrics"}；任何异常都收进
    失败步骤（runner 记退出码 4 并报警），不向外抛。"""
    from vinf.bt import planfill as PF
    out_root = out_root or os.path.join(PF.LEDGER_DIR, "shadow")
    a1016_ledger_root = a1016_ledger_root or PF.LEDGER_DIR
    lock_dir = lock_dir or os.path.join(
        os.environ.get("VINF_OPS_ROOT", r"D:\stockdb\ops"), "locks")
    if now_iso is None:
        from vinf.timeutil import iso_cn
        now_iso = iso_cn()
    steps, metrics = [], {"decision_date": decision_date}
    try:
        cfg, sha = load_config(config_path)
    except Exception as e:
        return {"steps": [_step("config", False, error=repr(e)[:200])], "metrics": metrics}
    metrics.update(config_sha256=sha, n_candidates=len(cfg.get("candidates", [])))
    if not cfg.get("candidates"):
        steps.append(_step("config", True, note="no_candidates（候选待审查方冻结）"))
        return {"steps": steps, "metrics": metrics}

    # 顺序守卫：A1016 计划必须已经入账，且 plan 任务不在运行
    if os.path.exists(os.path.join(lock_dir, "plan.lock")):
        return {"steps": [_step("a1016_gate", False, error="plan.lock 存在，A1016 计划仍在运行")],
                "metrics": metrics}
    a_plan = a1016_plan_for(decision_date, a1016_ledger_root)
    if a_plan is None:
        return {"steps": [_step("a1016_gate", False,
                                error=f"A1016 账本无 {decision_date} 计划，影子不运行")],
                "metrics": metrics}
    steps.append(_step("a1016_gate", True, a1016_plan_hash=a_plan.get("hash")))

    try:
        base = load_base(decision_date, window_days(cfg))
        dates = list(base["dates"])
        if decision_date not in dates:
            raise ValueError(f"网格无决策日 {decision_date}（末日 {dates[-1] if dates else None}）")
    except Exception as e:
        steps.append(_step("load_base", False, error=repr(e)[:200]))
        return {"steps": steps, "metrics": metrics}
    t_now = dates.index(decision_date)
    di = {d: i for i, d in enumerate(dates)}
    n_settled = n_picked = 0
    for cand in cfg["candidates"]:
        cid = cand["id"]
        cdir = os.path.join(out_root, cid)
        cand_sha = _canon_sha(cand)
        K, H = int(cand["K"]), int(cand["H"])
        # 1) 结算到期批次
        try:
            done = {r["decision_date"] for r in _read_jsonl(os.path.join(cdir, "returns.jsonl"))}
            new = []
            for p in _read_jsonl(os.path.join(cdir, "picks.jsonl")):
                d = p["decision_date"]
                if d in done:
                    continue
                if d not in di:
                    raise ValueError(f"批次 {d} 不在加载窗口（{dates[0]}..{dates[-1]}）")
                t = di[d]
                if t + 1 + H > t_now:
                    continue                                  # 未到期
                res = cohort_returns(base, t, H, [x["code"] for x in p["picks"]], K)
                new.append(dict(res, decision_date=d, entry_date=dates[t + 1],
                                exit_date=dates[t + 1 + H], candidate=cid, K=K, H=H,
                                config_sha256=sha, candidate_sha256=cand_sha,
                                price="adj_hfq_open", ts=now_iso))
            if new:
                _append_jsonl_atomic(os.path.join(cdir, "returns.jsonl"), new)
            n_settled += len(new)
            steps.append(_step(f"settle:{cid}", True, n_new=len(new)))
        except Exception as e:
            steps.append(_step(f"settle:{cid}", False, error=repr(e)[:200]))
        # 2) 当日选股
        try:
            prev = [r for r in _read_jsonl(os.path.join(cdir, "picks.jsonl"))
                    if r["decision_date"] == decision_date]
            picks, n_elig = pick(base, t_now, cand)
            row = {"decision_date": decision_date, "candidate": cid, "K": K, "H": H,
                   "picks": picks, "n_eligible": n_elig, "config_sha256": sha,
                   "candidate_sha256": cand_sha,
                   "a1016_plan_hash": a_plan.get("hash"), "ts": now_iso}
            if prev:
                same = [x["code"] for x in prev[-1]["picks"]] == [x["code"] for x in picks]
                steps.append(_step(f"pick:{cid}", same, note="already_written",
                                   **({} if same else {"error": "当日已有不同名单，未覆盖"})))
                continue
            _append_jsonl_atomic(os.path.join(cdir, "picks.jsonl"), [row])
            n_picked += 1
            steps.append(_step(f"pick:{cid}", True, n_picks=len(picks), n_eligible=n_elig))
        except Exception as e:
            steps.append(_step(f"pick:{cid}", False, error=repr(e)[:200]))
    metrics.update(n_settled=n_settled, n_picked=n_picked)
    return {"steps": steps, "metrics": metrics}
