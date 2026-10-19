# -*- coding: utf-8 -*-
"""影子前推（任务二，R-20261018-04：新候选样本外检验只剩 2026 一次性检验和影子前推）。

每晚在 A1016 计划（job_plan 21:35）之后由 job_shadow 运行，**独立进程、独立锁**：
1. 结算：picks.jsonl 里已全部卖出的批次 → returns.jsonl（含逐日路径、相位）；
2. 逐日组合：daily.jsonl（当日所有在持批次日收益的等权平均）；phases.json（各起始相位）；
3. 选股：按冻结配置 config/shadow_v1.json 的各候选算当日（决策日 t）名单 → picks.jsonl。

口径 = R-20261019-07（价格：后复权 ohfq/chfq；日历：网格日期轴）：
- 股票池 = Engine2.plan_day 的 t 日口径：主板、非 ST（st_kind>0 剔除）、非 S 前缀、
  t 日有成交、t 日未退市、未复权收盘价 ≥ 2 元、总市值 ≥ 10 亿（ExecConfig 默认值）。
- 一.未成交（t+1 开盘涨停、停牌、已退市）：该名额当期按现金计、收益 0，不从均值剔除；
  批次收益 = 各名额等权（每个 1/K）之和（名单不足 K 只，空名额也按现金）。另报成交率。
- 二/七.退出日（t+1+H）停牌：顺延到第一个可交易日的开盘价卖出，记录顺延天数；顺延满
  20 个开市日仍停牌 → 按最近收盘价结算（扣卖出费）并标记 stale_exit，复牌后不追溯。
  候选与对照池同一规则（同一函数）；两者都卖完才结算。持有期内（含顺延期）退市 → −1。
- 三/八.多特征：只复现已登记的策略定义（registry 特征，如 zscan_strata），不新造合成；
  需要合成时 = 冻结方向（sign）下的股票池内截面百分位等权平均（不接受 weight）；
  当天至少一半特征有值才参与排名，按有值特征平均。
- 四.重叠批次：每个决策日一批独立记账；某日组合收益 = 当日所有在持批次日收益的等权平均；
  另报各起始相位（相位 = 距该候选首个决策日的开市日数 mod H）的复利结果。
- 费率 = A1016：佣金 FEE（万 2.5）+ 按日期的印花税/过户费（engine2.fees_at）+ 滑点
  ExecConfig.slip，买卖两侧都收。没有名义本金，最低佣金 5 元不计（30 万/10 只时
  单笔佣金 7.5 元，本来就不触发）。
- 候选类型：topk（按 sign×因子取前 K）；pool_filter（SHADOW_PREREG F3：每个排雷器 sign×值 在
  rank_universe 内百分位 ≤ cut 即剔除、取并集，股票池其余股票全部等权持有，K = 名单长度）。
  因子定义按 source 取已登记的实现：library / strata（zscan_strata）/ registry。
- 对照 = 同日同口径主板股票池等权（规则同上，K = 池内股票数）；不扣任何费用（D-SO2-8 基准约定）。
- 批次内逐日按收盘价（chfq）盯市，退出日按卖出净值；逐日收益连乘 = 批次净收益。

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
MAX_DEFER_DAYS = 20                      # R-20261019-07 七：退出顺延上限（开市日）
KINDS = ("topk", "pool_filter")          # pool_filter = 全池剔除后等权持有（SHADOW_PREREG F3）
SOURCES = ("registry", "library", "strata")


# ---------- 配置 ----------

def file_sha256(path):
    """按磁盘字节计算（R-20261019-07 六：LF 字节；.gitattributes 保证检出不转 CRLF）。"""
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
        kind = c.get("kind", "topk")
        if kind not in KINDS:
            raise ValueError(f"候选 {cid} 的 kind 只能是 {KINDS}：{kind!r}")
        if int(c.get("H", 0)) < 1:
            raise ValueError(f"候选 {cid} 的 H 必须 ≥ 1")
        if kind == "topk":
            if int(c.get("K", 0)) < 1:
                raise ValueError(f"候选 {cid} 的 K 必须 ≥ 1")
            specs = c.get("features")
        else:
            if "K" in c:
                raise ValueError(f"候选 {cid}（pool_filter）持有全池剔除后的全部股票，不设 K")
            if not 0 < float(c.get("cut", 0)) < 1:
                raise ValueError(f"候选 {cid} 的 cut 必须在 (0, 1)")
            if c.get("rank_universe") not in ("all_a", "pool"):
                raise ValueError(f"候选 {cid} 的 rank_universe 只能是 all_a / pool")
            specs = c.get("filters")
        if not specs:
            raise ValueError(f"候选 {cid} 没有 features / filters")
        for fs in specs:
            if set(fs) - {"name", "sign", "source"}:
                raise ValueError(f"候选 {cid} 特征只允许 name、sign、source（R-20261019-07 三："
                                 f"等权，不新造合成）：{sorted(fs)}")
            if int(fs.get("sign", 0)) not in (1, -1):
                raise ValueError(f"候选 {cid} 特征 {fs.get('name')} 的 sign 必须是 ±1")
            if fs.get("source", "registry") not in SOURCES:
                raise ValueError(f"候选 {cid} 特征 {fs.get('name')} 的 source 只能是 {SOURCES}")
        for m in c.get("modules", []):
            if not str(m).startswith("vinf.alpha."):
                raise ValueError(f"候选 {cid} 只能导入 vinf.alpha.* 模块：{m!r}")
    return cfg, file_sha256(path)


def _resolve(fs):
    """按 source 取已登记的特征定义（原样复现，不新造）：
    library = vinf.alpha.library.LIB_REGISTRY；strata = zscan_strata.STRATA_REGISTRY；
    registry = vinf.alpha.registry（主登记表）。"""
    src = fs.get("source", "registry")
    if src == "library":
        from vinf.alpha import library as L
        L.load_all()
        return L.LIB_REGISTRY[fs["name"]]
    if src == "strata":
        from vinf.alpha import zscan_strata as Z
        return Z.STRATA_REGISTRY[fs["name"]]
    from vinf.alpha import registry
    return registry.get(fs["name"])


def _features_of(cand):
    """导入候选声明的模块（登记特征），返回 [(Feature, sign)]（topk 用 features，
    pool_filter 用 filters）。"""
    for m in cand.get("modules", []):
        importlib.import_module(m)
    specs = cand["features"] if cand.get("kind", "topk") == "topk" else cand["filters"]
    return [(_resolve(fs), int(fs["sign"])) for fs in specs]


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
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)   # 并列取平均秩
    sums = np.bincount(inv, weights=ranks)
    out[m] = (sums / cnt)[inv] / n
    return out


def candidate_score(base, t, feats, elig):
    """t 日综合分：单特征 = sign×值；多特征 = 各特征 sign×值 在股票池内的百分位等权平均。
    R-20261019-07 八：当天至少一半特征有值才参与排名（按有值特征平均），不足一半为 NaN。
    （特征自身对缺值的规定在 registry 定义里，原样复现。）股票池外为 NaN。"""
    if len(feats) == 1:
        f, s = feats[0]
        v = s * f.compute(base)[t]
        v[~elig] = np.nan
        return v
    num = np.zeros(base["N"])
    den = np.zeros(base["N"])
    for f, s in feats:
        r = _pct_rank(s * f.compute(base)[t], elig)
        ok = np.isfinite(r)
        num[ok] += r[ok]
        den[ok] += 1
    enough = (den > 0) & (2 * den >= len(feats))
    out = np.where(enough, num / np.where(den > 0, den, 1), np.nan)
    out = np.round(out, 12)                 # 浮点求和次序造成的伪差异不影响并列判定
    out[~elig] = np.nan
    return out


def filter_excluded(base, t, cand):
    """pool_filter 的剔除集合（ZSCAN L1 口径，与 #38 replicate_zscan filter 相同）：
    每个排雷器 sign×值 在 rank_universe 内的截面百分位 ≤ cut 即剔除，各排雷器取并集。
    rank_universe：all_a = 当天有成交的全部股票（base 已不含北交所）；pool = 主板股票池。"""
    feats = _features_of(cand)
    uni = (np.asarray(base["traded"][t], bool) if cand["rank_universe"] == "all_a"
           else eligible_mask(base, t))
    ex = np.zeros(base["N"], bool)
    for f, s in feats:
        r = _pct_rank(s * f.compute(base)[t], uni)
        ex |= np.isfinite(r) & (r <= float(cand["cut"]))
    return ex


def pick(base, t, cand):
    """返回 (picks[{code,rank,score}], n_eligible)。
    topk：按分数降序、代码升序取前 K；pool_filter：股票池剔除后的全部股票（代码升序，等权）。"""
    elig = eligible_mask(base, t)
    codes = np.asarray(base["codes"]).astype(str)
    if cand.get("kind", "topk") == "pool_filter":
        keep = np.flatnonzero(elig & ~filter_excluded(base, t, cand))
        keep = keep[np.argsort(codes[keep], kind="stable")]
        return ([{"code": codes[j], "rank": i + 1} for i, j in enumerate(keep)],
                int(elig.sum()))
    feats = _features_of(cand)
    sc = candidate_score(base, t, feats, elig)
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


def _rates(fees, d_in, d_out):
    return _fee_rates(d_in, d_out) if fees else (0.0, 0.0)


def slot_path(base, j, t, H, t_end, fees=True):
    """一个名额：t 日决策、t+1 开盘买、t+1+H 开盘卖（停牌顺延）。数据只用到 t_end。
    fees=False：不扣任何费用（对照池，D-SO2-8 基准约定）。
    返回 dict(filled, flag, exit_t, defer_days, ret, values={d: 收盘净值})，
    净值以 t 日收盘 = 1 计；exit_t=None 表示到 t_end 仍未卖出。"""
    e, x = t + 1, t + 1 + H
    cash = {"filled": False, "exit_t": x, "defer_days": 0, "ret": 0.0, "values": {}}
    if (not base["traded"][e, j]) or base["delist"][e, j]:
        return dict(cash, flag="suspended_or_delisted_t1")
    if base["limit_up_open"][e, j]:
        return dict(cash, flag="limit_up_open_t1")
    p_in = float(base["ohfq"][e, j])
    if not (np.isfinite(p_in) and p_in > 0):
        return dict(cash, flag="no_open_t1")
    fb, _ = _rates(fees, base["dates"][e], base["dates"][e])
    cost = p_in * (1 + fb)
    vals, v = {}, p_in / cost
    for d in range(e, t_end + 1):
        if d > e and base["delist"][d, j]:
            vals[d] = 0.0
            return {"filled": True, "flag": "delisted", "exit_t": d,
                    "defer_days": max(0, d - x), "ret": -1.0, "values": vals}
        if d >= x:
            p_out = float(base["ohfq"][d, j])
            if base["traded"][d, j] and np.isfinite(p_out) and p_out > 0:
                _, fs = _rates(fees, base["dates"][e], base["dates"][d])
                vals[d] = p_out * (1 - fs) / cost
                return {"filled": True, "flag": "ok" if d == x else "exit_deferred",
                        "exit_t": d, "defer_days": d - x, "ret": vals[d] - 1.0,
                        "values": vals}
        c = float(base["chfq"][d, j])
        if np.isfinite(c) and c > 0:
            v = c / cost
        if d - x >= MAX_DEFER_DAYS:
            # R-20261019-07 七：顺延满 20 个交易日仍停牌 → 按最近收盘价结算（扣卖出费），
            # 标记 stale_exit，复牌后不追溯
            _, fs = _rates(fees, base["dates"][e], base["dates"][d])
            vals[d] = v * (1 - fs)
            return {"filled": True, "flag": "stale_exit", "exit_t": d,
                    "defer_days": d - x, "ret": vals[d] - 1.0, "values": vals}
        vals[d] = v
    return {"filled": True, "flag": "open", "exit_t": None,
            "defer_days": max(0, t_end - x + 1), "ret": None, "values": vals}


def cohort_path(base, t, H, codes, K, t_end, fees=True):
    """一个批次（K 个名额等权，未成交/空名额按现金）。返回 dict：
    per_stock、n_filled、fill_rate、done、exit_t、ret（done 时）、daily[(t', 日收益)]。"""
    ci = {str(c): j for j, c in enumerate(np.asarray(base["codes"]).astype(str))}
    slots = []
    for c in codes:
        s = slot_path(base, ci[c], t, H, t_end, fees) if c in ci else \
            {"filled": False, "flag": "code_missing", "exit_t": t + 1 + H,
             "defer_days": 0, "ret": 0.0, "values": {}}
        slots.append(dict(s, code=c))
    x = t + 1 + H
    done = x <= t_end and all(s["exit_t"] is not None for s in slots)
    last = max([x] + [s["exit_t"] for s in slots if s["exit_t"] is not None]) \
        if done else t_end
    daily, prev = [], 1.0
    for d in range(t + 1, min(last, t_end) + 1):
        tot = 0.0
        for s in slots:
            if s["filled"]:
                if d in s["values"]:
                    tot += s["values"][d]
                else:                                   # 已卖出：持有卖出净值（现金）
                    tot += s["values"][max(k for k in s["values"] if k <= d)]
            else:
                tot += 1.0
        cur = (tot + (K - len(slots))) / K
        daily.append((d, cur / prev - 1.0))
        prev = cur
    n_f = sum(s["filled"] for s in slots)
    per = [{"code": s["code"], "filled": s["filled"], "flag": s["flag"],
            "defer_days": s["defer_days"],
            "ret": None if s["ret"] is None else round(float(s["ret"]), 10)} for s in slots]
    return {"per_stock": per, "n_picks": len(slots), "n_filled": n_f,
            "fill_rate": n_f / K, "done": done, "exit_t": last if done else None,
            "ret": (prev - 1.0) if done else None, "value": prev,
            "n_open": sum(s["exit_t"] is None for s in slots), "daily": daily}


def bench_path(base, t, H, t_end):
    """对照：t 日主板股票池等权（K = 池内股票数），停牌/退市规则同候选；不扣费（D-SO2-8）。"""
    codes = [str(c) for c in np.asarray(base["codes"])[eligible_mask(base, t)]]
    if not codes:
        return None
    return cohort_path(base, t, H, codes, len(codes), t_end, fees=False)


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


def _write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _append_jsonl_atomic(path, rows):
    """原内容 + 新行写临时文件再 os.replace（原有字节不变）。"""
    old = b""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            old = f.read()
        if old and not old.endswith(b"\n"):
            old += b"\n"
    new = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    _write_atomic(path, old + new.encode("utf-8"))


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
    """加载窗口（开市日数）：覆盖最长回看与最长持有期（含顺延余量）。"""
    cands = cfg.get("candidates", [])
    if not cands:
        return WINDOW_MIN_DAYS
    lb = 0
    for c in cands:
        for f, _ in _features_of(c):
            lb = max(lb, int(f.lookback))
    hmax = max(int(c["H"]) for c in cands)
    return max(WINDOW_MIN_DAYS, lb + 20, hmax + 30)


def phase_summary(rets, H):
    """R-20261019-07 四：各起始相位（同相位批次首尾相接）的复利结果。"""
    out = {}
    for p in range(H):
        rows = sorted((r for r in rets if r.get("phase") == p), key=lambda r: r["decision_date"])
        cum = float(np.prod([1 + r["ret"] for r in rows])) - 1 if rows else None
        bch = [r for r in rows if r.get("bench_ret") is not None]
        bcum = float(np.prod([1 + r["bench_ret"] for r in bch])) - 1 if bch else None
        out[str(p)] = {"n_cohorts": len(rows), "cum_ret": cum, "cum_bench": bcum,
                       "cum_excess": (cum - bcum) if rows and bch and len(bch) == len(rows)
                       else None}
    return out


# ---------- 每晚入口 ----------

def _step(name, ok, **kw):
    d = {"name": name, "ok": bool(ok)}
    d.update(kw)
    return d


def _r(v):
    return None if v is None else round(float(v), 10)


def _process_candidate(base, cand, sha, decision_date, a_plan, cdir, now_iso):
    """一个候选的结算、逐日组合、相位汇总。返回 (步骤列表, 新结算数)。"""
    dates = list(base["dates"])
    di = {d: i for i, d in enumerate(dates)}
    t_now = di[decision_date]
    cid, H = cand["id"], int(cand["H"])
    K = int(cand["K"]) if cand.get("kind", "topk") == "topk" else None   # pool_filter：每批 K = 名单长度
    cand_sha = _canon_sha(cand)
    picks = _read_jsonl(os.path.join(cdir, "picks.jsonl"))
    rets = _read_jsonl(os.path.join(cdir, "returns.jsonl"))
    done_dates = {r["decision_date"] for r in rets}
    daily_done = {r["date"] for r in _read_jsonl(os.path.join(cdir, "daily.jsonl"))}
    new_rets, by_day, n_pending = [], {}, 0
    for p in picks:
        d = p["decision_date"]
        if d == decision_date:
            continue                                      # 当晚的批次明天才建仓
        if d not in di:
            if d in done_dates:
                continue                                  # 早已结算、已出窗口
            raise ValueError(f"批次 {d} 不在加载窗口（{dates[0]}..{dates[-1]}）")
        t = di[d]
        codes = [x["code"] for x in p["picks"]]
        k_row = int(p.get("K") or len(codes) or 1)
        cp = cohort_path(base, t, H, codes, k_row, t_now)
        bp = bench_path(base, t, H, t_now)
        bd = dict(bp["daily"]) if bp else {}
        b_after = 0.0 if bp and bp["done"] else None      # 对照已全部卖出 → 现金
        for tt, r in cp["daily"]:
            by_day.setdefault(tt, []).append((r, bd.get(tt, b_after)))
        if d in done_dates:
            continue
        if not cp["done"] or (bp is not None and not bp["done"]):
            n_pending += 1                                # 候选或对照仍在顺延（≤20 日）
            continue
        bench_ret = bp["value"] - 1.0 if bp else None
        new_rets.append({
            "decision_date": d, "entry_date": dates[t + 1],
            "exit_date": dates[cp["exit_t"]], "candidate": cid, "K": k_row, "H": H,
            "phase": p.get("phase"), "per_stock": cp["per_stock"],
            "n_picks": cp["n_picks"], "n_filled": cp["n_filled"],
            "fill_rate": _r(cp["fill_rate"]), "ret": _r(cp["ret"]),
            "bench_ret": _r(bench_ret), "bench_n": bp["n_picks"] if bp else 0,
            "bench_fill_rate": _r(bp["fill_rate"]) if bp else None,
            "bench_n_open": bp["n_open"] if bp else 0,
            "excess": _r(cp["ret"] - bench_ret) if bench_ret is not None else None,
            "daily": [[dates[tt], _r(r)] for tt, r in cp["daily"]],
            "config_sha256": sha, "candidate_sha256": cand_sha,
            "price": "adj_hfq", "ts": now_iso})
    if new_rets:
        _append_jsonl_atomic(os.path.join(cdir, "returns.jsonl"), new_rets)
    steps = [_step(f"settle:{cid}", True, n_new=len(new_rets), n_pending=n_pending)]
    # 逐日组合：当日所有在持批次日收益的等权平均（对照同法）
    drows = []
    for tt in sorted(by_day):
        if dates[tt] in daily_done:
            continue
        rs = by_day[tt]
        ret = float(np.mean([r for r, _ in rs]))
        bs = [b for _, b in rs if b is not None]
        bret = float(np.mean(bs)) if len(bs) == len(rs) else None
        drows.append({"date": dates[tt], "candidate": cid, "n_cohorts": len(rs),
                      "ret": _r(ret), "bench_ret": _r(bret),
                      "excess": _r(ret - bret) if bret is not None else None,
                      "config_sha256": sha, "ts": now_iso})
    if drows:
        _append_jsonl_atomic(os.path.join(cdir, "daily.jsonl"), drows)
    steps.append(_step(f"daily:{cid}", True, n_new=len(drows)))
    all_rets = rets + new_rets
    if all_rets:
        _write_atomic(os.path.join(cdir, "phases.json"), json.dumps(
            {"candidate": cid, "H": H, "phases": phase_summary(all_rets, H),
             "config_sha256": sha, "ts": now_iso},
            ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8"))

    # 当日选股
    prev = [r for r in picks if r["decision_date"] == decision_date]
    plist, n_elig = pick(base, t_now, cand)
    if prev:
        same = [x["code"] for x in prev[-1]["picks"]] == [x["code"] for x in plist]
        steps.append(_step(f"pick:{cid}", same, note="already_written",
                           **({} if same else {"error": "当日已有不同名单，未覆盖"})))
        return steps, len(new_rets), 0
    if not picks:
        phase = 0
    else:
        last = picks[-1]
        if last["decision_date"] not in di:
            raise ValueError(f"上一批 {last['decision_date']} 不在窗口，无法定相位")
        phase = (int(last.get("phase", 0)) + t_now - di[last["decision_date"]]) % H
    row = {"decision_date": decision_date, "candidate": cid, "K": K or len(plist), "H": H,
           "phase": phase, "picks": plist, "n_eligible": n_elig, "config_sha256": sha,
           "candidate_sha256": cand_sha, "a1016_plan_hash": a_plan.get("hash"),
           "ts": now_iso}
    _append_jsonl_atomic(os.path.join(cdir, "picks.jsonl"), [row])
    steps.append(_step(f"pick:{cid}", True, n_picks=len(plist), n_eligible=n_elig,
                       phase=phase))
    return steps, len(new_rets), 1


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
    n_settled = n_picked = 0
    for cand in cfg["candidates"]:
        try:
            st, ns, npk = _process_candidate(base, cand, sha, decision_date, a_plan,
                                             os.path.join(out_root, cand["id"]), now_iso)
            steps += st
            n_settled += ns
            n_picked += npk
        except Exception as e:
            steps.append(_step(f"candidate:{cand['id']}", False, error=repr(e)[:200]))
    metrics.update(n_settled=n_settled, n_picked=n_picked)
    return {"steps": steps, "metrics": metrics}
