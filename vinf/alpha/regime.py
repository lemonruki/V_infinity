# -*- coding: utf-8 -*-
"""R3：市场状态分类（只用 base 里的数据；定义事先写定、登记；阈值只在 2020–2021 年设定，2022–2023 年只用来报告）。

指标（第 t 行只用 t 日收盘以前的数据，有按时点重放测试）：
- 等权指数：股票池（evaluate.default_universe）内、前一交易日也在池内的股票，当日后复权收盘收益（chfq）的
  截面均值，累乘成指数；
- 趋势：指数与 60 日均线、20 日均线 5 日前后的比较；
- 涨跌家数：池内上涨家数 ÷（上涨 + 下跌家数），5 日均值；
- 涨停跌停家数：（收盘涨停家数 − 收盘跌停家数）÷ 池内家数，5 日均值（close_lu / close_ld）；
- 成交额分位：池内成交额合计的 5 日均值，在本身过去 250 个交易日（含当天）中的分位；
- 波动率分位：指数日收益 20 日标准差，在本身过去 250 个交易日（含当天）中的分位。

分类（SPEC，事先写定；改任何一项都要换 version，已冻结的阈值随即失效）：
- trend：up = 指数 > MA60 且 MA20 高于 5 日前；down = 指数 < MA60 且 MA20 低于 5 日前；其余 flat；
- breadth：weak / neutral / strong，阈值 = 校准段（2020–2021）涨跌家数指标的 1/3、2/3 分位；
- limit：cold / neutral / hot，阈值 = 校准段涨停跌停指标的 1/3、2/3 分位；
- amount、vol：low（分位 ≤ 0.2）/ mid / high（分位 ≥ 0.8），本身就是相对历史的分位，不需要校准；
- 综合状态 regime：risk_off = 趋势 down 且（涨跌家数 weak 或波动率 high）；risk_on = 趋势 up、涨跌家数不是 weak、
  波动率不是 high；其余 neutral；趋势、涨跌家数、波动率任何一项还在预热（NaN）时为 unknown。
  涨停跌停、成交额只报告，不进综合状态。
- 仓位（接 R2 的 regime_key）：默认 risk_on 1.0、neutral 0.8、risk_off 0.5；R2 网格可以用 regime_map 换映射
  （计入试验次数，D-R3-3）；unknown 恒为 1.0（预热期不调仓位）。

标签序列（D-R3-4 裁定）：实时的市场状态由生产通道计算（生产通道本来就读全部历史，没有预热空窗），用 live_labels()
得到**只含状态标签**的序列（LABEL_COLS，不含任何原始数据或指标值），write_labels() 写成 CSV；周报对前推家族只读
forward_start 及以后的标签（read_labels() 校验列与取值）。研究家族仍然只能在自己的读数区间内从 base 计算，
交给周报之前同样先去掉指标列（labels_only）。

阈值：calibrate() 只把 base 切到 2020-01-01..2021-12-31 再计算（之后的行一概不读），登记一次试验；
freeze() 写进 vinf/alpha/regime_thresholds.json 后冻结（只写一次，带 SPEC 的哈希）。2022–2023 年只用
report() 报告各状态的天数和占比（研究家族不附收益），**不回头改阈值**；只报原始统计量，结论由审查方裁定。
状态不是特征输入，不进 ALLOWED_INPUTS。
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

from .evaluate import default_universe, norm_dates
from .family_registry import read_window

CALIB_FROM, CALIB_TO = "20200101", "20211231"
REPORT_FROM, REPORT_TO = "20220101", "20231229"
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regime_thresholds.json")
MIN_CALIB_DAYS = 200

SPEC = {
    "version": "1",
    "trend": {"ma_long": 60, "ma_short": 20, "slope_lag": 5},
    "breadth": {"smooth": 5, "quantiles": [1 / 3, 2 / 3]},
    "limit": {"smooth": 5, "quantiles": [1 / 3, 2 / 3]},
    "amount": {"smooth": 5, "pctl_window": 250, "min_obs": 120, "cut": [0.2, 0.8]},
    "vol": {"window": 20, "pctl_window": 250, "min_obs": 120, "cut": [0.2, 0.8]},
    "exposure": {"risk_on": 1.0, "neutral": 0.8, "risk_off": 0.5, "unknown": 1.0},
}
COMPONENTS = ("trend", "breadth", "limit", "amount", "vol")
STATES = {"trend": ("down", "flat", "up"), "breadth": ("weak", "neutral", "strong"),
          "limit": ("cold", "neutral", "hot"), "amount": ("low", "mid", "high"),
          "vol": ("low", "mid", "high"), "regime": ("risk_off", "neutral", "risk_on")}
UNKNOWN = "unknown"
IND_OF = {"breadth": "adv_share_5", "limit": "limit_net_5"}          # 需要校准阈值的分项 → 指标列
LABEL_COLS = (*COMPONENTS, "regime")                                # 标签序列只含这些列


def spec_hash(spec=None):
    return hashlib.sha256(json.dumps(spec or SPEC, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ---------------- S10 ----------------

def _check_window(base, family, forward_path=None):
    """family 必填；base 的日期区间必须在该家族可读的窗口内（family_registry.read_window）。"""
    if not family:
        raise ValueError("市场状态需要显式传 family（S10）")
    d = norm_dates(base["dates"])
    lo, _ = read_window(family, d[-1], forward_path)
    if d[0] < lo:
        raise PermissionError(f"base 从 {d[0]} 开始，早于 family={family} 可读的 {lo}")


# ---------------- 指标 ----------------

def _trailing_pctl(x, window, min_obs):
    """x 在本身过去 window 个值（含当天）中的分位（0–1）；只用当天及以前。"""
    return pd.Series(x).rolling(window, min_periods=min_obs).rank(pct=True).to_numpy()


def _smooth(x, w):
    return pd.Series(x).rolling(w, min_periods=w).mean().to_numpy()


def indicators(base, universe=None):
    """逐日指标 DataFrame（index = 日期）。第 t 行只用第 t 行及以前的数据。"""
    T = base["T"]
    U = default_universe(base) if universe is None else np.asarray(universe, bool)
    c = np.asarray(base["chfq"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.full(c.shape, np.nan)
        r[1:] = c[1:] / c[:-1] - 1
    ok = U.copy()
    ok[0] = False
    ok[1:] &= U[:-1]
    ok &= np.isfinite(r)
    n_ok = ok.sum(axis=1)
    rr = np.where(ok, r, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        idx_ret = np.where(n_ok > 0, rr.sum(axis=1) / np.maximum(n_ok, 1), np.nan)
    idx_ret[0] = 0.0
    idx = np.cumprod(1 + np.nan_to_num(idx_ret))
    sp = SPEC["trend"]
    ma_l = pd.Series(idx).rolling(sp["ma_long"], min_periods=sp["ma_long"]).mean().to_numpy()
    ma_s = pd.Series(idx).rolling(sp["ma_short"], min_periods=sp["ma_short"]).mean().to_numpy()
    ma_s_lag = np.full(T, np.nan)
    ma_s_lag[sp["slope_lag"]:] = ma_s[:-sp["slope_lag"]]

    up = (ok & (r > 0)).sum(axis=1)
    dn = (ok & (r < 0)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        adv = np.where(up + dn > 0, up / np.maximum(up + dn, 1), np.nan)
    nU = U.sum(axis=1)
    lu = (U & np.asarray(base["close_lu"], bool)).sum(axis=1)
    ld = (U & np.asarray(base["close_ld"], bool)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lim = np.where(nU > 0, (lu - ld) / np.maximum(nU, 1), np.nan)
    amt = np.where(U, np.nan_to_num(np.asarray(base["amount"], float)), 0.0).sum(axis=1)
    amt = np.where(nU > 0, amt, np.nan)
    pa, pv = SPEC["amount"], SPEC["vol"]
    amt_s = _smooth(amt, pa["smooth"])
    vol = pd.Series(idx_ret).rolling(pv["window"], min_periods=pv["window"]).std(ddof=0).to_numpy(copy=True)
    vol[: pv["window"]] = np.nan                      # 第 0 行的收益是人为的 0，不进波动率
    return pd.DataFrame({
        "idx_ret": idx_ret, "idx": idx, "ma_long": ma_l, "ma_short": ma_s, "ma_short_lag": ma_s_lag,
        "adv_share": adv, "adv_share_5": _smooth(adv, SPEC["breadth"]["smooth"]),
        "n_lu": lu, "n_ld": ld, "n_universe": nU, "limit_net": lim,
        "limit_net_5": _smooth(lim, SPEC["limit"]["smooth"]),
        "amount_total": amt, "amount_s": amt_s,
        "amount_pctl": _trailing_pctl(amt_s, pa["pctl_window"], pa["min_obs"]),
        "vol20": vol, "vol_pctl": _trailing_pctl(vol, pv["pctl_window"], pv["min_obs"]),
    }, index=pd.Index(norm_dates(base["dates"]), name="date"))


# ---------------- 阈值：校准与冻结 ----------------

def _slice(base, lo, hi):
    from .weekly_report import _slice_base
    d = norm_dates(base["dates"])
    rows = [i for i, x in enumerate(d) if lo <= x <= hi]
    if not rows:
        raise ValueError(f"base 里没有 {lo}..{hi} 的交易日")
    return _slice_base(base, rows[0], rows[-1]), rows[0], rows[-1]


def calibrate(base, *, family, universe=None, _trials_path=None):
    """只用 2020-01-01..2021-12-31 的行设定阈值（base 先切到这一段，之后的行一概不读）。登记一次试验。"""
    _check_window(base, family)
    sub, a, b = _slice(base, CALIB_FROM, CALIB_TO)
    U = None if universe is None else np.asarray(universe, bool)[a: b + 1]
    ind = indicators(sub, U)
    th = {}
    for k in ("breadth", "limit"):
        v = ind[IND_OF[k]].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) < MIN_CALIB_DAYS:
            raise ValueError(f"校准段 {k} 只有 {len(v)} 个有效日，不足 {MIN_CALIB_DAYS}")
        th[k] = [float(np.quantile(v, q)) for q in SPEC[k]["quantiles"]]
    d = norm_dates(sub["dates"])
    rec = {"spec_version": SPEC["version"], "spec_hash": spec_hash(), "window": [d[0], d[-1]],
           "family": family, "thresholds": th,
           "n_days": {k: int(np.isfinite(ind[IND_OF[k]].to_numpy(float)).sum()) for k in ("breadth", "limit")}}
    from . import trials
    trials.register("regime_calibrate", family, f"regime_v{SPEC['version']}",
                    {"spec_hash": rec["spec_hash"]}, d[0], d[-1], {"thresholds": th},
                    _fallback_path=_trials_path)
    return rec


def freeze(rec, path=None):
    """把校准结果写进登记表并冻结。已冻结且内容相同时什么也不做；内容不同直接报错（改动要用户签发）。"""
    from vinf.timeutil import now_cn
    path = path or DEFAULT_PATH
    cur = load_thresholds(path, check_spec=False)
    keep = ("spec_version", "spec_hash", "window", "family", "thresholds")
    if cur:
        if {k: cur.get(k) for k in keep} != {k: rec.get(k) for k in keep}:
            raise PermissionError(f"{os.path.basename(path)} 已冻结（{cur.get('window')}），不能改写")
        return cur
    out = dict(rec, frozen_at=now_cn().strftime("%F %T"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out


def load_thresholds(path=None, *, check_spec=True):
    """冻结的阈值记录；没有冻结时返回 None。SPEC 改过（哈希不符）直接报错，不能拿旧阈值配新定义。"""
    path = path or DEFAULT_PATH
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    if not rec:
        return None
    if check_spec and rec.get("spec_hash") != spec_hash():
        raise ValueError(f"regime_thresholds.json 的 spec_hash {rec.get('spec_hash')} 与当前 SPEC "
                         f"{spec_hash()} 不符：定义改过，需要重新校准并由用户签发")
    if rec.get("window", [None, "99999999"])[1] > CALIB_TO:
        raise ValueError(f"冻结阈值的校准段 {rec.get('window')} 越过 {CALIB_TO}")
    return rec


# ---------------- 分类 ----------------

def _cut3(x, lo, hi, names, inclusive=False):
    out = np.full(len(x), UNKNOWN, dtype=object)
    f = np.isfinite(x)
    with np.errstate(invalid="ignore"):
        low = (x <= lo) if inclusive else (x < lo)
        high = (x >= hi) if inclusive else (x > hi)
    out[f] = names[1]
    out[f & low] = names[0]
    out[f & high] = names[2]
    return out


def classify(ind, thresholds):
    """指标 → 各分项状态与综合状态（DataFrame，与 ind 同 index）。thresholds：冻结记录或其 "thresholds" 字段。"""
    th = thresholds.get("thresholds", thresholds)
    out = pd.DataFrame(index=ind.index)
    idx, ml, ms, msl = (ind[k].to_numpy(float) for k in ("idx", "ma_long", "ma_short", "ma_short_lag"))
    tr = np.full(len(ind), UNKNOWN, dtype=object)
    f = np.isfinite(ml) & np.isfinite(msl)
    tr[f] = "flat"
    with np.errstate(invalid="ignore"):
        tr[f & (idx > ml) & (ms > msl)] = "up"
        tr[f & (idx < ml) & (ms < msl)] = "down"
    out["trend"] = tr
    out["breadth"] = _cut3(ind["adv_share_5"].to_numpy(float), *th["breadth"], STATES["breadth"])
    out["limit"] = _cut3(ind["limit_net_5"].to_numpy(float), *th["limit"], STATES["limit"])
    out["amount"] = _cut3(ind["amount_pctl"].to_numpy(float), *SPEC["amount"]["cut"], STATES["amount"], True)
    out["vol"] = _cut3(ind["vol_pctl"].to_numpy(float), *SPEC["vol"]["cut"], STATES["vol"], True)
    t, b, v = (out[k].to_numpy(object) for k in ("trend", "breadth", "vol"))
    reg = np.full(len(ind), "neutral", dtype=object)
    reg[(t == "down") & ((b == "weak") | (v == "high"))] = "risk_off"
    reg[(t == "up") & (b != "weak") & (v != "high")] = "risk_on"
    reg[(t == UNKNOWN) | (b == UNKNOWN) | (v == UNKNOWN)] = UNKNOWN
    out["regime"] = reg
    return out


def regime_labels(base, *, family, thresholds=None, universe=None, path=None, _forward_path=None):
    """base → 指标与状态（一张 DataFrame，index = 日期）。thresholds 不给就读冻结的登记表，没有冻结则报错。"""
    _check_window(base, family, _forward_path)
    if thresholds is None:
        thresholds = load_thresholds(path)
        if thresholds is None:
            raise ValueError("市场状态阈值尚未冻结：先由 Zcode 在本机用 2020–2021 年数据运行 "
                             "scripts/regime_calibrate.py（见 docs/OPEN_DECISIONS.md R3）")
    ind = indicators(base, universe)
    return ind.join(classify(ind, thresholds))


def exposure(labels, mapping=None):
    """综合状态 → 目标仓位比例（长度 T，接 PortfolioConfig.regime_key）。"""
    m = mapping or SPEC["exposure"]
    return np.array([float(m[x]) for x in labels["regime"].to_numpy(object)])


# ---------------- 报告（2022–2023 只报告） ----------------

def report(labels, *, family, thresholds=None, with_returns=False):
    """各时段（校准段 2020–2021、报告段 2022–2023）各分项和综合状态的天数、占比与切换次数；thresholds 给了就一并
    列出 5 个指标的阈值。with_returns=True 时另附各状态的次日等权指数收益（t 日收盘状态 → t+1 日收盘收益，只取不晚于
    REPORT_TO 的日子）。默认不附：研究家族只拿标签，不拿阈值的回测表现（SO-20261012-01）。描述性统计，不改阈值。"""
    if not family:
        raise ValueError("report 需要显式传 family（S10）")
    d = labels.index.to_numpy(object)
    nxt = np.full(len(d), np.nan)
    if with_returns:
        nxt[:-1] = labels["idx_ret"].to_numpy(float)[1:]
        nd = np.full(len(d), "99999999", dtype=object)
        nd[:-1] = d[1:]
        nxt[nd > REPORT_TO] = np.nan
    out = {"family": family, "spec_version": SPEC["version"], "spec_hash": spec_hash(), "periods": {},
           "with_returns": bool(with_returns)}
    if thresholds is not None:
        th = thresholds.get("thresholds", thresholds)
        sp = SPEC["trend"]
        out["thresholds"] = {
            "trend": f"up：指数 > MA{sp['ma_long']} 且 MA{sp['ma_short']} 高于 {sp['slope_lag']} 日前；"
                     f"down：指数 < MA{sp['ma_long']} 且 MA{sp['ma_short']} 低于 {sp['slope_lag']} 日前（规则，无数值阈值）",
            "breadth": {"weak_below": th["breadth"][0], "strong_above": th["breadth"][1],
                        "source": f"校准段 {CALIB_FROM}..{CALIB_TO} 的 1/3、2/3 分位"},
            "limit": {"cold_below": th["limit"][0], "hot_above": th["limit"][1],
                      "source": f"校准段 {CALIB_FROM}..{CALIB_TO} 的 1/3、2/3 分位"},
            "amount": {"low_at_or_below": SPEC["amount"]["cut"][0], "high_at_or_above": SPEC["amount"]["cut"][1],
                       "source": f"过去 {SPEC['amount']['pctl_window']} 日分位（事先写定，不校准）"},
            "vol": {"low_at_or_below": SPEC["vol"]["cut"][0], "high_at_or_above": SPEC["vol"]["cut"][1],
                    "source": f"过去 {SPEC['vol']['pctl_window']} 日分位（事先写定，不校准）"}}
    for name, lo, hi in (("calibration", CALIB_FROM, CALIB_TO), ("report", REPORT_FROM, REPORT_TO)):
        m = (d >= lo) & (d <= hi)
        per = {"window": [lo, hi], "n_days": int(m.sum()), "components": {}, "switches_by": {}}
        for k in (*COMPONENTS, "regime"):
            s = labels[k].to_numpy(object)
            rows = {}
            for st in (*STATES[k], UNKNOWN):
                mm = m & (s == st)
                rows[st] = {"days": int(mm.sum()), "share": float(mm.sum() / m.sum()) if m.sum() else np.nan}
                if with_returns:
                    r = nxt[mm]
                    r = r[np.isfinite(r)]
                    rows[st].update({"next_ret_mean": float(r.mean()) if len(r) else np.nan, "n_ret": int(len(r))})
            per["components"][k] = rows
            sk = s[m]
            per["switches_by"][k] = int((sk[1:] != sk[:-1]).sum()) if len(sk) > 1 else 0
        per["switches"] = per["switches_by"]["regime"]
        out["periods"][name] = per
    return out


def to_markdown(rep):
    def f(v, n=5):
        return "—" if v is None or not np.isfinite(v) else f"{v:.{n}f}"
    wr = rep.get("with_returns", True)
    L = [f"# 市场状态报告（定义 v{rep['spec_version']}，spec_hash={rep['spec_hash']}，family={rep['family']}）", "",
         "- 阈值只用 2020–2021 年设定；2022–2023 年只报告，不回头改阈值",
         "- 描述性统计，只报原始数字，结论由审查方裁定" + ("；次日收益 = t 日收盘状态之后 t+1 日的等权指数收益" if wr else
                                       "；不附各状态的收益（研究家族只拿标签）"), ""]
    if rep.get("thresholds"):
        t = rep["thresholds"]
        L += ["## 5 个指标的阈值", "", "| 指标 | 阈值 | 来源 |", "|---|---|---|",
              f"| 趋势 trend | {t['trend']} | 事先写定的规则 |",
              f"| 涨跌家数 breadth（上涨占比 5 日均值） | weak < {f(t['breadth']['weak_below'], 4)}，"
              f"strong > {f(t['breadth']['strong_above'], 4)} | {t['breadth']['source']} |",
              f"| 涨停跌停 limit（(涨停 − 跌停) ÷ 池内家数，5 日均值） | cold < {f(t['limit']['cold_below'], 5)}，"
              f"hot > {f(t['limit']['hot_above'], 5)} | {t['limit']['source']} |",
              f"| 成交额 amount（分位） | low ≤ {t['amount']['low_at_or_below']}，high ≥ {t['amount']['high_at_or_above']} "
              f"| {t['amount']['source']} |",
              f"| 波动率 vol（分位） | low ≤ {t['vol']['low_at_or_below']}，high ≥ {t['vol']['high_at_or_above']} "
              f"| {t['vol']['source']} |", ""]
    for name, per in rep["periods"].items():
        title = "校准段" if name == "calibration" else "报告段"
        sw = per.get("switches_by", {})
        L += [f"## {title} {per['window'][0]}..{per['window'][1]}（{per['n_days']} 个交易日，"
              f"综合状态切换 {per['switches']} 次）", ""]
        if sw:
            L += ["切换次数：" + "；".join(f"{k} {v}" for k, v in sw.items()), ""]
        for k, rows in per["components"].items():
            head = "| 状态 | 天数 | 占比 |" + (" 次日收益均值 |" if wr else "")
            L += [f"### {k}", "", head, "|---|---|---|" + ("---|" if wr else "")]
            for st, r in rows.items():
                if not r["days"]:
                    continue
                share = r.get("share")
                line = f"| {st} | {r['days']} | {'—' if share is None or not np.isfinite(share) else f'{share:.1%}'} |"
                if wr:
                    line += f" {f(r.get('next_ret_mean'))} |"
                L.append(line)
            L.append("")
    return "\n".join(L) + "\n"


# ---------------- 标签序列（只含状态，不含原始数据） ----------------

def labels_only(labels):
    """只保留状态标签列（LABEL_COLS），index = 日期。"""
    return labels.loc[:, list(LABEL_COLS)].copy()


def live_labels(base, *, family, thresholds=None, path=None, _forward_path=None):
    """生产通道用（D-R3-4）：在全部历史上计算状态，只返回标签列。family 必须是已登记 forward_start 的前推家族；
    研究家族不能走这条路（仍受读数区间约束，见 regime_labels）。"""
    from .family_registry import forward_start
    if not family:
        raise ValueError("live_labels 需要显式传 family（S10）")
    if not forward_start(family, _forward_path):
        raise PermissionError(f"family={family} 没有登记 forward_start：实时标签只由生产通道为前推家族计算；"
                              "研究家族请用 regime_labels（只能读自己的读数区间）")
    if thresholds is None:
        thresholds = load_thresholds(path)
        if thresholds is None:
            raise ValueError("市场状态阈值尚未冻结")
    ind = indicators(base)
    return labels_only(ind.join(classify(ind, thresholds)))


def write_labels(labels, path):
    """标签序列 → CSV（date + LABEL_COLS + spec_hash 列）。"""
    out = labels_only(labels)
    out["spec_hash"] = spec_hash()
    out.to_csv(path, index_label="date", encoding="utf-8")
    return path


def read_labels(src):
    """读标签序列（CSV 路径或 DataFrame），校验：列只能是 LABEL_COLS（加 spec_hash）、取值合法、SPEC 哈希一致。"""
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        df = pd.read_csv(src, dtype=str, encoding="utf-8").set_index("date")
    df.index = pd.Index([str(x) for x in df.index], name="date")
    extra = set(df.columns) - set(LABEL_COLS) - {"spec_hash"}
    if extra:
        raise ValueError(f"标签序列含状态以外的列 {sorted(extra)}：周报只接收状态标签，不接收原始数据或指标")
    miss = set(LABEL_COLS) - set(df.columns)
    if miss:
        raise ValueError(f"标签序列缺列 {sorted(miss)}")
    if "spec_hash" in df.columns:
        h = set(df.pop("spec_hash").astype(str))
        if h != {spec_hash()}:
            raise ValueError(f"标签序列的 spec_hash {sorted(h)} 与当前定义 {spec_hash()} 不符")
    for k in LABEL_COLS:
        bad = set(df[k].astype(str)) - {*STATES[k], UNKNOWN}
        if bad:
            raise ValueError(f"标签列 {k} 含非法取值 {sorted(bad)}")
    return df.loc[:, list(LABEL_COLS)].sort_index()


def weekly_section(labels, asof_row, lookback=20):
    """周报用：截止日的各分项状态、综合状态和对应仓位，近 lookback 个交易日综合状态的天数。只读标签列。"""
    if set(labels.columns) != set(LABEL_COLS):
        raise ValueError(f"weekly_section 只接收标签列 {LABEL_COLS}，收到 {list(labels.columns)}")
    row = labels.iloc[asof_row]
    tail = labels["regime"].iloc[max(0, asof_row - lookback + 1): asof_row + 1]
    return {"date": labels.index[asof_row],
            "states": {k: str(row[k]) for k in LABEL_COLS},
            "recent": {str(k): int(v) for k, v in tail.value_counts().items()},
            "n_recent": int(len(tail)),
            "exposure": float(SPEC["exposure"][str(row["regime"])])}
