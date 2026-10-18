# -*- coding: utf-8 -*-
"""L3 研究协议（SYSTEM_SPEC_V1 §3.1/3.2 + REVIEW_037 裁定写死，2026-10-06）。

- **样本外封存**：2026-01-01 起的数据在研究阶段封存——L3 评估读取该区间必须显式
  `unseal=True` 并自动记日志。**豁免清单（R037 #11）**：影子运行、L1 QA、
  DATA_CONTRACT 体检、黄金测试、生产信号、冻结模拟；**影子与模拟的结果不得用于调参**
  （登记表 source 字段区分，experiment_count 默认只计 research）。
- **试验登记**：每次评估追加 out/research/experiments.jsonl；报告给出"试了多少次"。
- **按市场状态分组报告**：regime_grouped_summary。
- **D1 晋级标准（REVIEW_037 §三写死；修改须经审查方）**：见 PROMOTION_* 常量与
  promotion_check_factor / promotion_check_strategy。
"""
import hashlib
import json
import os
import time
import traceback

RESEARCH_DIR = r"D:\stockdb\vinf_factors\out\research"
SEAL_FROM = "20260101"
# A8（REVIEW_073）：2016-2019 为第二个封存段（A10 一次性检验用）
SEAL2_FROM = "20160101"
SEAL2_TO = "20191231"
# S10（REVIEW_098 / QUEUE_V3 Q8）：2024-2025 为 holdout 段——
# 新研究（family="research_v2"）默认只读到 20231229；
# 要读 2024-2025 须登记 study 前缀 "holdout_2425_"
SEAL3_TO = "20231229"
# 2026 年一次性检验（审查方 10-18 12:55 裁定方向；用户 10-18 13:00 签发 AUTH:Y2026-ONESHOT）：独立用途 oneshot_2026，
# 只能读这一段；机制与 holdout_2425 相同（注册表条目、max_uses、用一次计一次、写回失败就拒绝）
ONESHOT_PURPOSE = "oneshot_2026"
ONESHOT_FROM, ONESHOT_TO = "20260102", "20261016"

# REVIEW_101 一：生产调用者判定——按调用栈绝对路径，不按参数
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))   # vinf_factors 根目录
_PROD_PATHS = {
    os.path.normpath(os.path.join(_PKG_ROOT, "vinf", "bt", "planfill.py")),
    os.path.normpath(os.path.join(_PKG_ROOT, "vinf", "ops", "jobs.py")),
    os.path.normpath(os.path.join(_PKG_ROOT, "vinf", "factors", "rebuild.py")),
}


def is_production_caller():
    """判定当前调用链是否来自生产模块（按绝对路径精确比对，不按参数）。"""
    import inspect
    for f in inspect.stack()[1:14]:
        fp = os.path.normpath(os.path.abspath(f.filename or ""))
        if fp in _PROD_PATHS:
            return True
    return False


def check_oneshot_2026_access(family, start, end):
    """2026 年一次性检验的读取守卫（purpose = oneshot_2026）。

    - 读取区间必须落在 [ONESHOT_FROM, ONESHOT_TO] 之内（不读窗口前，也不读 2026-10-16 以后）；
    - 注册表里要有 study = family、purpose = oneshot_2026、status = open 的条目，且 approved_by 不为空；
    - max_uses 用尽 → 拒绝；每次放行 used + 1，先写回注册表（失败即拒绝，见 _save_registry_entry）再放行。
    未登记、已用尽、区间越界 → ResearchSealedError。A1016 的生产读取路径不经过这里。"""
    if not family or not isinstance(family, str):
        raise ResearchSealedError("oneshot_2026 读取需要显式传 family")
    s, e = str(start), str(end)
    for x in (s, e):
        if not (len(x) == 8 and x.isdigit()):
            raise ResearchSealedError(f"oneshot_2026 读取日期非法：{x!r}")
    if s < ONESHOT_FROM or e > ONESHOT_TO or s > e:
        raise ResearchSealedError(f"oneshot_2026 只能读 {ONESHOT_FROM}..{ONESHOT_TO}（请求 {s}..{e}）")
    reg = _load_registry()
    for ent in reg.get("entries", []):
        if (ent.get("study") == family and ent.get("purpose") == ONESHOT_PURPOSE
                and ent.get("status") == "open"):
            ab = ent.get("approved_by")
            if not isinstance(ab, str) or not ab.strip():
                raise ResearchSealedError(f"oneshot_2026 条目 {family} 没有 approved_by：拒绝")
            mu = int(ent.get("max_uses", 1))
            used = int(ent.get("used", 0))
            if used >= mu:
                raise ResearchSealedError(f"oneshot_2026 条目 {family} 已用尽（{used}/{mu}）")
            ent["used"] = used + 1
            _save_registry_entry(reg, ent)
            return True
    raise ResearchSealedError(
        f"family='{family}' 读 2026 年一次性检验数据须在 unseal_registry 登记 purpose='{ONESHOT_PURPOSE}'")


def check_holdout_access(family):
    """R5（REVIEW_101 一.2）：非 A1016 家族读 2024+ 须登记 holdout 条目。

    直接查注册表（不委托 guard_range——它只管 2016-2019 和 2026+ 段，
    不管 S10 holdout）。max_uses=1，用完即闭。
    未登记或已用尽 → ResearchSealedError。"""
    reg = _load_registry()
    for e in reg.get("entries", []):
        if (e.get("study") == family
                and e.get("purpose") == "holdout_2425"
                and e.get("status") == "open"):
            mu = e.get("max_uses", 1)
            used = e.get("used", 0)
            if used >= mu:
                raise ResearchSealedError(
                    f"holdout_2425 条目 {family} 已用尽（{used}/{mu}）")
            e["used"] = used + 1
            _save_registry_entry(reg, e)
            return True
    raise ResearchSealedError(
        f"family='{family}' 读 2024+ 须在 unseal_registry 登记 "
        f"purpose='holdout_2425'（S10 R5）")
EXPERIMENTS_P = os.path.join(RESEARCH_DIR, "experiments.jsonl")
UNSEAL_LOG_P = os.path.join(RESEARCH_DIR, "unseal_log.jsonl")

# ---- D1 晋级标准（REVIEW_037 §三，写死；修改须经审查方） ----
PROMOTION_FACTOR_IS_T = 2.5      # 样本内 RankIC 的 Newey-West t ≥ 2.5（多重检验下提高）
PROMOTION_FACTOR_OOS_T = 1.5     # 样本外同号且 t ≥ 1.5（样本外约 9 个月）
PROMOTION_STRATEGY = {
    "is_net_ann > 0": True, "oos_net_ann > 0": True,
    "sharpe_min": 0.5,            # IS 与 OOS 夏普均 ≥ 0.5
    "oos_net_ann_min": 0.05,      # 样本外净年化 ≥ 5%
    "beat_equal_weight_benchmark": True,   # 扣费后跑赢全市场等权
    "oos_trades_min": 100,
    "top3_profit_share_max": 0.5,  # 前 3 大盈利笔 ≤ 总盈利 50%
    "positive_after_trim_5pct": True,  # 剔除盈利最大 5% 笔数后仍为正
    "regime_ann_min": -0.10,      # 五状态各状态年化 ≥ −10%
    "turnover_ann_max": 300,
    "min_amount_yi": 0.3,         # 候选股日均成交额 ≥ 3000 万
    "amount_share_max": 0.01,
    "bh_q_max": 0.1,              # BH 校正 q < 0.1
}   # 注：单日组合亏损>10% 门槛已按 R037 删除（与单股重仓冲突）→ 照常报告


class ResearchSealedError(Exception):
    """读取封存样本外区间且未显式解封。"""


def promotion_check_factor(is_t, oos_t, oos_sign_same):
    """因子层晋级（D1）：返回 (ok, 原因列表)。"""
    why = []
    if not (is_t >= PROMOTION_FACTOR_IS_T):
        why.append(f"样本内 NW t={is_t:.2f} < {PROMOTION_FACTOR_IS_T}")
    if not oos_sign_same or not (oos_t >= PROMOTION_FACTOR_OOS_T):
        why.append(f"样本外需同号且 t≥{PROMOTION_FACTOR_OOS_T}（实测 sign_same={oos_sign_same}, t={oos_t:.2f}）")
    return (not why), why


def promotion_check_strategy(m):
    """策略层晋级（D1，REVIEW_037 §三）：m=dict 含各指标。返回 (ok, 原因列表)。
    单日最大亏损不作门槛（照常报告：m['worst_day'] 仅供输出）。"""
    why = []
    if not (m.get("is_net_ann", -1) > 0):
        why.append("样本内净年化 ≤0")
    if not (m.get("oos_net_ann", -1) > 0):
        why.append("样本外净年化 ≤0")
    if min(m.get("is_sharpe", 0), m.get("oos_sharpe", 0)) < PROMOTION_STRATEGY["sharpe_min"]:
        why.append("夏普不足 0.5")
    if m.get("oos_net_ann", 0) < PROMOTION_STRATEGY["oos_net_ann_min"]:
        why.append("样本外净年化 <5%")
    if m.get("beat_equal_weight", False) is not True:
        why.append("未跑赢全市场等权基准")
    if m.get("oos_trades", 0) < PROMOTION_STRATEGY["oos_trades_min"]:
        why.append("样本外笔数 <100")
    if m.get("top3_profit_share", 1) > PROMOTION_STRATEGY["top3_profit_share_max"]:
        why.append("前 3 大盈利占比 >50%")
    if m.get("net_after_trim_5pct", -1) <= 0:
        why.append("剔除最大 5% 盈利笔后不为正")
    if min(m.get("regime_ann", {}).values(), default=-1) < PROMOTION_STRATEGY["regime_ann_min"]:
        why.append("存在市场状态年化 <−10%")
    if m.get("turnover_ann", 1e9) > PROMOTION_STRATEGY["turnover_ann_max"]:
        why.append("年换手 >300")
    if m.get("bh_q", 1) >= PROMOTION_STRATEGY["bh_q_max"]:
        why.append("BH q ≥ 0.1")
    return (not why), why


UNSEAL_REGISTRY = os.path.join(RESEARCH_DIR, "unseal_registry.json")
# 豁免清单（R4：这些用途可以不经过注册表）
UNSEAL_EXEMPT = {"A10_truncation_test", "data_quality_check", "backfill_1619_onetime"}


_SHAPE = "_shape"            # 内部标记：文件原来的顶层格式（dict / list / invalid），只在内存里，不写回文件
_OTHER = "_other_items"      # 内部：列表格式里不是 dict 的元素（不参与任何授权），写回时原样保留


def normalize_registry(raw):
    """注册表的两种顶层格式统一成 {"entries": [条目 dict, ...]}（SO-20261018-01 补充二，审查方 10-18 07:15）：
    - {"entries": [...], ...}：规范格式，其余顶层键原样保留；
    - [...]：本机现有的 unseal_registry.json 是顶层列表，按条目列表读入。
    条目只认 dict；其它元素不授予任何权限（失败即关闭），写回时原样保留。认不出的顶层（数字、字符串、没有 entries 的 dict
    里 entries 不是列表等）→ 没有任何条目（失败即关闭），并且不会被写回覆盖。"""
    if isinstance(raw, list):
        items = raw
        reg = {_SHAPE: "list"}
    elif isinstance(raw, dict) and isinstance(raw.get("entries", []), list):
        items = raw.get("entries", [])
        reg = {k: v for k, v in raw.items() if k != "entries"}
        reg[_SHAPE] = "dict"
    else:
        return {"entries": [], _SHAPE: "invalid"}
    reg["entries"] = [e for e in items if isinstance(e, dict)]
    other = [e for e in items if not isinstance(e, dict)]
    if other:
        reg[_OTHER] = other
    return reg


def registry_for_file(reg):
    """规范化的注册表 → 按原来的顶层格式写回文件的对象（内部标记去掉）；原格式认不出时返回 None（不写回）。"""
    shape = reg.get(_SHAPE, "dict")
    entries = list(reg.get("entries", [])) + list(reg.get(_OTHER, []))
    if shape == "invalid":
        return None
    if shape == "list":
        return entries
    out = {k: v for k, v in reg.items() if k not in (_SHAPE, _OTHER, "entries")}
    out["entries"] = entries
    return out


def _load_registry():
    """读注册表并规范化成 {"entries": [...]}（文件可以是规范的字典格式，也可以是顶层列表）。"""
    try:
        with open(UNSEAL_REGISTRY, encoding="utf-8") as _fh:
            raw = json.load(_fh)
    except FileNotFoundError:
        return {"entries": []}
    except json.JSONDecodeError:
        return {"entries": [], _SHAPE: "invalid"}     # 解析不了：没有任何条目，也不会被写回覆盖
    return normalize_registry(raw)


def _detect_caller():
    """确定守卫的实际调用方文件路径（跳过 protocol.py 与 research_engine.py
    这两层守卫/加载器，取第一个业务帧）。独立成函数便于测试打桩。"""
    import inspect as _inspect
    for frame_info in _inspect.stack():
        mod = frame_info.filename.replace("\\", "/")
        if "/protocol.py" in mod or "/research_engine.py" in mod:
            continue
        return mod
    return "unknown"


def _check_unseal_registry(study, purpose, requested_start="", requested_end=""):
    """R4 + REVIEW_090 二：解封校验（AND 匹配 + range + status + 模块白名单）。

    匹配规则：
    - study **AND** purpose 必须同时匹配（不再是 OR）
    - 请求的封存子区间必须在条目的 range 内
    - 条目 status 必须为 "open"
    - max_uses > 0 时递减；递减到 0 时自动关闭
    - 豁免项（UNSEAL_EXEMPT）只允许数据层模块使用（按调用栈校验）
    """
    caller = _detect_caller()

    # 豁免项：只允许数据层模块使用
    # REVIEW_099 二.1：改用解析后的绝对路径精确比对
    if purpose in UNSEAL_EXEMPT:
        _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))   # vinf_factors 根
        _DATA_MODS = {
            os.path.normpath(os.path.join(_ROOT, "scripts", "backfill_batch2.py")),
            os.path.normpath(os.path.join(_ROOT, "scripts", "backfill_1619.py")),
            os.path.normpath(os.path.join(_ROOT, "scripts", "backfill_001914.py")),
            os.path.normpath(os.path.join(_ROOT, "scripts", "prep_daily.py")),
        }
        caller_abs = os.path.normpath(os.path.abspath(caller))
        if caller_abs in _DATA_MODS:
            return True
        return False  # 非数据层脚本不允许用豁免名

    reg = _load_registry()
    for entry in reg.get("entries", []):
        if entry.get("study") != study or entry.get("purpose") != purpose:
            continue  # AND 匹配：两者必须同时相等
        # status 检查
        if entry.get("status", "open") != "open":
            continue  # 已关闭
        # range 检查
        e_range = entry.get("range", ["00000000", "99999999"])
        if requested_start and requested_start < e_range[0]:
            continue  # 起点超出范围
        if requested_end and requested_end > e_range[-1]:
            continue  # 终点超出范围
        # 模块白名单（REVIEW_099 二.1：解析后的绝对路径精确比对）
        # 条目里的模块名（vinf.bt.planfill）→ 转成绝对路径（<root>/vinf/bt/planfill.py）
        allowed = entry.get("allowed_modules", [])
        if allowed:
            _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            caller_abs = os.path.normpath(os.path.abspath(caller))
            ok_mod = False
            for m in allowed:
                # 模块名 → 文件路径：vinf.bt.planfill → vinf/bt/planfill.py
                # scripts.score_path_check → scripts/score_path_check.py
                rel = m.replace(".", "/") + ".py"
                expected = os.path.normpath(os.path.join(_ROOT, rel))
                if caller_abs == expected:
                    ok_mod = True
                    break
            if not ok_mod:
                continue  # 调用方模块不在白名单
        # max_uses 检查（-1 = 不限次）
        mu = entry.get("max_uses", -1)
        if mu > 0:
            used = entry.get("used", 0)
            if used >= mu:
                # 自动关闭
                entry["status"] = "closed"
                _save_registry_entry(reg, entry)
                continue
            # 递减使用次数
            entry["used"] = used + 1
            _save_registry_entry(reg, entry)
        return True
    return False


def _save_registry_entry(reg, modified_entry):
    """保存修改后的注册表条目（usage count / status 变更）。

    失败即拒绝（审查方 10-18 12:10，SO-20261018-01 补充三第 2 条）：守卫在交出数据之前调用本函数，
    使用次数写回注册表并读回确认之后才返回；写不回去（文件被占用、没有权限、原文件格式认不出、读回对不上）
    → ResearchSealedError，守卫不放行、不交出数据。以前这里吞掉一切异常，写回失败时守卫照样放行，
    一次性的授权可能被用不止一次。写入先写临时文件再 os.replace，不会留下写了一半的注册表。"""
    for i, e in enumerate(reg.get("entries", [])):
        if (e.get("study") == modified_entry.get("study")
                and e.get("purpose") == modified_entry.get("purpose")):
            reg["entries"][i] = modified_entry
            break
    out = registry_for_file(reg)                     # 按文件原来的顶层格式写回（列表还是列表）
    if out is None:
        raise ResearchSealedError("注册表格式认不出：不覆盖原文件，使用次数记不下来，拒绝访问")
    tmp = UNSEAL_REGISTRY + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as _fh:
            json.dump(out, _fh, ensure_ascii=False, indent=1)
            _fh.flush()
            os.fsync(_fh.fileno())
        os.replace(tmp, UNSEAL_REGISTRY)
    except Exception as ex:  # noqa: BLE001  任何写回失败都拒绝访问
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise ResearchSealedError(f"注册表写回失败（{type(ex).__name__}: {ex}）：使用次数记不下来，拒绝访问") from ex
    back = [e for e in _load_registry().get("entries", [])
            if e.get("study") == modified_entry.get("study") and e.get("purpose") == modified_entry.get("purpose")]
    if not back or back[0].get("used") != modified_entry.get("used") or back[0].get("status") != modified_entry.get("status"):
        raise ResearchSealedError("注册表写回后读回的使用次数对不上：拒绝访问")


def guard_range(start, end, *, unseal=False, purpose="", study=""):
    """封存守卫：区间与 [SEAL_FROM, ∞) 或 [SEAL2_FROM, SEAL2_TO] 相交时
    必须 unseal=True（并记日志）。start/end 为 YYYYMMDD 字符串。返回 (start, end)。
    REVIEW_092 §4.1：空/非 8 位数字的日期一律报错（失败即关闭）——旧版空串
    早退曾被 load_base(start="") 用来绕过守卫读出 2016-2019。"""
    for x, nm in ((start, "start"), (end, "end")):
        s = str(x or "") if x is not None else ""
        if not (isinstance(x, str) and len(x) == 8 and x.isdigit()):
            raise ResearchSealedError(
                f"guard_range {nm}={x!r} 非法（须为 YYYYMMDD 8 位**字符串**——"
                f"整数/空/带连字符一律拒绝，REVIEW_092 §4.1 防绕过）")
    s, e = start, end

    # 完全在两个封存段之前或之后 → 直接通过
    # 修复（ai_review 20261010）：空档早退必须要求**终点**也在 2026 前，
    # 否则 [2020,2026+] 区间会静默绕过封存（between 漏洞）。
    before_both = e < SEAL2_FROM
    between = SEAL2_TO < s < SEAL_FROM and e < SEAL_FROM
    if before_both or between:
        return start, end

    # 检查是否触碰任一封存段
    touches_2026 = e >= SEAL_FROM
    touches_1619 = s <= SEAL2_TO and e >= SEAL2_FROM

    if (touches_2026 or touches_1619) and not unseal:
        segs = []
        if touches_1619:
            segs.append(f"2016-2019 [{SEAL2_FROM},{SEAL2_TO}]")
        if touches_2026:
            segs.append(f"2026+ [{SEAL_FROM},∞)")
        raise ResearchSealedError(
            f"区间 [{s},{e}] 与封存段 {'、'.join(segs)} 相交；"
            f"需在 unseal_registry.json 登记后 unseal=True（A8/R4）。")

    # R4：unseal=True 还必须在注册表中有对应条目（豁免项除外）
    if (touches_2026 or touches_1619) and unseal:
        # REVIEW_090 二：range 校验只针对「实际触碰的封存子区间」——
        # 请求窗口本身可以横跨未封存段（如生产通道读 [20200102, 决策日]，
        # 其中只有 2026+ 段是封存的）。若拿整个请求窗口去比条目 range，
        # 会把合法的生产读取误拦。
        seg_lo, seg_hi = [], []
        if touches_1619:
            seg_lo.append(SEAL2_FROM if s < SEAL2_FROM else s)
            seg_hi.append(SEAL2_TO if e > SEAL2_TO else e)
        if touches_2026:
            seg_lo.append(SEAL_FROM if s < SEAL_FROM else s)
            seg_hi.append(e)
        if not _check_unseal_registry(study, purpose,
                                      requested_start=min(seg_lo),
                                      requested_end=max(seg_hi)):
            raise ResearchSealedError(
                f"区间 [{s},{e}]（封存子区间 [{min(seg_lo)},{max(seg_hi)}]）的 "
                f"study={study} purpose={purpose} "
                f"未在 unseal_registry.json 中登记或未通过校验（A8/R4 强制）。"
                f"豁免项：{UNSEAL_EXEMPT}")

    os.makedirs(RESEARCH_DIR, exist_ok=True)
    rec = {"ts": time.strftime("%F %T"), "study": study, "purpose": purpose,
           "range": [s, e],
           "segments": ([] if not touches_1619 else ["2016-2019"]) +
                       ([] if not touches_2026 else ["2026+"]),
           "caller": traceback.format_stack(limit=3)[0].strip().splitlines()[-1][:200]}
    with open(UNSEAL_LOG_P, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return start, end


def register_experiment(*, study, factor, params, start, end, metrics, note="",
                        source="research"):
    """试验登记（SPEC 3.2 + R037 #11）：追加 JSONL。source ∈ research|shadow|frozen——
    shadow/frozen 仅作记录（不得用于调参），experiment_count 默认只计 research。"""
    assert source in ("research", "shadow", "frozen"), source
    os.makedirs(RESEARCH_DIR, exist_ok=True)
    rec = {"ts": time.strftime("%F %T"), "study": study, "factor": factor,
           "params": params, "range": [str(start), str(end)],
           "metrics": metrics, "note": note, "source": source,
           "for_tuning": source == "research"}
    with open(EXPERIMENTS_P, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def experiment_count(study=None, source="research"):
    """已登记试验数（默认只计可调参的 research 来源；R037 #11）。"""
    if not os.path.exists(EXPERIMENTS_P):
        return 0
    n = 0
    with open(EXPERIMENTS_P, encoding="utf-8") as _fh:
        for ln in _fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if (study is None or r.get("study") == study) and \
                    (source is None or r.get("source", "research") == source):
                n += 1
    return n


def regime_grouped_summary(returns, labels):
    """按市场状态分组报告（SPEC 3.2/3.6）。
    returns: pd.Series（index=YYYYMMDD）；labels: pd.Series（同 index → 五标签）。
    返回 {label: {n, mean, cum, win_rate}}。"""
    import numpy as np
    df = pd.DataFrame({"r": returns}).join(pd.DataFrame({"lab": labels}), how="inner").dropna()
    out = {}
    for lab, g in df.groupby("lab"):
        r = g["r"].to_numpy(float)
        out[str(lab)] = {"n": int(len(r)),
                         "mean": float(np.mean(r)),
                         "cum": float(np.prod(1 + r) - 1),
                         "win_rate": float((r > 0).mean()) if len(r) else float("nan")}
    return out


import pandas as pd  # noqa: E402（模块底导入避免顶部循环依赖风格不一）


def study_hash(obj) -> str:
    """研究对象（因子+参数）的稳定哈希，登记表主键用。"""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()[:16]
