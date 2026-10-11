# -*- coding: utf-8 -*-
"""A1016 composite 的 runner 逐字语义端口（权威：D:\\stockdb\\ops\\gpt286b_runner_p1.py）。

黄金基准（REVIEW_031 §3 澄清 + REVIEW_032 绑定截面 ver）：
  - 当前数据基准 = 133c703ac52e77c1（gpt405\\R30_golden_20261005_1625，v2.volfix0929.20261005）；
  - 6615ce3c239df839 来自 10/4 A12 沙盒（v2.20261004_prod、0929 订正前，= bak 表态），
    不是 9/30 生产的 7fd7734e；
  - tgt_doc 哈希含股票名称 → 平台测试以**代码/得分/权重逐项相等**为准，哈希只在同一
    名称文件下作次级比对；
  - 基准绑定 ver：ver 变化 → 报"数据版本已变、基准需重生成"，不报端口失败。0925 幻影日
    订正后 0928–0930 截面会再变，届时等 AutoClaw 新参考。

语义要点（runner 行号见各函数 docstring）：
  - rankv：按值稳定排序，名次从 0 起 pos/(n-1)；同值并列按读出顺序（factor_grid 行序）。
  - 每个因子在**自己的非空子集**上独立排名；某因子非空 < _min 则整个因子跳过（缺项记 0）。
  - 门槛两道：截面剔北交所后 ≥ _min；a101_6 非空 ≥ _min，否则无信号。
  - score = 已累加因子之和 / 7（分母恒为 7）；a101_6 为空的股票也可得分。
  - 前 20 按 (score, code) 倒序（同分代码倒序）；权重 max(1e-6, score−0.5) 归一；
    score 取整 5 位、权重 6 位（取整只在输出层，权重用未取整 score）。
"""
import hashlib
import json

import numpy as np
import pandas as pd

FACTORS7 = ["a101_6", "ret63", "turn5", "vol20", "amount20", "rsi14", "ret21"]


def is_bj(code) -> bool:
    """runner L61-63：ts_code 以 .BJ 结尾，或裸代码 4/8 开头、92 开头（43/83/87/920 段）。"""
    c_ = str(code)
    return c_.endswith(".BJ") or c_.split(".")[0][:1] in ("4", "8") or c_.split(".")[0][:2] == "92"


def scores_from_grid(fg: pd.DataFrame, *, _min: int = 300,
                     legacy_isbj_rowindex: bool = False):
    """runner L204-226 的 pandas 实现。

    fg: 行=股票，**index 必须是股票代码**（is_bj 按代码剔北交所；行序=同值并列的
        名次序），列须含 FACTORS7；空值用 NaN。
    返回 candidates Series（未取整 score，仅含至少累加了一个因子的股票），
    门槛不满足时返回 None。

    P0 修复（REVIEW_076，2026-10-08）：整数行号 index 曾被 is_bj 当代码处理，
    行号 4/8/92 开头的行被静默剔除（N=5557 时 ~24% 截面）。现在整数 index
    默认报错；旧行为仅可经 legacy_isbj_rowindex=True 显式启用（重定基线前的
    历史复现用）。
    """
    if fg is None or fg.empty:
        return None
    missing = [c for c in FACTORS7 if c not in fg.columns]
    if missing:
        raise KeyError(f"factor_grid 缺列: {missing}")
    _int_idx = len(fg) and all(
        isinstance(i, (int, np.integer)) for i in list(fg.index)[:5])
    if _int_idx and not legacy_isbj_rowindex:
            raise ValueError(
                "scores_from_grid 的 index 必须是股票代码（整数行号会被 is_bj "
                "误删 4/8/92 开头的行，见 P0_SCORE_ISBJ_INDEX_BUG）；如需旧行为"
                "请显式传 legacy_isbj_rowindex=True")
    keep = np.array([not is_bj(str(i)) for i in fg.index])
    items = fg.loc[keep]
    if len(items) < _min:                       # L209：截面（剔北交所后）≥300
        return None
    comp = {}
    accrued = set()

    def acc(col, invert=False):                 # L211-217
        s = items[col]
        nn = s[s.notna()]
        if len(nn) < _min:
            return False
        # rankv L198-203：稳定升序，0 基，pos/(n-1)；rank(method="first") 同值按出现序
        r = (nn.rank(method="first") - 1) / (len(nn) - 1) if len(nn) > 1 else nn * 0.0
        for idx, rk in r.items():
            comp[idx] = comp.get(idx, 0.0) + ((1.0 - float(rk)) if invert else float(rk))
            accrued.add(idx)
        return True

    if not acc("a101_6"):                       # L218：a101_6 非空 ≥300 否则无信号
        return None
    for f in FACTORS7[1:]:                      # L219-220：六项反向
        acc(f, invert=True)
    # L221：comp/7 —— 分母恒为 7，缺因子记 0
    return pd.Series({i: comp[i] / 7.0 for i in accrued})


def target_from_scores(score: pd.Series, *, top_n: int = 20):
    """runner L221-224：取前 top_n（(score, code) 倒序，同分代码倒序），权重取整。"""
    if score is None or len(score) == 0:
        return None
    full = sorted(((float(v), str(c_)) for c_, v in score.items()), reverse=True)[:top_n]
    ws = [max(1e-6, s_ - 0.5) for s_, _ in full]
    tw = sum(ws)
    return [(c_, round(s_, 5), round(w / tw, 6)) for (s_, c_), w in zip(full, ws)]


def tgt_doc(tgt, names) -> list:
    """runner L382：tgt_doc 序列化结构（哈希输入）。"""
    return [{"code": c_, "name": names.get(c_, ""), "score": s_, "target_weight": w_,
             "action": "HOLD/BUY_TARGET"} for c_, s_, w_ in (tgt or [])]


def target_hash(doc) -> str:
    """runner L24 + L383：sha256(json.dumps(tgt_doc, sort_keys=True))[:16]。"""
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()[:16]
