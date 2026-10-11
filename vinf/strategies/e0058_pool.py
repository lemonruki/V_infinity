# -*- coding: utf-8 -*-
"""E0058 观察池 + R3 forward 代理的逐字端口。

权威原件：
- E0058 观察池：tmp\\gpt247b_pool_daily.py L119-216（市场宽度 REGIME + 结构扫描 + 生命周期
  四池 A/B/C/D）。原件数据源=stockdb 日k（20221201 起）+ gpt128_codes.json 4255 只宇宙；
  平台以任意日线序列驱动（黄金测试用 gpt262/full_market_daily.db bars，股价/量比口径不变）。
- R3 forward 代理：tmp\\gpt262_forward_daily.py L81-84（修复日 × 当日截面成交量后 1/3 × 按序前 5）。
  注意：R3 无任何历史触发（协议 01_forward_survival_protocol.json 自记"零样本(2024-2026无修复日)"），
  fm5_acct_engine.py 的 R 槽恒空——**无黄金基准可比**，只有代码照搬。

逐字保真的怪癖（勿"修正"）：
- 宽度 REGIME 的窗口用整数日期算术 d >= D0-60（如 20260930-60=20260870，非真实日历）；
- 信号日搜索 back=0..4 从最近往回，首个命中即停（取最近的结构日）；
- vr = 近5日均量 / 再前5日均量（tj-9..tj-4），阈值 0.7；回撤 = close/20日high-1 < -0.12
  （REVIEW_032 裁定以引擎参数为准；catalog 概要"回撤10-20%+量比5/20<0.8"的矛盾只在
  STRATEGY_INVENTORY 注明）；
- 回踩/回入:跌破 ref*0.98 后收回 ref*0.98 上方（ref=信号日收盘价）；
- A 池门控 REGIME∈(弱势,恐慌)；宇宙过滤 n>=70 且 j>=65（j=D0 在该股自身序列中的下标），
  close<2 元剔除；amt=P*vols[j]<1e6 时容量回退前一日。
"""
import pandas as pd


def market_regime_breadth(data, D0):
    """gpt247b L119-140 逐字：全市场等权日收益 mret → 其 20 日滚动均值 ma20m →
    m0>0.001 强势 / m0<-0.001 且近5日和<-0.015 恐慌 否则弱势 / |m0|<=0.001 震荡。"""
    all_ret = {}
    for code, dd in data.items():
        cs = dd["closes"]
        for jj in range(1, len(cs)):
            d = dd["dates"][jj]
            if d >= D0 - 60 and cs[jj - 1]:          # 整数日期算术，原件如此
                all_ret.setdefault(d, []).append(cs[jj] / cs[jj - 1] - 1)
    dsort = sorted(all_ret)
    mret = {d: sum(v) / len(v) for d, v in all_ret.items()}
    ma20m = {}
    for i, d in enumerate(dsort):
        lo = max(0, i - 19)
        ma20m[d] = sum(mret[x] for x in dsort[lo:i + 1]) / (i + 1 - lo)
    m0 = ma20m.get(D0, 0)
    if m0 > 0.001:
        regime = "强势"
    elif m0 < -0.001:
        i0 = dsort.index(D0) if D0 in dsort else len(dsort) - 1
        r5 = [mret[dsort[k]] for k in range(max(0, i0 - 4), i0 + 1)]
        regime = "恐慌" if (r5 and sum(r5) < -0.015) else "弱势"
    else:
        regime = "震荡"
    return regime, m0, ma20m.get(D0)


def scan_code(dd, D0):
    """gpt247b L144-203 逐字：单股结构扫描。返回 base dict（含生命周期字段）或 None。
    dd 需含 dates(int 升序)/closes/highs/vols；opens 原件解包但未使用（容量只用 vols）。"""
    cs, vols, his, ops = dd["closes"], dd["vols"], dd["highs"], dd.get("opens")
    n = len(cs)
    if n < 70:
        return None
    j = None
    for i in range(n - 1, -1, -1):
        if dd["dates"][i] == D0:
            j = i
            break
    if j is None or j < 65:
        return None
    P = cs[j]
    if not P or P < 2:
        return None
    hi20v = max(his[j - 19:j + 1])
    vr5a = sum(vols[j - 4:j + 1]) / 5
    vr5b = sum(vols[j - 9:j - 4]) / 5
    vr5 = vr5a / vr5b if vr5b else 1
    amt = P * vols[j]
    amt_fallback = ""
    if amt < 1e6 and j > 0:                     # volume 污染回退（原件如此）
        amt = cs[j - 1] * vols[j - 1]
        amt_fallback = "(容量按前一日)"
    tier = "小盘" if amt < 2e8 else ("中盘" if amt < 1e9 else "大盘")
    sig_day, ref, sig_dd_pct, sig_vr = None, None, None, None
    for back in range(0, 5):                    # 最近 5 日找结构日，首个命中即停
        tj = j - back
        if tj < 65:
            break
        Pt = cs[tj]
        h20 = max(his[tj - 19:tj + 1])
        va = sum(vols[tj - 4:tj + 1]) / 5
        vb = sum(vols[tj - 9:tj - 4]) / 5
        vr = va / vb if vb else 1
        if h20 and Pt / h20 - 1 < -0.12 and vr < 0.7:
            sig_day, ref = dd["dates"][tj], Pt
            sig_dd_pct = round((Pt / h20 - 1) * 100, 1)
            sig_vr = round(vr, 2)
            break
    if sig_day is None:
        return None
    si = None
    for i2 in range(j, -1, -1):
        if dd["dates"][i2] == sig_day:
            si = i2
            break
    if si is None:
        return None
    pulled = False
    reclaimed_at = None
    for k in range(si + 1, j + 1):              # 生命周期：跌破 ref*0.98 后收回
        if cs[k] < ref * 0.98:
            pulled = True
        elif pulled and cs[k] >= ref * 0.98:
            reclaimed_at = dd["dates"][k]
            break
    return {"code": dd.get("code"), "ref": round(ref, 2), "signal_date": sig_day,
            "close": P, "tier": tier + amt_fallback, "amount_yi": round(amt / 1e8, 2),
            "dd_pct": sig_dd_pct, "vr": sig_vr,
            "pulled": pulled, "reclaimed_at": reclaimed_at, "vr5": round(vr5, 2),
            "hi20": hi20v}


def build_pools(data, D0):
    """gpt247b L141-216 逐字：REGIME + 四池（A=回入完成当日且弱势/恐慌；B=已回踩未回入；
    C=未回踩；D=回入完成但被门控拦截）。data 按 gpt128_codes 顺序迭代。"""
    regime, m0, ma20 = market_regime_breadth(data, D0)
    pool_a, pool_b, pool_c, pool_d = [], [], [], []
    for code, dd in data.items():
        dd = {**dd, "code": code}
        base = scan_code(dd, D0)
        if base is None:
            continue
        if base["reclaimed_at"] == D0:
            if regime in ("弱势", "恐慌"):
                pool_a.append(base)
            else:
                pool_d.append(base)
        elif base["pulled"] and base["reclaimed_at"] is None:
            pool_b.append(base)
        elif not base["pulled"]:
            pool_c.append(base)
    return {"regime": regime, "m0": m0, "ma20_d0": ma20,
            "pool_a": pool_a, "pool_b": pool_b, "pool_c": pool_c, "pool_d": pool_d}


def r3_fwd_candidates(volumes_by_code, D0=None):
    """gpt262_forward_daily.py L81-84 逐字：修复日 × 当日截面成交量后 1/3 × 按输入序前 5。
    volumes_by_code: [(code, volume)] 有序（原件=valid 列表序）。门控（修复日）由调用方判定。
    原件门控用的 regime 是 ③ 中文五态(999002)——用户 07:40 裁定 ③ 归档、② 权威，
    平台以 ② 的 Recovery 对应修复（已在 R030_执行记录列为待审查方确认项）。"""
    vs = sorted([v for _, v in volumes_by_code if v])
    if not vs:
        return []
    cut = vs[len(vs) // 3]
    return [c for c, v in volumes_by_code if cut and v <= cut][:5]
