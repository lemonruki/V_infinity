# -*- coding: utf-8 -*-
"""74 个技术指标（与 stk_factor_pro 20191202–20260930 历史值对上的口径）。

公式确认方式：scripts/05~27 系列探查脚本用 30 只样本股数值反推（证据在 logs/）。
标 [UNRESOLVED] 的指标未能精确复现，按最接近的公开公式实现，见 VALIDATION.md/OPEN_ITEMS.md。
热身期说明：库内 earliest 数据为 20191202，而 Tushare 端用更早历史计算，故
EMA/SMA 递推类与累计类（obv/asi）在样本早期必然有偏差（验证时单独统计）。
"""
import numpy as np
from .ops import BarPanel
from .columns import STEM_COLS

DEFAULT_CFG = {
    "vol_adjust": False,        # qfq/hfq 下 vol 是否除以复权因子（实测：不除）
    "boll_ddof": 0,             # BOLL std 为总体标准差（实测对上）
    "cci_n": 14,                # CCI 用同窗 MAD（Lambert 原始定义）
    "wr_n": 10, "wr1_n": 6,     # wr=10 日, wr1=6 日（实测）
    "brar_n": 26,
    "cr_n": 20,                 # CR=20, mid=REF(TYP,1)（实测）
    "dpo_n": 20, "dpo_shift": 10, "madpo_n": 6,
    "dfma_s": 10, "dfma_l": 50, "dfma_m": 10,
    "psy_n": 12, "psyma_n": 6,
    "mtm_n": 12, "mtmma_n": 6,
    "roc_n": 12, "roc_scale": 100.0, "maroc_n": 6,
    "trix_n": 12, "trix_scale": 100.0, "trma_n": 20,
    "vr_n": 26,                 # VR = av/(bv+cv)，平盘日计入跌方（实测）
    "obv_scale": 1e4,           # obv 增量单位 = vol(手)/1e4（实测）
    "ktn_mid_n": 20, "ktn_atr_n": 10, "ktn_mult": 2.0,   # EMA20 ± 2*ATR10（实测）
    "taq_n": 20,                # 唐奇安通道 20（实测）
    "xsii_n1": 102, "xsii_m": 7,                        # 薛斯通道II（实测）
    "emv_n": 14, "maemv_n": 9,  # [UNRESOLVED] TDX 标准式
    "mass_n": 9, "mass_m": 25, "ma_mass_n": 9,          # [UNRESOLVED] 标准梅斯线
    "asi_m": 26, "asit_n": 10,  # [UNRESOLVED] TDX 标准 ASI
}

EPS = 1e-12


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def compute_factors(P: BarPanel, F: dict, base: str, cfg: dict):
    """F: {'open','high','low','close','vol','amount'} 已按 base 调整。
    返回 {完整列名: packed 数组}（与 long 表行对齐）。"""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    o, h, l, c, v, amt = (F[k] for k in ("open", "high", "low", "close", "vol", "amount"))
    out = {}

    def put(stem, arr):
        out[STEM_COLS[stem][base]] = arr

    c1 = P.ref(c, 1)
    typ = (h + l + c) / 3.0

    # ---------- 均线族 ----------
    for n in (5, 10, 20, 30, 60, 90, 250):
        put(f"ma_{n}", P.ma(c, n))
        put(f"ema_{n}", P.ema(c, 2.0 / (n + 1)))
    for n in (12, 50):
        put(f"expma_{n}", P.ema(c, 2.0 / (n + 1)))
    put("bbi", (P.ma(c, 3) + P.ma(c, 6) + P.ma(c, 12) + P.ma(c, 20)) / 4.0)

    # ---------- BOLL(20,2,ddof=0) ----------
    mid = P.ma(c, 20)
    sd = P.std(c, 20, ddof=cfg["boll_ddof"])
    put("boll_mid", mid)
    put("boll_upper", mid + 2.0 * sd)
    put("boll_lower", mid - 2.0 * sd)

    # ---------- MACD(12,26,9) ----------
    ema12 = P.ema(c, 2.0 / 13.0)
    ema26 = P.ema(c, 2.0 / 27.0)
    dif = ema12 - ema26
    dea = P.ema(dif, 2.0 / 10.0)
    put("macd_dif", dif)
    put("macd_dea", dea)
    put("macd", 2.0 * (dif - dea))

    # ---------- KDJ(9,3,3) ----------
    hh9 = P.hhv(h, 9)
    ll9 = P.llv(l, 9)
    rsv = _div(c - ll9, hh9 - ll9) * 100.0
    k = P.sma_nm(rsv, 3, 1)
    d = P.sma_nm(k, 3, 1)
    put("kdj_k", k)
    put("kdj_d", d)
    put("kdj", 3.0 * k - 2.0 * d)

    # ---------- RSI(6/12/24) Wilder ----------
    ch = c - c1
    up = np.maximum(ch, 0.0)
    dn = np.abs(ch)
    for n in (6, 12, 24):
        put(f"rsi_{n}", _div(P.sma_nm(up, n, 1), P.sma_nm(dn, n, 1)) * 100.0)

    # ---------- BIAS(6/12/24) ----------
    for i, n in enumerate((6, 12, 24), start=1):
        m = P.ma(c, n)
        put(f"bias{i}", _div(c - m, m) * 100.0)

    # ---------- WR(10)/WR1(6) ----------
    def wr(n):
        hh = P.hhv(h, n)
        ll = P.llv(l, n)
        return _div(hh - c, hh - ll) * 100.0

    put("wr", wr(cfg["wr_n"]))
    put("wr1", wr(cfg["wr1_n"]))

    # ---------- ATR(20) = MA(TR,20) ----------
    tr = np.maximum(np.maximum(h - l, np.abs(h - c1)), np.abs(l - c1))
    put("atr", P.ma(tr, 20))

    # ---------- CCI(14)：同窗 MAD ----------
    m14 = P.ma(typ, cfg["cci_n"])
    mad = P.mad_same(typ, cfg["cci_n"])
    put("cci", _div(typ - m14, 0.015 * mad))

    # ---------- DMI(14,6)：窗口 SUM；ADX=MA(dx,6) ----------
    h1 = P.ref(h, 1)
    l1 = P.ref(l, 1)
    dmp = np.where((h - h1) > (l1 - l), np.maximum(h - h1, 0.0), 0.0)
    dmm = np.where((l1 - l) > (h - h1), np.maximum(l1 - l, 0.0), 0.0)
    trs = P.sum(tr, 14)
    pdi = _div(P.sum(dmp, 14), trs) * 100.0
    mdi = _div(P.sum(dmm, 14), trs) * 100.0
    dx = _div(np.abs(pdi - mdi), pdi + mdi) * 100.0
    adx = P.ma(dx, 6)
    put("dmi_pdi", pdi)
    put("dmi_mdi", mdi)
    put("dmi_adx", adx)
    put("dmi_adxr", (adx + P.ref(adx, 6)) / 2.0)

    # ---------- MTM/ROCM ----------
    mtm = c - P.ref(c, cfg["mtm_n"])
    put("mtm", mtm)
    put("mtmma", P.ma(mtm, cfg["mtmma_n"]))
    roc = _div(c - P.ref(c, cfg["roc_n"]), P.ref(c, cfg["roc_n"])) * cfg["roc_scale"]
    put("roc", roc)
    put("maroc", P.ma(roc, cfg["maroc_n"]))

    # ---------- TRIX(12)/TRMA(20) ----------
    a_t = 2.0 / (cfg["trix_n"] + 1)
    e3 = P.ema(P.ema(P.ema(c, a_t), a_t), a_t)
    e3p = P.ref(e3, 1)
    trix = _div(e3 - e3p, e3p) * cfg["trix_scale"]
    put("trix", trix)
    put("trma", P.ma(trix, cfg["trma_n"]))

    # ---------- DPO(20,10)/MADPO(6) ----------
    dpo = c - P.ref(P.ma(c, cfg["dpo_n"]), cfg["dpo_shift"])
    put("dpo", dpo)
    put("madpo", P.ma(dpo, cfg["madpo_n"]))

    # ---------- DFMA = DMA(10,50,10) ----------
    dif2 = P.ma(c, cfg["dfma_s"]) - P.ma(c, cfg["dfma_l"])
    put("dfma_dif", dif2)
    put("dfma_difma", P.ma(dif2, cfg["dfma_m"]))

    # ---------- PSY(12)/PSYMA(6) ----------
    psy = _div(P.count(c > c1, cfg["psy_n"]), cfg["psy_n"]) * 100.0
    put("psy", psy)
    put("psyma", P.ma(psy, cfg["psyma_n"]))

    # ---------- OBV（增量=sign(c-c1)*vol/1e4；首日增量取 0） ----------
    put("obv", P.cumsum(np.nan_to_num(np.sign(ch), nan=0.0) * v) / cfg["obv_scale"])

    # ---------- VR(26) = av/(bv+cv)*100 ----------
    n_vr = cfg["vr_n"]
    av = P.sum(np.where(ch > 0, v, 0.0), n_vr)
    bdn = P.sum(np.where(ch <= 0, v, 0.0), n_vr)
    put("vr", _div(av, bdn) * 100.0)

    # ---------- MFI(14) ----------
    typ1 = P.ref(typ, 1)
    mf = typ * v
    pmf = P.sum(np.where(typ > typ1, mf, 0.0), 14)
    nmf = P.sum(np.where(typ < typ1, mf, 0.0), 14)
    put("mfi", _div(100.0 * pmf, pmf + nmf))

    # ---------- EMV [UNRESOLVED：TDX 标准式，与库值不符] ----------
    n_emv = cfg["emv_n"]
    vol_ratio = _div(P.ma(v, n_emv), v)
    mid_pct = _div(100.0 * ((h + l) - P.ref(h + l, 1)), h + l)
    emv = P.ma(mid_pct * vol_ratio, n_emv)
    put("emv", emv)
    put("maemv", P.ma(emv, cfg["maemv_n"]))

    # ---------- MASS [UNRESOLVED：标准梅斯线，与库值不符] ----------
    hl = h - l
    a_m = 2.0 / (cfg["mass_n"] + 1)
    e1 = P.ema(hl, a_m)
    e2 = P.ema(e1, a_m)
    mass = P.sum(_div(e1, e2), cfg["mass_m"])
    put("mass", mass)
    put("ma_mass", P.ma(mass, cfg["ma_mass_n"]))

    # ---------- BRAR(26) ----------
    n_b = cfg["brar_n"]
    ar = _div(P.sum(np.maximum(h - o, 0.0), n_b), P.sum(np.maximum(o - l, 0.0), n_b)) * 100.0
    br_b = _div(P.sum(np.maximum(h - c1, 0.0), n_b),
                P.sum(np.maximum(c1 - l, 0.0), n_b)) * 100.0
    put("brar_ar", ar)
    put("brar_br", br_b)

    # ---------- CR(20)：mid=REF(TYP,1) ----------
    crmid = P.ref(typ, 1)
    n_c = cfg["cr_n"]
    cr = _div(P.sum(np.maximum(h - crmid, 0.0), n_c),
              P.sum(np.maximum(crmid - l, 0.0), n_c)) * 100.0
    put("cr", cr)

    # ---------- ASI/ASIT [UNRESOLVED：TDX 标准式，与库值不符] ----------
    lc = c1
    aa = np.abs(h - lc)
    bb = np.abs(l - lc)
    cc = np.abs(h - P.ref(l, 1))
    dd = np.abs(lc - P.ref(c, 2))
    r = np.where((bb > cc) & (bb > dd), bb + cc / 2.0 + dd / 4.0,
                 np.where((cc > dd) & (cc > bb), cc + bb / 2.0 + dd / 4.0,
                          bb + cc / 2.0 + dd / 4.0))
    o1 = P.ref(o, 1)
    x = (c - lc) + 0.5 * (c - o) + 0.25 * (lc - o1)
    k_ = np.maximum(aa, bb)
    si = _div(50.0 * x, r) * _div(k_, 3.0)
    asi = P.sum(si, cfg["asi_m"])
    put("asi", asi)
    put("asit", P.ma(asi, cfg["asit_n"]))

    # ---------- KTN = EMA(TYP,20) ± 2*MA(TR,10)（实测） ----------
    kmid = P.ema(typ, 2.0 / (cfg["ktn_mid_n"] + 1))
    katr = P.ma(tr, cfg["ktn_atr_n"])
    put("ktn_mid", kmid)
    put("ktn_upper", kmid + cfg["ktn_mult"] * katr)
    put("ktn_down", kmid - cfg["ktn_mult"] * katr)

    # ---------- TAQ = 唐奇安通道(20) ----------
    n_q = cfg["taq_n"]
    tup = P.hhv(h, n_q)
    tdn = P.llv(l, n_q)
    put("taq_up", tup)
    put("taq_down", tdn)
    put("taq_mid", (tup + tdn) / 2.0)

    # ---------- XSII 薛斯通道II(102,7) ----------
    n1, m7 = cfg["xsii_n1"], cfg["xsii_m"]
    xx = (2.0 * c + h + l) / 4.0
    aax = P.ma(xx, 5)
    put("xsii_td1", aax * n1 / 100.0)
    put("xsii_td2", aax * (200.0 - n1) / 100.0)
    ma20c = P.ma(c, 20)
    cc_a = _div(np.abs(xx - ma20c), ma20c)
    ddma = P.dma(c, cc_a)
    put("xsii_td3", (1.0 + m7 / 100.0) * ddma)
    put("xsii_td4", (1.0 - m7 / 100.0) * ddma)

    return out
