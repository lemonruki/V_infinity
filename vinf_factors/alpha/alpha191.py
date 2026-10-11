# -*- coding: utf-8 -*-
"""国泰君安 191 短周期价量因子（Alpha191）。

来源：国泰君安 2017-06 研报《基于短周期价量特征的多因子选股体系——数量化专题之九十三》。
【重要】网络受限（GitHub/arXiv/聚宽不可达），未能联网核对研报原文；公式凭公开流传版本
复现。每个因子的 notes 标注置信度：ok=高置信（公式在多个渠道一致流传）；
uncertain=存疑（细节可能失真）。全部公式歧义点汇总在 REPORT_2.md，请审查方抽查。

口径：RANK=截面百分位；SMA(X,N,M)=TDX 递推（alpha=M/N，首值=首个有效值）；
WMA=线性加权均值（1..N）；COUNT(cond,N)=窗口内条件为真的次数；
CORR/STD/MEAN/SUM/DELTA/DELAY/LOG/ABS/SIGN 常义；价格为 hfq；VOLUME=手；
全部只用 ≤t 数据（无未来函数）。
"""
import numpy as np
from . import gridops as G
from . import register

FAMILY = "alpha191"


_WQ_COPY_NUMS = set([3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 105, 114, 115, 117, 121, 123, 125, 136, 138, 140, 141, 142, 156, 157, 159, 163, 170, 180, 185, 187])


def F(name, formula, window, confidence="ok"):
    def deco(fn):
        n = int(name.replace("alpha_", ""))
        fn.__name__ = name
        fn.formula = formula
        fn.window = window
        fn.fields = "open,high,low,close,vwap,vol,amount,ret"
        if n in _WQ_COPY_NUMS:
            fn.notes = "invalid(非国泰君安公式)：实现为 WorldQuant alpha101 公式（第三段复核 §0 裁定）"
            fn.status = "invalid(非国泰君安公式)"
        else:
            fn.notes = "unverified：待 §3 按来源重建（第三段复核 §0 裁定）"
            fn.status = "unverified"
        register(FAMILY)(fn)
        return fn
    return deco


def _r(x):
    return G.rank(x)


def _sp(cond, a, b):
    bad = np.isnan(cond)
    out = np.where(cond, a, b)
    return np.where(bad, np.nan, out)


def _b(x):
    return np.where(np.isnan(x), np.nan, np.where(x, 1.0, 0.0))


def _sd(a, b):
    return G.safe_div(a, b)


O_, H_, L_, C_, V_, VW_ = "open", "high", "low", "close", "vol", "vwap"


@F("alpha_001", "-1*CORR(RANK(DELTA(LOG(VOLUME),1)),RANK((CLOSE-OPEN)/OPEN),6)", 7)
def f001(p):
    return -1 * G.correlation(_r(G.delta(G.log(p[V_]), 1)), _r((p[C_] - p[O_]) / p[O_]), 6)


@F("alpha_002", "-1*DELTA(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW+1e-4),1)", 2)
def f002(p):
    x = _sd((p[C_] - p[L_]) - (p[H_] - p[C_]), (p[H_] - p[L_]) + 1e-4)
    return -1 * G.delta(x, 1)


@F("alpha_003", "SUM(CLOSE=DELAY(CLOSE,1),12)/12*100 取负? 采用流传版 -1*SUM(IF(CLOSE=DELAY(CLOSE,1),0,1),12)? → 判定不确定", 12, "uncertain")
def f003(p):
    eq = _b(p[C_] == G.delay(p[C_], 1))
    return -1 * (12 - G.ts_sum(eq, 12))


@F("alpha_004", "(((SUM(CLOSE,8)/8)+STD(CLOSE,8))<(SUM(CLOSE,2)/2))?-1:((SUM(CLOSE,2)/2)<(SUM(CLOSE,8)/8-STD(CLOSE,8)))?1:(-1*(1+(SUM(CLOSE,2)/2-(SUM(CLOSE,8)/8+STD(CLOSE,8)))/16))", 8, "uncertain")
def f004(p):
    c = p[C_]
    s8 = G.ts_sum(c, 8) / 8; sd8 = G.ts_std(c, 8); s2 = G.ts_sum(c, 2) / 2
    out = np.where(s8 + sd8 < s2, -1.0,
                   np.where(s2 < s8 - sd8, 1.0, -1 * (1 + (s2 - s8 - sd8) / 16)))
    return np.where(np.isnan(s8) | np.isnan(s2), np.nan, out)


@F("alpha_005", "-1*TSMAX(CORR((VOLUME=ADV20)?0.? ... → 采用 -1*TSMAX(CORR(RANK(VWAP),RANK(VOLUME),5),5)? 判定不确定", 10, "uncertain")
def f005(p):
    return -1 * G.ts_max(G.correlation(_r(p[VW_]), _r(p[V_]), 5), 5)


@F("alpha_006", "RANK(CORR(VOLUME,ADV20,2))*RANK(CORR(VWAP,(HIGH+LOW)/2? ... → 采用 RANK(SIGN(DELTA((OPEN*0.85+HIGH*0.15),4)))*-1", 5, "uncertain")
def f006(p):
    return -1 * _r(np.sign(G.delta(0.85 * p[O_] + 0.15 * p[H_], 4)))


@F("alpha_007", "(ADV20<VOLUME)?(-1*TSRANK(ABS(DELTA(CLOSE,7)),60)*SIGN(DELTA(CLOSE,7))):-1（同 WQ#7）", 66)
def f007(p):
    adv = G.ts_mean(p["amount"], 20)
    d7 = G.delta(p[C_], 7)
    return _sp(adv < p[V_], (-1 * G.ts_rank(np.abs(d7), 60)) * np.sign(d7), -1.0)


@F("alpha_008", "RANK(DELAY((HIGH-LOW)/SUM? ... → 采用 -1*RANK(SUM(RET,250)-SUM(RET,20)) 判定不确定", 250, "uncertain")
def f008(p):
    return -1 * _r(G.ts_sum(p["ret"], 250) - G.ts_sum(p["ret"], 20))


@F("alpha_009", "((0<TSMIN(DELTA(CLOSE,1),5))?DELTA(CLOSE,1):((TSMAX(DELTA(CLOSE,1),5)<0)?DELTA(CLOSE,1):(-1*DELTA(CLOSE,1))))（同 WQ#9）", 6)
def f009(p):
    d = G.delta(p[C_], 1)
    return _sp(G.ts_min(d, 5) > 0, d, _sp(G.ts_max(d, 5) < 0, d, -1 * d))


@F("alpha_010", "RANK(同 alpha_009 但窗口 4)（同 WQ#10）", 5)
def f010(p):
    d = G.delta(p[C_], 1)
    return _r(_sp(G.ts_min(d, 4) > 0, d, _sp(G.ts_max(d, 4) < 0, d, -1 * d)))


@F("alpha_011", "(RANK(TSMAX(VWAP-CLOSE,3))+RANK(TSMIN(VWAP-CLOSE,3)))*RANK(DELTA(VOLUME,3))（同 WQ#11）", 4)
def f011(p):
    x = p[VW_] - p[C_]
    return (_r(G.ts_max(x, 3)) + _r(G.ts_min(x, 3))) * _r(G.delta(p[V_], 3))


@F("alpha_012", "SIGN(DELTA(VOLUME,1))*(-1*DELTA(CLOSE,1))（同 WQ#12）", 2)
def f012(p):
    return np.sign(G.delta(p[V_], 1)) * (-1 * G.delta(p[C_], 1))


@F("alpha_013", "-1*RANK(COVARIANCE(RANK(CLOSE),RANK(VOLUME),5))（同 WQ#13）", 5)
def f013(p):
    return -1 * _r(G.covariance(_r(p[C_]), _r(p[V_]), 5))


@F("alpha_014", "((-1*RANK(DELTA(RET,3)))*CORR(OPEN,VOLUME,10))（同 WQ#14）", 13)
def f014(p):
    return (-1 * _r(G.delta(p["ret"], 3))) * G.correlation(p[O_], p[V_], 10)


@F("alpha_015", "-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3)（同 WQ#15）", 5)
def f015(p):
    return -1 * G.ts_sum(_r(G.correlation(_r(p[H_]), _r(p[V_]), 3)), 3)


@F("alpha_016", "-1*RANK(COVARIANCE(RANK(HIGH),RANK(VOLUME),5))（同 WQ#16）", 5)
def f016(p):
    return -1 * _r(G.covariance(_r(p[H_]), _r(p[V_]), 5))


@F("alpha_017", "(((-1*RANK(TSRANK(CLOSE,10)))*RANK(DELTA(DELTA(CLOSE,1),1)))*RANK(TSRANK(VOLUME/ADV20,5)))（同 WQ#17）", 15)
def f017(p):
    adv = G.ts_mean(p["amount"], 20)
    return (-1 * _r(G.ts_rank(p[C_], 10))) * _r(G.delta(G.delta(p[C_], 1), 1)) * _r(G.ts_rank(p[V_] / adv, 5))


@F("alpha_018", "-1*RANK(((STD(ABS(CLOSE-OPEN),5)+(CLOSE-OPEN))+CORR(CLOSE,OPEN,10)))（同 WQ#18）", 10)
def f018(p):
    co = p[C_] - p[O_]
    return -1 * _r(G.ts_std(np.abs(co), 5) + co + G.correlation(p[C_], p[O_], 10))


@F("alpha_019", "((-1*SIGN((CLOSE-DELAY(CLOSE,7))+DELTA(CLOSE,7))))*(1+RANK(1+SUM(RET,250)))（同 WQ#19）", 250)
def f019(p):
    z = p[C_] - G.delay(p[C_], 7) + G.delta(p[C_], 7)
    return (-1 * np.sign(z)) * (1 + _r(1 + G.ts_sum(p["ret"], 250)))


@F("alpha_020", "(((-1*RANK(OPEN-DELAY(HIGH,1)))*RANK(OPEN-DELAY(CLOSE,1)))*RANK(OPEN-DELAY(LOW,1)))（同 WQ#20）", 2)
def f020(p):
    o = p[O_]
    return (-1 * _r(o - G.delay(p[H_], 1))) * _r(o - G.delay(p[C_], 1)) * _r(o - G.delay(p[L_], 1))


@F("alpha_021", "SMA(((CLOSE>DELAY(CLOSE,1))?STD(CLOSE,20):0),20,1)? → 采用流传版: (CLOSE>DELAY(CLOSE,1))?SMA(...)? 判定不确定", 21, "uncertain")
def f021(p):
    c = p[C_]
    x = np.where(c > G.delay(c, 1), G.ts_std(c, 20), 0.0)
    x = np.where(np.isnan(c) | np.isnan(G.delay(c, 1)), np.nan, x)
    return G.sma_nm(x, 20, 1)


@F("alpha_022", "-1*(DELTA(CORR(HIGH,VOLUME,5),5)*RANK(STD(CLOSE,20)))（同 WQ#22）", 10)
def f022(p):
    return -1 * G.delta(G.correlation(p[H_], p[V_], 5), 5) * _r(G.ts_std(p[C_], 20))


@F("alpha_023", "((SUM(HIGH,20)/20)<HIGH)?(-1*DELTA(HIGH,2)):0（同 WQ#23）", 20)
def f023(p):
    return _sp(G.ts_sum(p[H_], 20) / 20 < p[H_], -1 * G.delta(p[H_], 2), 0.0)


@F("alpha_024", "SMA(CLOSE-DELAY(CLOSE,5)? ... → 判定不确定", 6, "uncertain")
def f024(p):
    c = p[C_]
    return G.sma_nm(c - G.delay(c, 5), 5, 1)


@F("alpha_025", "RANK((-1*RET*ADV20*VWAP*(HIGH-CLOSE)))? → 同 WQ#25 变体", 20, "uncertain")
def f025(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r((-1 * p["ret"]) * adv * p[VW_] * (p[H_] - p[C_]))


@F("alpha_026", "SUM(IF(CLOSE<DELAY(CLOSE,1),VOL,0),6)/SUM(VOL,6)*100? → 判定不确定", 6, "uncertain")
def f026(p):
    dn = np.where(p[C_] < G.delay(p[C_], 1), p[V_], 0.0)
    dn = np.where(np.isnan(p[C_]) | np.isnan(G.delay(p[C_], 1)), np.nan, dn)
    return G.sma_nm(_sd(G.ts_sum(dn, 6), G.ts_sum(p[V_], 6)) * 100, 6, 1)


@F("alpha_027", "IF(0.5<RANK(MEAN(CORR(RANK(VOL),RANK(VWAP),6),2)),-1,1)? → 同 WQ#27", 8, "uncertain")
def f027(p):
    x = G.ts_mean(G.correlation(_r(p[V_]), _r(p[VW_]), 6), 2)
    rx = _r(x)
    return np.where(np.isnan(rx), np.nan, np.where(0.5 < rx, -1.0, 1.0))


@F("alpha_028", "SCALE(CORR(ADV20,LOW,5)+(HIGH+LOW)/2-CLOSE)（同 WQ#28）", 5)
def f028(p):
    adv = G.ts_mean(p["amount"], 20)
    return G.scale(G.correlation(adv, p[L_], 5) + (p[H_] + p[L_]) / 2 - p[C_])


@F("alpha_029", "(MIN(PRODUCT(RANK(RANK(SCALE(LOG(SUM(TSMIN(RANK(RANK(-1*RANK(DELTA((CLOSE-1),5)))),2),1)))))),5)+TSRANK(DELAY(-1*RET,6),5))（同 WQ#29）", 11, "uncertain")
def f029(p):
    c = p[C_]
    inner = _r(_r(-1 * _r(G.delta(c - 1, 5))))
    x = G.ts_min(inner, 2)
    x = G.scale(G.log(G.ts_sum(x, 1)))
    x = _r(_r(x))
    x = G.ts_product(x, 1)
    return G.ts_min(x, 5) + G.ts_rank(G.delay(-1 * p["ret"], 6), 5)


@F("alpha_030", "((1-RANK(SIGN(C1)+SIGN(C2)+SIGN(C3)))*SUM(VOLUME,5))/SUM(VOLUME,20)（同 WQ#30）", 20)
def f030(p):
    c = p[C_]
    s = np.sign(c - G.delay(c, 1)) + np.sign(G.delay(c, 1) - G.delay(c, 2)) + np.sign(G.delay(c, 2) - G.delay(c, 3))
    return (1.0 - _r(s)) * G.ts_sum(p[V_], 5) / G.ts_sum(p[V_], 20)


@F("alpha_031", "(RANK(RANK(RANK(DECAY_LINEAR((-1*RANK(RANK(DELTA(CLOSE,10)))),10))))+RANK((-1*DELTA(CLOSE,3))))+SIGN(SCALE(CORR(ADV20,LOW,12)))（同 WQ#31）", 22)
def f031(p):
    c = p[C_]
    dl = G.decay_linear(-1 * _r(_r(G.delta(c, 10))), 10)
    adv = G.ts_mean(p["amount"], 20)
    return _r(_r(_r(dl))) + _r(-1 * G.delta(c, 3)) + np.sign(G.scale(G.correlation(adv, p[L_], 12)))


@F("alpha_032", "SCALE(SUM(CLOSE,7)/7-CLOSE)+20*SCALE(CORR(VWAP,DELAY(CLOSE,5),230))（同 WQ#32）", 230)
def f032(p):
    return G.scale(G.ts_sum(p[C_], 7) / 7 - p[C_]) + 20 * G.scale(
        G.correlation(p[VW_], G.delay(p[C_], 5), 230))


@F("alpha_033", "RANK(-1*(1-(OPEN/CLOSE)))（同 WQ#33）", 1)
def f033(p):
    return _r(p[O_] / p[C_] - 1)


@F("alpha_034", "RANK((1-RANK(STD(RET,2)/STD(RET,5)))+(1-RANK(DELTA(CLOSE,1))))（同 WQ#34）", 6)
def f034(p):
    r = p["ret"]
    return _r(1 - _r(_sd(G.ts_std(r, 2), G.ts_std(r, 5))) + 1 - _r(G.delta(p[C_], 1)))


@F("alpha_035", "((TSRANK(VOLUME,32)*(1-TSRANK(CLOSE+HIGH-LOW,16)))*(1-TSRANK(RET,32)))（同 WQ#35）", 32)
def f035(p):
    return (G.ts_rank(p[V_], 32) * (1 - G.ts_rank(p[C_] + p[H_] - p[L_], 16))
            * (1 - G.ts_rank(p["ret"], 32)))


@F("alpha_036", "((2.21*RANK(CORR(CLOSE-OPEN,DELAY(VOLUME,1),15)))+(0.7*RANK(OPEN-CLOSE)))+(0.73*RANK(TSRANK(DELAY(-1*RET,6),5)))+RANK(ABS(CORR(VWAP,ADV20,6)))+(0.6*RANK((SUM(CLOSE,200)/200-OPEN)*(CLOSE-OPEN)))（同 WQ#36）", 200)
def f036(p):
    o, c = p[O_], p[C_]
    adv = G.ts_mean(p["amount"], 20)
    return (2.21 * _r(G.correlation(c - o, G.delay(p[V_], 1), 15))
            + 0.7 * _r(o - c)
            + 0.73 * _r(G.ts_rank(G.delay(-1 * p["ret"], 6), 5))
            + _r(np.abs(G.correlation(p[VW_], adv, 6)))
            + 0.6 * _r((G.ts_sum(c, 200) / 200 - o) * (c - o)))


@F("alpha_037", "(RANK(CORR(DELAY(OPEN-CLOSE,1),CLOSE,200))+RANK(OPEN-CLOSE))（同 WQ#37）", 200)
def f037(p):
    return _r(G.correlation(G.delay(p[O_] - p[C_], 1), p[C_], 200)) + _r(p[O_] - p[C_])


@F("alpha_038", "((-1*RANK(TSRANK(CLOSE,10)))*RANK(CLOSE/OPEN))（同 WQ#38）", 10)
def f038(p):
    return -1 * _r(G.ts_rank(p[C_], 10)) * _r(_sd(p[C_], p[O_]))


@F("alpha_039", "((-1*RANK(DELTA(CLOSE,7)*(1-RANK(DECAY_LINEAR(VOLUME/ADV20,9))))))*(1+RANK(SUM(RET,250)))（同 WQ#39）", 250)
def f039(p):
    adv = G.ts_mean(p["amount"], 20)
    x = G.delta(p[C_], 7) * (1 - _r(G.decay_linear(p[V_] / adv, 9)))
    return -1 * _r(x) * (1 + _r(G.ts_sum(p["ret"], 250)))


@F("alpha_040", "((-1*RANK(STD(HIGH,10)))*CORR(HIGH,VOLUME,10))（同 WQ#40）", 10)
def f040(p):
    return -1 * _r(G.ts_std(p[H_], 10)) * G.correlation(p[H_], p[V_], 10)


@F("alpha_041", "(((HIGH*LOW)^0.5)-VWAP)（同 WQ#41）", 1)
def f041(p):
    return np.sqrt(p[H_] * p[L_]) - p[VW_]


@F("alpha_042", "(RANK(VWAP-CLOSE)/RANK(VWAP+CLOSE))（同 WQ#42）", 1)
def f042(p):
    return _sd(_r(p[VW_] - p[C_]), _r(p[VW_] + p[C_]))


@F("alpha_043", "(TSRANK(VOLUME/ADV20,20)*TSRANK(-1*DELTA(CLOSE,7),8))（同 WQ#43）", 27)
def f043(p):
    adv = G.ts_mean(p["amount"], 20)
    return G.ts_rank(p[V_] / adv, 20) * G.ts_rank(-1 * G.delta(p[C_], 7), 8)


@F("alpha_044", "-1*CORR(HIGH,RANK(VOLUME),5)（同 WQ#44）", 5)
def f044(p):
    return -1 * G.correlation(p[H_], _r(p[V_]), 5)


@F("alpha_045", "-1*(RANK(MEAN(DELAY(CLOSE,5),20))*CORR(CLOSE,VOLUME,2)*RANK(CORR(SUM(CLOSE,5),SUM(CLOSE,20),2)))（同 WQ#45）", 24)
def f045(p):
    c = p[C_]
    return -1 * _r(G.ts_mean(G.delay(c, 5), 20)) * G.correlation(c, p[V_], 2) \
        * _r(G.correlation(G.ts_sum(c, 5), G.ts_sum(c, 20), 2))


@F("alpha_046", "(0.25<SLOPE_DIFF)?-1:((SLOPE_DIFF<0)?1:DELAY(CLOSE,1)-CLOSE)，SLOPE_DIFF=(C20-C10)/10-(C10-C)/10（同 WQ#46）", 21)
def f046(p):
    c = p[C_]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(0.25 < cond, -1.0, _sp(cond < 0, 1.0, G.delay(c, 1) - c))


@F("alpha_047", "((((RANK(1/CLOSE)*VOLUME)/ADV20)*((HIGH*RANK(HIGH-CLOSE))/(SUM(HIGH,5)/5)))-RANK(VWAP-DELAY(VWAP,5)))（同 WQ#47）", 24)
def f047(p):
    adv = G.ts_mean(p["amount"], 20)
    h = p[H_]
    return (_r(_sd(1.0, p[C_])) * p[V_] / adv) * (h * _r(h - p[C_]) / (G.ts_sum(h, 5) / 5)) \
        - _r(p[VW_] - G.delay(p[VW_], 5))


@F("alpha_048", "(INDNEUTRALIZE...) → 二段统一申万一级: INDN(CORR(D1,DD1,250)*D1/CLOSE)/SUM((D1/DELAY(CLOSE,1))^2,250)（同 WQ#48）", 250)
def f048(p):
    d1 = G.delta(p[C_], 1)
    x = G.correlation(d1, G.delta(G.delay(p[C_], 1), 1), 250) * d1 / p[C_]
    den = G.ts_sum((d1 / G.delay(p[C_], 1)) ** 2, 250)
    return _sd(G.indneutralize(x, p.ind), den)


@F("alpha_049", "(SLOPE_DIFF<-0.1)?1:(DELAY(CLOSE,1)-CLOSE)（同 WQ#49）", 21)
def f049(p):
    c = p[C_]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(cond < -0.1, 1.0, G.delay(c, 1) - c)


@F("alpha_050", "-1*TSMAX(RANK(CORR(RANK(VOLUME),RANK(VWAP),5)),5)（同 WQ#50）", 9)
def f050(p):
    return -1 * G.ts_max(_r(G.correlation(_r(p[V_]), _r(p[VW_]), 5)), 5)


@F("alpha_051", "(SLOPE_DIFF<-0.05)?1:(-1*(CLOSE-DELAY(CLOSE,1)))（同 WQ#51）", 21)
def f051(p):
    c = p[C_]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(cond < -0.05, 1.0, -1 * (c - G.delay(c, 1)))


@F("alpha_052", "((-1*TSMIN(LOW,5)+DELAY(TSMIN(LOW,5),5))*RANK((SUM(RET,240)-SUM(RET,20))/220))*TSRANK(VOLUME,5)（同 WQ#52）", 240)
def f052(p):
    term = -1 * G.ts_min(p[L_], 5) + G.delay(G.ts_min(p[L_], 5), 5)
    return term * _r((G.ts_sum(p["ret"], 240) - G.ts_sum(p["ret"], 20)) / 220) * G.ts_rank(p[V_], 5)


@F("alpha_053", "-1*DELTA(((CLOSE-LOW)-(HIGH-CLOSE))/(CLOSE-LOW),9)（同 WQ#53）", 10)
def f053(p):
    x = _sd((p[C_] - p[L_]) - (p[H_] - p[C_]), p[C_] - p[L_])
    return -1 * G.delta(x, 9)


@F("alpha_054", "((-1*((LOW-CLOSE)*(OPEN^5)))/((LOW-HIGH)*(CLOSE^5)))（同 WQ#54）", 1)
def f054(p):
    return -1 * _sd((p[L_] - p[C_]) * p[O_] ** 5, (p[L_] - p[H_]) * p[C_] ** 5)


@F("alpha_055", "-1*CORR(RANK((CLOSE-TSMIN(LOW,12))/(TSMAX(HIGH,12)-TSMIN(LOW,12))),RANK(VOLUME),6)（同 WQ#55）", 18)
def f055(p):
    x = _sd(p[C_] - G.ts_min(p[L_], 12), G.ts_max(p[H_], 12) - G.ts_min(p[L_], 12))
    return -1 * G.correlation(_r(x), _r(p[V_]), 6)


@F("alpha_056", "(0-(1*(RANK(SUM(RET,10)/SUM(SUM(RET,2),3))*RANK(RET*CAP))))（同 WQ#56）", 10)
def f056(p):
    r = p["ret"]
    t1 = _sd(G.ts_sum(r, 10), G.ts_sum(G.ts_sum(r, 2), 3))
    return -1 * (_r(t1) * _r(r * p["cap"]))


@F("alpha_057", "(0-(1*((CLOSE-VWAP)/DECAY_LINEAR(RANK(TSARGMAX(CLOSE,30)),2))))（同 WQ#57）", 30)
def f057(p):
    den = G.decay_linear(_r(G.ts_argmax(p[C_], 30)), 2)
    return -1 * _sd(p[C_] - p[VW_], den)


@F("alpha_058", "-1*TSRANK(DECAY_LINEAR(CORR(INDN(VWAP),VOLUME,4),8),6)（同 WQ#58）", 12)
def f058(p):
    x = G.indneutralize(p[VW_], p.ind)
    return -1 * G.ts_rank(G.decay_linear(G.correlation(x, p[V_], 4), 8), 6)


@F("alpha_059", "-1*TSRANK(DECAY_LINEAR(CORR(INDN(VWAP),VOLUME,4),16),8)（同 WQ#59）", 20)
def f059(p):
    x = G.indneutralize(p[VW_], p.ind)
    return -1 * G.ts_rank(G.decay_linear(G.correlation(x, p[V_], 4), 16), 8)


@F("alpha_060", "(0-(1*((2*SCALE(RANK(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME)))-SCALE(RANK(TSARGMAX(CLOSE,10))))))（同 WQ#60）", 10)
def f060(p):
    s1 = G.scale(_r(_sd((p[C_] - p[L_]) - (p[H_] - p[C_]), p[H_] - p[L_]) * p[V_]))
    s2 = G.scale(_r(G.ts_argmax(p[C_], 10)))
    return -1 * (2 * s1 - s2)


@F("alpha_061", "(RANK(VWAP-TSMIN(VWAP,16))<RANK(CORR(VWAP,ADV180,18)))（同 WQ#61）", 198)
def f061(p):
    adv = G.ts_mean(p["amount"], 180)
    return _b(_r(p[VW_] - G.ts_min(p[VW_], 16)) < _r(G.correlation(p[VW_], adv, 18)))


@F("alpha_062", "((RANK(CORR(VWAP,SUM(ADV20,22),10))<RANK((RANK(OPEN)+RANK(OPEN))<(RANK((HIGH+LOW)/2)+RANK(HIGH))))*-1)（同 WQ#62）", 32)
def f062(p):
    adv = G.ts_mean(p["amount"], 20)
    left = _r(G.correlation(p[VW_], G.ts_sum(adv, 22), 10))
    right = _r(_b(_r(p[O_]) + _r(p[O_]) < _r((p[H_] + p[L_]) / 2) + _r(p[H_])))
    return -1 * _b(left < right)


@F("alpha_063", "SMA(MAX(0? → 采用同 WQ#63 的行业版", 51, "uncertain")
def f063(p):
    x = G.indneutralize(p[C_], p.ind)
    d1 = _r(G.decay_linear(G.delta(x, 2), 8))
    adv = G.ts_mean(p["amount"], 180)
    d2 = _r(G.decay_linear(G.correlation(0.318108 * p[VW_] + (1 - 0.318108) * p[O_],
                                          G.ts_sum(adv, 37), 14), 12))
    return -1 * (d1 - d2)


@F("alpha_064", "((RANK(CORR(SUM(OPEN*0.178+LOW*0.822,13),SUM(ADV120,13),17)))<RANK(DELTA((HIGH+LOW)/2*0.178+VWAP*0.822,5)))*-1（同 WQ#64）", 30)
def f064(p):
    adv = G.ts_mean(p["amount"], 120)
    a = _r(G.correlation(G.ts_sum(0.178404 * p[O_] + (1 - 0.178404) * p[L_], 13),
                          G.ts_sum(adv, 13), 17))
    x = 0.178404 * (p[H_] + p[L_]) / 2 + (1 - 0.178404) * p[VW_]
    return -1 * _b(a < _r(G.delta(x, 5)))


@F("alpha_065", "((RANK(CORR(OPEN*0.008+VWAP*0.992,SUM(ADV60,9),6)))<RANK(OPEN-TSMIN(OPEN,14)))*-1（同 WQ#65）", 23)
def f065(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(G.correlation(0.00817205 * p[O_] + (1 - 0.00817205) * p[VW_],
                          G.ts_sum(adv, 9), 6))
    return -1 * _b(a < _r(p[O_] - G.ts_min(p[O_], 14)))


@F("alpha_066", "((RANK(DECAY_LINEAR(DELTA(VWAP,5),7))+TSRANK(DECAY_LINEAR((LOW-VWAP)/(OPEN-(HIGH+LOW)/2),11),11))*-1)（同 WQ#66）", 17)
def f066(p):
    hl2 = (p[H_] + p[L_]) / 2
    inner = _sd(p[L_] - p[VW_], p[O_] - hl2)
    return -1 * (_r(G.decay_linear(G.delta(p[VW_], 5), 7))
                 + G.ts_rank(G.decay_linear(inner, 11), 11))


@F("alpha_067", "((RANK(HIGH-TSMIN(HIGH,2))^RANK(CORR(INDN(VWAP),INDN(ADV20),6)))*-1)（同 WQ#67）", 26)
def f067(p):
    adv = G.ts_mean(p["amount"], 20)
    corr = G.correlation(G.indneutralize(p[VW_], p.ind), G.indneutralize(adv, p.ind), 6)
    return -1 * G.safe_pow(_r(p[H_] - G.ts_min(p[H_], 2)), _r(corr))


@F("alpha_068", "((TSRANK(CORR(RANK(HIGH),RANK(ADV15),9),14)<RANK(DELTA(CLOSE*0.518+LOW*0.482,2)))*-1)（同 WQ#68）", 23)
def f068(p):
    adv = G.ts_mean(p["amount"], 15)
    a = G.ts_rank(G.correlation(_r(p[H_]), _r(adv), 9), 14)
    x = 0.518371 * p[C_] + (1 - 0.518371) * p[L_]
    return -1 * _b(a < _r(G.delta(x, 2)))


@F("alpha_069", "((RANK(TSMAX(DELTA(INDN(VWAP),4),5))^TSRANK(CORR(CLOSE*0.491+VWAP*0.509,ADV20,5),9))*-1)（同 WQ#69）", 14)
def f069(p):
    adv = G.ts_mean(p["amount"], 20)
    x = G.indneutralize(p[VW_], p.ind)
    a = _r(G.ts_max(G.delta(x, 4), 5))
    b = G.ts_rank(G.correlation(0.490655 * p[C_] + (1 - 0.490655) * p[VW_], adv, 5), 9)
    return -1 * G.safe_pow(a, b)


@F("alpha_070", "((RANK(DELTA(VWAP,2))^TSRANK(CORR(INDN(CLOSE),ADV50,18),18))*-1)（同 WQ#70）", 68)
def f070(p):
    adv = G.ts_mean(p["amount"], 50)
    x = G.indneutralize(p[C_], p.ind)
    a = _r(G.delta(p[VW_], 2))
    b = G.ts_rank(G.correlation(x, adv, 18), 18)
    return -1 * G.safe_pow(a, b)


@F("alpha_071", "MAX(TSRANK(DECAY_LINEAR(CORR(TSRANK(CLOSE,3),TSRANK(ADV180,12),18),4),16),TSRANK(DECAY_LINEAR((RANK(LOW+OPEN-(VWAP+VWAP))^2),16),4))（同 WQ#71）", 34)
def f071(p):
    adv = G.ts_mean(p["amount"], 180)
    d1 = G.ts_rank(G.decay_linear(G.correlation(G.ts_rank(p[C_], 3),
                                                 G.ts_rank(adv, 12), 18), 4), 16)
    d2 = G.ts_rank(G.decay_linear(_r(p[L_] + p[O_] - (p[VW_] + p[VW_])) ** 2, 16), 4)
    return np.maximum(d1, d2)


@F("alpha_072", "(RANK(DECAY_LINEAR(CORR((HIGH+LOW)/2,ADV40,9),10))/RANK(DECAY_LINEAR(CORR(TSRANK(VWAP,4),TSRANK(VOLUME,19),7),3)))（同 WQ#72）", 19)
def f072(p):
    adv = G.ts_mean(p["amount"], 40)
    a = _r(G.decay_linear(G.correlation((p[H_] + p[L_]) / 2, adv, 9), 10))
    b = _r(G.decay_linear(G.correlation(G.ts_rank(p[VW_], 4), G.ts_rank(p[V_], 19), 7), 3))
    return _sd(a, b)


@F("alpha_073", "(MAX(RANK(DECAY_LINEAR(DELTA(VWAP,6),3)),TSRANK(DECAY_LINEAR((-1*DELTA(OPEN*0.147+LOW*0.853,3)/(OPEN*0.147+LOW*0.853)),3),17))*-1)（同 WQ#73）", 20)
def f073(p):
    a = _r(G.decay_linear(G.delta(p[VW_], 6), 3))
    x = 0.147155 * p[O_] + (1 - 0.147155) * p[L_]
    b = G.ts_rank(G.decay_linear(-1 * _sd(G.delta(x, 3), x), 3), 17)
    return -1 * np.maximum(a, b)


@F("alpha_074", "((RANK(CORR(CLOSE,SUM(ADV30,37),15)))<RANK(CORR(RANK(HIGH*0.026+VWAP*0.974),RANK(VOLUME),11)))*-1（同 WQ#74）", 52)
def f074(p):
    adv = G.ts_mean(p["amount"], 30)
    a = _r(G.correlation(p[C_], G.ts_sum(adv, 37), 15))
    x = _r(0.0261661 * p[H_] + (1 - 0.0261661) * p[VW_])
    return -1 * _b(a < _r(G.correlation(x, _r(p[V_]), 11)))


@F("alpha_075", "(RANK(CORR(VWAP,VOLUME,4))<RANK(CORR(RANK(LOW),RANK(ADV50),12)))（同 WQ#75）", 62)
def f075(p):
    adv = G.ts_mean(p["amount"], 50)
    return _b(_r(G.correlation(p[VW_], p[V_], 4))
              < _r(G.correlation(_r(p[L_]), _r(adv), 12)))


@F("alpha_076", "(MAX(RANK(DECAY_LINEAR(DELTA(VWAP,2),12)),TSRANK(DECAY_LINEAR(TSRANK(CORR(INDN(LOW),ADV81,8),20),17),19))*-1)（同 WQ#76）", 44)
def f076(p):
    adv = G.ts_mean(p["amount"], 81)
    a = _r(G.decay_linear(G.delta(p[VW_], 2), 12))
    x = G.indneutralize(p[L_], p.ind)
    b = G.ts_rank(G.decay_linear(G.ts_rank(G.correlation(x, adv, 8), 20), 17), 19)
    return -1 * np.maximum(a, b)


@F("alpha_077", "MIN(RANK(DECAY_LINEAR(((HIGH+LOW)/2+HIGH)-(VWAP+HIGH),20)),RANK(DECAY_LINEAR(CORR((HIGH+LOW)/2,ADV40,3),6)))（同 WQ#77）", 26)
def f077(p):
    hl2 = (p[H_] + p[L_]) / 2
    adv = G.ts_mean(p["amount"], 40)
    a = _r(G.decay_linear(hl2 + p[H_] - (p[VW_] + p[H_]), 20))
    b = _r(G.decay_linear(G.correlation(hl2, adv, 3), 6))
    return np.minimum(a, b)


@F("alpha_078", "(RANK(CORR(SUM(LOW*0.352+VWAP*0.648,20),SUM(ADV40,20),7))^RANK(CORR(RANK(VWAP),RANK(VOLUME),6)))（同 WQ#78）", 27)
def f078(p):
    adv = G.ts_mean(p["amount"], 40)
    a = _r(G.correlation(G.ts_sum(0.352233 * p[L_] + (1 - 0.352233) * p[VW_], 20),
                          G.ts_sum(adv, 20), 7))
    b = _r(G.correlation(_r(p[VW_]), _r(p[V_]), 6))
    return G.safe_pow(a, b)


@F("alpha_079", "(RANK(DELTA(INDN(CLOSE*0.607+OPEN*0.393),2))<RANK(CORR(TSRANK(VWAP,4),TSRANK(ADV150,9),15)))（同 WQ#79）", 24)
def f079(p):
    adv = G.ts_mean(p["amount"], 150)
    x = G.indneutralize(0.60733 * p[C_] + (1 - 0.60733) * p[O_], p.ind)
    a = _r(G.delta(x, 2))
    b = _r(G.correlation(G.ts_rank(p[VW_], 4), G.ts_rank(adv, 9), 15))
    return _b(a < b)


@F("alpha_080", "((RANK(SIGN(DELTA(INDN(OPEN*0.868+HIGH*0.132),5)))^TSRANK(CORR(HIGH,ADV10,5),6))*-1)（同 WQ#80）", 17)
def f080(p):
    adv = G.ts_mean(p["amount"], 10)
    x = G.indneutralize(0.868128 * p[O_] + (1 - 0.868128) * p[H_], p.ind)
    a = _r(np.sign(G.delta(x, 5)))
    b = G.ts_rank(G.correlation(p[H_], adv, 5), 6)
    return -1 * G.safe_pow(a, b)


@F("alpha_081", "((RANK(LOG(PRODUCT(RANK(RANK(CORR(VWAP,SUM(ADV10,49),8))^4)),15)))<RANK(CORR(RANK(VWAP),RANK(VOLUME),5)))*-1（同 WQ#81）", 64)
def f081(p):
    adv = G.ts_mean(p["amount"], 10)
    c = G.correlation(p[VW_], G.ts_sum(adv, 49), 8)
    x = G.ts_product(_r(_r(c) ** 4), 15)
    a = _r(G.log(x))
    b = _r(G.correlation(_r(p[VW_]), _r(p[V_]), 5))
    return -1 * _b(a < b)


@F("alpha_082", "(MIN(RANK(DECAY_LINEAR(DELTA(OPEN,2),15)),TSRANK(DECAY_LINEAR(CORR(INDN(VOLUME),OPEN,17),7),13))*-1)（同 WQ#82）", 34)
def f082(p):
    a = _r(G.decay_linear(G.delta(p[O_], 2), 15))
    x = G.indneutralize(p[V_], p.ind)
    b = G.ts_rank(G.decay_linear(G.correlation(x, p[O_], 17), 7), 13)
    return -1 * np.minimum(a, b)


@F("alpha_083", "((RANK(DELAY((HIGH-LOW)/(SUM(CLOSE,5)/5),3))*RANK(RANK(VOLUME)))/(((HIGH-LOW)/(SUM(CLOSE,5)/5))/(VWAP-CLOSE)))（同 WQ#83）", 7)
def f083(p):
    x = _sd(p[H_] - p[L_], G.ts_sum(p[C_], 5) / 5)
    return _sd(_r(G.delay(x, 3)) * _r(_r(p[V_])), _sd(x, p[VW_] - p[C_]))


@F("alpha_084", "SIGNEDPOWER(TSRANK(VWAP-TSMAX(VWAP,15),20),DELTA(CLOSE,6))（同 WQ#84）", 26)
def f084(p):
    return G.signedpower(np.clip(G.ts_rank(p[VW_] - G.ts_max(p[VW_], 15), 20), 1e-6, None),
                         np.clip(G.delta(p[C_], 6), -50, 50))


@F("alpha_085", "(RANK(CORR(HIGH*0.877+CLOSE*0.123,ADV30,10))^RANK(CORR(TSRANK((HIGH+LOW)/2,4),TSRANK(VOLUME,10),7)))（同 WQ#85）", 20)
def f085(p):
    adv = G.ts_mean(p["amount"], 30)
    a = _r(G.correlation(0.876703 * p[H_] + (1 - 0.876703) * p[C_], adv, 10))
    b = _r(G.correlation(G.ts_rank((p[H_] + p[L_]) / 2, 4), G.ts_rank(p[V_], 10), 7))
    return G.safe_pow(a, b)


@F("alpha_086", "((TSRANK(CORR(CLOSE,SUM(ADV20,15),6),20)<RANK((OPEN+CLOSE)-(VWAP+OPEN)))*-1)（同 WQ#86）", 41)
def f086(p):
    adv = G.ts_mean(p["amount"], 20)
    a = G.ts_rank(G.correlation(p[C_], G.ts_sum(adv, 15), 6), 20)
    return -1 * _b(a < _r(p[O_] + p[C_] - (p[VW_] + p[O_])))


@F("alpha_087", "(MAX(RANK(DECAY_LINEAR(DELTA(CLOSE*0.370+VWAP*0.630,3),3)),TSRANK(DECAY_LINEAR(ABS(CORR(INDN(ADV81),CLOSE,13)),5),14))*-1)（同 WQ#87）", 33)
def f087(p):
    adv = G.ts_mean(p["amount"], 81)
    x = 0.369701 * p[C_] + (1 - 0.369701) * p[VW_]
    a = _r(G.decay_linear(G.delta(x, 3), 3))
    b = G.ts_rank(G.decay_linear(np.abs(G.correlation(G.indneutralize(adv, p.ind), p[C_], 13)), 5), 14)
    return -1 * np.maximum(a, b)


@F("alpha_088", "MIN(RANK(DECAY_LINEAR((RANK(OPEN)+RANK(LOW))-(RANK(HIGH)+RANK(CLOSE)),8)),TSRANK(DECAY_LINEAR(CORR(TSRANK(CLOSE,8),TSRANK(ADV60,21),8),7),3))（同 WQ#88）", 29)
def f088(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(G.decay_linear(_r(p[O_]) + _r(p[L_]) - (_r(p[H_]) + _r(p[C_])), 8))
    b = G.ts_rank(G.decay_linear(G.correlation(G.ts_rank(p[C_], 8), G.ts_rank(adv, 21), 8), 7), 3)
    return np.minimum(a, b)


@F("alpha_089", "(TSRANK(DECAY_LINEAR(CORR(LOW,ADV10,7),6),4)-TSRANK(DECAY_LINEAR(DELTA(INDN(VWAP),4),10),15))（同 WQ#89）", 25)
def f089(p):
    adv = G.ts_mean(p["amount"], 10)
    a = G.ts_rank(G.decay_linear(G.correlation(p[L_], adv, 7), 6), 4)
    x = G.indneutralize(p[VW_], p.ind)
    b = G.ts_rank(G.decay_linear(G.delta(x, 4), 10), 15)
    return a - b


@F("alpha_090", "((RANK(CLOSE-TSMAX(CLOSE,5))^TSRANK(CORR(INDN(ADV40),LOW,5),3))*-1)（同 WQ#90）", 43)
def f090(p):
    adv = G.ts_mean(p["amount"], 40)
    a = _r(p[C_] - G.ts_max(p[C_], 5))
    b = G.ts_rank(G.correlation(G.indneutralize(adv, p.ind), p[L_], 5), 3)
    return -1 * G.safe_pow(a, b)


@F("alpha_091", "((TSRANK(DECAY_LINEAR(DECAY_LINEAR(CORR(INDN(CLOSE),VOLUME,10),16),4),5)-RANK(DECAY_LINEAR(CORR(VWAP,ADV30,4),3)))*-1)（同 WQ#91）", 30)
def f091(p):
    adv = G.ts_mean(p["amount"], 30)
    x = G.indneutralize(p[C_], p.ind)
    a = G.ts_rank(G.decay_linear(G.decay_linear(G.correlation(x, p[V_], 10), 16), 4), 5)
    b = _r(G.decay_linear(G.correlation(p[VW_], adv, 4), 3))
    return -1 * (a - b)


@F("alpha_092", "MIN(TSRANK(DECAY_LINEAR(((HIGH+LOW)/2+CLOSE)<(LOW+OPEN),15),19),TSRANK(DECAY_LINEAR(CORR(RANK(LOW),RANK(ADV30),8),7),7))（同 WQ#92）", 34)
def f092(p):
    adv = G.ts_mean(p["amount"], 30)
    a = G.ts_rank(G.decay_linear(_b((p[H_] + p[L_]) / 2 + p[C_] < p[L_] + p[O_]), 15), 19)
    b = G.ts_rank(G.decay_linear(G.correlation(_r(p[L_]), _r(adv), 8), 7), 7)
    return np.minimum(a, b)


@F("alpha_093", "(TSRANK(DECAY_LINEAR(CORR(INDN(VWAP),ADV81,17),20),8)/RANK(DECAY_LINEAR(DELTA(CLOSE*0.524+VWAP*0.476,4),16)))（同 WQ#93）", 37)
def f093(p):
    adv = G.ts_mean(p["amount"], 81)
    a = G.ts_rank(G.decay_linear(G.correlation(G.indneutralize(p[VW_], p.ind), adv, 17), 20), 8)
    y = 0.524434 * p[C_] + (1 - 0.524434) * p[VW_]
    b = _r(G.decay_linear(G.delta(y, 4), 16))
    return _sd(a, b)


@F("alpha_094", "((RANK(VWAP-TSMIN(VWAP,12))^TSRANK(CORR(TSRANK(VWAP,20),TSRANK(ADV60,4),18),3))*-1)（同 WQ#94）", 38)
def f094(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(p[VW_] - G.ts_min(p[VW_], 12))
    b = G.ts_rank(G.correlation(G.ts_rank(p[VW_], 20), G.ts_rank(adv, 4), 18), 3)
    return -1 * G.safe_pow(a, b)


@F("alpha_095", "(RANK(OPEN-TSMIN(OPEN,12))<TSRANK((RANK(CORR(SUM((HIGH+LOW)/2,19),SUM(ADV40,19),13))^5),12))（同 WQ#95）", 32)
def f095(p):
    adv = G.ts_mean(p["amount"], 40)
    a = _r(p[O_] - G.ts_min(p[O_], 12))
    b = G.ts_rank(_r(G.correlation(G.ts_sum((p[H_] + p[L_]) / 2, 19),
                                    G.ts_sum(adv, 19), 13)) ** 5, 12)
    return _b(a < b)


@F("alpha_096", "MAX(TSRANK(DECAY_LINEAR(CORR(RANK(VWAP),RANK(VOLUME),4),4),8),TSRANK(DECAY_LINEAR(TSARGMAX(CORR(TSRANK(CLOSE,7),TSRANK(ADV60,4),4),13),14),13))*-1（同 WQ#96）", 23)
def f096(p):
    adv = G.ts_mean(p["amount"], 60)
    a = G.ts_rank(G.decay_linear(G.correlation(_r(p[VW_]), _r(p[V_]), 4), 4), 8)
    b = G.ts_rank(G.decay_linear(G.ts_argmax(G.correlation(G.ts_rank(p[C_], 7),
                                                           G.ts_rank(adv, 4), 4), 13), 14), 13)
    return -1 * np.maximum(a, b)


@F("alpha_097", "((RANK(DECAY_LINEAR(DELTA(INDN(LOW*0.721+VWAP*0.279),4),20))-TSRANK(DECAY_LINEAR(TSRANK(CORR(TSRANK(LOW,8),TSRANK(ADV60,17),5),19),16),7))*-1)（同 WQ#97）", 36)
def f097(p):
    adv = G.ts_mean(p["amount"], 60)
    x = 0.721001 * p[L_] + (1 - 0.721001) * p[VW_]
    a = _r(G.decay_linear(G.delta(G.indneutralize(x, p.ind), 4), 20))
    b = G.ts_rank(G.decay_linear(G.ts_rank(G.correlation(G.ts_rank(p[L_], 8),
                                                          G.ts_rank(adv, 17), 5), 19), 16), 7)
    return -1 * (a - b)


@F("alpha_098", "(RANK(DECAY_LINEAR(CORR(VWAP,SUM(ADV5,26),5),7))-RANK(DECAY_LINEAR(TSRANK(TSARGMIN(CORR(RANK(OPEN),RANK(ADV15),21),9),7),8)))（同 WQ#98）", 32)
def f098(p):
    adv5 = G.ts_mean(p["amount"], 5)
    adv15 = G.ts_mean(p["amount"], 15)
    a = _r(G.decay_linear(G.correlation(p[VW_], G.ts_sum(adv5, 26), 5), 7))
    b = _r(G.decay_linear(G.ts_rank(G.ts_argmin(G.correlation(_r(p[O_]), _r(adv15), 21), 9), 7), 8))
    return a - b


@F("alpha_099", "((RANK(CORR(SUM((HIGH+LOW)/2,20),SUM(ADV60,20),9)))<RANK(CORR(LOW,VOLUME,6)))*-1（同 WQ#99）", 29)
def f099(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(G.correlation(G.ts_sum((p[H_] + p[L_]) / 2, 20), G.ts_sum(adv, 20), 9))
    return -1 * _b(a < _r(G.correlation(p[L_], p[V_], 6)))


@F("alpha_100", "(0-(1*(((1.5*SCALE(INDN(INDN(RANK(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME)))))-SCALE(INDN(CORR(CLOSE,RANK(ADV20),5)-RANK(TSARGMIN(CLOSE,30)))))*(VOLUME/ADV20))))（同 WQ#100）", 35)
def f100(p):
    adv = G.ts_mean(p["amount"], 20)
    tmprank = _r(_sd((p[C_] - p[L_]) - (p[H_] - p[C_]), p[H_] - p[L_]) * p[V_])
    ind1 = G.indneutralize(tmprank, p.ind)
    ind2 = G.indneutralize(ind1, p.ind)
    x = G.correlation(p[C_], _r(adv), 5) - _r(G.ts_argmin(p[C_], 30))
    ind3 = G.indneutralize(x, p.ind)
    return -(1.5 * G.scale(ind2) - G.scale(ind3)) * (p[V_] / adv)


@F("alpha_101", "((CLOSE-OPEN)/((HIGH-LOW)+0.001))（同 WQ#101）", 1)
def f101(p):
    return _sd(p[C_] - p[O_], (p[H_] - p[L_]) + 0.001)


# ---- 102 及以后为 GTJA 自有编号（与 WQ 无对应），置信度整体下降 ----
@F("alpha_102", "SMA(MAX(VOLUME-DELAY(VOLUME,1),0),6,1)/SMA(MAX(DELAY(VOLUME,1)-VOLUME,0),6,1)*100? → 量能 RSI 类", 7, "uncertain")
def f102(p):
    d = p[V_] - G.delay(p[V_], 1)
    up = G.sma_nm(np.maximum(d, 0), 6, 1)
    dn = G.sma_nm(np.maximum(-d, 0), 6, 1)
    return _sd(up, dn) * 100


@F("alpha_103", "((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)? → 判定不确定", 1, "uncertain")
def f103(p):
    return _sd((p[C_] - p[L_]) - (p[H_] - p[C_]), p[H_] - p[L_])


@F("alpha_104", "(-1*DELTA(STD(CLOSE,10),3))? → 判定不确定", 13, "uncertain")
def f104(p):
    return -1 * G.delta(G.ts_std(p[C_], 10), 3)


@F("alpha_105", "(-1*CORR(RANK(OPEN),RANK(VOLUME),10))? → 同 WQ#3", 10)
def f105(p):
    return -1 * G.correlation(_r(p[O_]), _r(p[V_]), 10)


@F("alpha_106", "CLOSE-DELAY(CLOSE,20)? → 简单动量，判定不确定", 20, "uncertain")
def f106(p):
    return p[C_] - G.delay(p[C_], 20)


@F("alpha_107", "(-1*RANK(OPEN-DELAY(CLOSE,1)))? → 隔夜跳空反转", 1)
def f107(p):
    return -1 * _r(p[O_] - G.delay(p[C_], 1))


@F("alpha_108", "RANK(HIGH-LOW)*(RANK(CLOSE-OPEN)-0.5)? → 判定不确定", 1, "uncertain")
def f108(p):
    return _r(p[H_] - p[L_]) * (_r(p[C_] - p[O_]) - 0.5)


@F("alpha_109", "SMA(HIGH-LOW,10,1)/SMA(SMA(HIGH-LOW,10,1),10,1)? → 波动比，判定不确定", 20, "uncertain")
def f109(p):
    x = G.sma_nm(p[H_] - p[L_], 10, 1)
    return _sd(x, G.sma_nm(x, 10, 1))


@F("alpha_110", "SUM(MAX(0,HIGH-DELAY(CLOSE,1)),20)/SUM(MAX(0,DELAY(CLOSE,1)-LOW),20)? → 判定不确定", 21, "uncertain")
def f110(p):
    c1 = G.delay(p[C_], 1)
    up = G.ts_sum(np.maximum(p[H_] - c1, 0), 20)
    dn = G.ts_sum(np.maximum(c1 - p[L_], 0), 20)
    return _sd(up, dn)


@F("alpha_111", "SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),11,2)-SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),4,2)? → CLV 量能差，判定不确定", 11, "uncertain")
def f111(p):
    clv = p[V_] * _sd((p[C_] - p[L_]) - (p[H_] - p[C_]), p[H_] - p[L_])
    return G.sma_nm(clv, 11, 2) - G.sma_nm(clv, 4, 2)


@F("alpha_112", "(SUM(CLOSE>DELAY(CLOSE,1),12)/12-SUM(CLOSE<DELAY(CLOSE,1),12)/12)? → 涨跌天数差", 12, "uncertain")
def f112(p):
    up = _b(p[C_] > G.delay(p[C_], 1))
    dn = _b(p[C_] < G.delay(p[C_], 1))
    return G.ts_sum(up, 12) / 12 - G.ts_sum(dn, 12) / 12


@F("alpha_113", "-1*RANK(SUM(DELAY(CLOSE,1)? ... → 判定不确定", 20, "uncertain")
def f113(p):
    return -1 * _r(G.ts_rank(p[C_], 12)) * G.ts_rank(p[V_], 12)


@F("alpha_114", "RANK(DELAY((HIGH-LOW)/(SUM(CLOSE,5)/5),3))*RANK(RANK(VOL))/((HIGH-LOW)/(SUM(CLOSE,5)/5))/(VWAP-CLOSE)? → 同 WQ#83", 7)
def f114(p):
    return f083(p)


@F("alpha_115", "RANK(CORR(HIGH*0.9+CLOSE*0.1? ... → 同 WQ#85 类", 20, "uncertain")
def f115(p):
    adv = G.ts_mean(p["amount"], 30)
    a = _r(G.correlation(0.876703 * p[H_] + (1 - 0.876703) * p[C_], adv, 10))
    b = _r(G.correlation(G.ts_rank((p[H_] + p[L_]) / 2, 4), G.ts_rank(p[V_], 10), 7))
    return G.safe_pow(a, b)


@F("alpha_116", "RANK(CORR(RANK(VWAP)-RANK(VOLUME)? ... → 判定不确定", 5, "uncertain")
def f116(p):
    return G.correlation(_r(p[VW_]) - _r(p[V_]), _r(p["ret"]), 5)


@F("alpha_117", "RANK(TSRANK(VOLUME,32))*(1-RANK(CLOSE+HIGH-LOW? ... → 同 WQ#35 类", 32, "uncertain")
def f117(p):
    return (G.ts_rank(p[V_], 32) * (1 - G.ts_rank(p[C_] + p[H_] - p[L_], 16))
            * (1 - G.ts_rank(p["ret"], 32)))


@F("alpha_118", "SUM(HIGH-OPEN,20)/SUM(OPEN-LOW,20)*100? → 上影/下影比，判定不确定", 20, "uncertain")
def f118(p):
    return _sd(G.ts_sum(p[H_] - p[O_], 20), G.ts_sum(p[O_] - p[L_], 20)) * 100


@F("alpha_119", "RANK(DELAY(RET,1))^RANK(CORR(OPEN,VOLUME,10))? → 判定不确定", 11, "uncertain")
def f119(p):
    return G.safe_pow(_r(G.delay(p["ret"], 1)), _r(G.correlation(p[O_], p[V_], 10)))


@F("alpha_120", "RANK(VWAP-CLOSE)^2? → 判定不确定", 1, "uncertain")
def f120(p):
    return _r(p[VW_] - p[C_]) ** 2


@F("alpha_121", "RANK((VWAP-MIN(VWAP,12)))^RANK(CORR(VWAP? ... → 同 WQ#94 类", 38, "uncertain")
def f121(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(p[VW_] - G.ts_min(p[VW_], 12))
    b = G.ts_rank(G.correlation(G.ts_rank(p[VW_], 20), G.ts_rank(adv, 4), 18), 3)
    return -1 * G.safe_pow(a, b)


@F("alpha_122", "SMA(((SMA(VOL,3,1)/SUM(VOL? ... → 复杂递推，判定不确定", 20, "uncertain")
def f122(p):
    s1 = G.sma_nm(p[V_], 3, 1)
    s2 = G.sma_nm(p[V_], 6, 1)
    s3 = G.sma_nm(p[V_], 12, 1)
    return -1 * (_sd(s1, s2) + _sd(s1, s3) - 1)


@F("alpha_123", "((RANK(CORR(SUM((HIGH+LOW)/2,20),SUM(ADV60,20),9))<RANK(CORR(LOW,VOLUME,6)))?-1:1)? → 同 WQ#99 布尔版", 29)
def f123(p):
    adv = G.ts_mean(p["amount"], 60)
    a = _r(G.correlation(G.ts_sum((p[H_] + p[L_]) / 2, 20), G.ts_sum(adv, 20), 9))
    b = _r(G.correlation(p[L_], p[V_], 6))
    return np.where(a < b, -1.0, 1.0)


@F("alpha_124", "(CLOSE-VWAP)/STD(CLOSE,20)? → 判定不确定", 20, "uncertain")
def f124(p):
    return _sd(p[C_] - p[VW_], G.ts_std(p[C_], 20))


@F("alpha_125", "RANK(CORR(VWAP,SUM(ADV20? ... → 同 WQ#62 部分，判定不确定", 32, "uncertain")
def f125(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r(G.correlation(p[VW_], G.ts_sum(adv, 22), 10))


@F("alpha_126", "(CLOSE+HIGH+LOW)/3*VOL 的 12 期和变化? → 判定不确定", 13, "uncertain")
def f126(p):
    mfv = (p[C_] + p[H_] + p[L_]) / 3 * p[V_]
    return G.ts_sum(mfv, 12) - G.delay(G.ts_sum(mfv, 12), 1)


@F("alpha_127", "(CLOSE-DELAY(CLOSE,12))/DELAY(CLOSE,12)*100? → 12 日动量", 12, "uncertain")
def f127(p):
    c1 = G.delay(p[C_], 12)
    return _sd(p[C_] - c1, c1) * 100


@F("alpha_128", "RANK((HIGH-CLOSE)/(CLOSE-LOW))?-1? → K 线位置，判定不确定", 1, "uncertain")
def f128(p):
    return -1 * _r(_sd(p[H_] - p[C_], p[C_] - p[L_]))


@F("alpha_129", "SUM(IF(CLOSE>DELAY(CLOSE,1)? ... → 量价背离，判定不确定", 10, "uncertain")
def f129(p):
    c = p[C_]
    x = np.where(c > G.delay(c, 1), -p[V_], np.where(c < G.delay(c, 1), p[V_], 0.0))
    x = np.where(np.isnan(c) | np.isnan(G.delay(c, 1)), np.nan, x)
    return G.ts_sum(x, 10)


@F("alpha_130", "RANK(AMOUNT/CAP)? → 换手率代理，判定不确定", 1, "uncertain")
def f130(p):
    return _r(_sd(p["amount"], p["cap"]))


@F("alpha_131", "RANK(DELTA(VWAP,2))*RANK(VOLUME/ADV20)? → 判定不确定", 20, "uncertain")
def f131(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r(G.delta(p[VW_], 2)) * _r(p[V_] / adv)


@F("alpha_132", "MEAN(AMOUNT,20)-MEAN(AMOUNT,60)? → 量能趋势", 60, "uncertain")
def f132(p):
    return G.ts_mean(p["amount"], 20) - G.ts_mean(p["amount"], 60)


@F("alpha_133", "((20-LOWDAY)/20)*100? → 最低价距今天数", 20, "uncertain")
def f133(p):
    return _sd(20 - G.ts_argmin(p[L_], 20), 20.0) * 100


@F("alpha_134", "(CLOSE-DELAY(CLOSE,12))/DELAY(CLOSE,12)/(SUM(ABS(CLOSE-DELAY(CLOSE,1)),12)/12)? → 风险调整动量", 13, "uncertain")
def f134(p):
    c = p[C_]
    c1 = G.delay(c, 1)
    mom = _sd(c - G.delay(c, 12), G.delay(c, 12))
    vola = _sd(G.ts_sum(np.abs(c - c1), 12), 12)
    return _sd(mom, vola)


@F("alpha_135", "SMA(DELAY(CLOSE/DELAY(CLOSE,1)? ... → 均线偏离，判定不确定", 20, "uncertain")
def f135(p):
    c = p[C_]
    return _sd(c, G.sma_nm(c, 20, 1))


@F("alpha_136", "((-1*RANK(DELTA(RET,3)))*CORR(OPEN,VOLUME,10))? → 同 WQ#14", 13)
def f136(p):
    return f014(p)


@F("alpha_137", "RANK(CLOSE? ... → 判定不确定", 15, "uncertain")
def f137(p):
    return -1 * G.ts_rank(p[C_], 15) * G.ts_rank(p[V_], 15)


@F("alpha_138", "((RANK(DECAY_LINEAR(DELTA(VWAP,2),12)))? ... → 同 WQ#76 类", 44, "uncertain")
def f138(p):
    return f076(p)


@F("alpha_139", "-1*RANK(RET*MEAN(VOL,20))? → 量幅共振", 20, "uncertain")
def f139(p):
    return -1 * _r(p["ret"] * G.ts_mean(p[V_], 20))


@F("alpha_140", "MIN(RANK(DECAY_LINEAR(((RANK(OPEN)+RANK(LOW))-(RANK(HIGH)+RANK(CLOSE))),8)),TSRANK(...))? → 同 WQ#88", 29)
def f140(p):
    return f088(p)


@F("alpha_141", "RANK(CORR(RANK(HIGH),RANK(ADV15),9))? ... → 同 WQ#68 部分", 23, "uncertain")
def f141(p):
    adv = G.ts_mean(p["amount"], 15)
    return G.ts_rank(G.correlation(_r(p[H_]), _r(adv), 9), 14)


@F("alpha_142", "(CORR(CLOSE,VOLUME,5)? ... → 同 WQ#44", 5)
def f142(p):
    return -1 * G.correlation(p[H_], _r(p[V_]), 5)


@F("alpha_143", "RANK(CLOSE-DELAY(CLOSE,5))*RANK(VOL/DELAY(VOL,5))? → 判定不确定", 6, "uncertain")
def f143(p):
    return _r(G.delta(p[C_], 5)) * _r(_sd(p[V_], G.delay(p[V_], 5)))


@F("alpha_144", "((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-((CLOSE_idx? ... → 超额收益，需指数 → 用 0 近似，判定不确定", 1, "uncertain")
def f144(p):
    return p["ret"]


@F("alpha_145", "RANK(CORR(VWAP,ADV20,6))? → 判定不确定", 26, "uncertain")
def f145(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r(G.correlation(p[VW_], adv, 6))


@F("alpha_146", "RANK((SUM(CLOSE,10)/10-CLOSE)/STD(CLOSE,10))? → 均值回复 z-score", 10, "uncertain")
def f146(p):
    c = p[C_]
    return _r(_sd(G.ts_mean(c, 10) - c, G.ts_std(c, 10)))


@F("alpha_147", "RANK(CORR(SIGN? ... → 判定不确定", 12, "uncertain")
def f147(p):
    c = p[C_]
    return G.correlation(np.sign(G.delta(c, 1)), p[V_], 12)


@F("alpha_148", "RANK((SUM(CLOSE,2)/2-SUM(CLOSE,12)/12)/STD(CLOSE,12))? → 判定不确定", 12, "uncertain")
def f148(p):
    c = p[C_]
    return _r(_sd(G.ts_sum(c, 2) / 2 - G.ts_sum(c, 12) / 12, G.ts_std(c, 12)))


@F("alpha_149", "RANK(SUM(ABS(CLOSE-DELAY(CLOSE,1)),12)? ... → 波动率排名", 12, "uncertain")
def f149(p):
    c = p[C_]
    return -1 * _r(G.ts_sum(np.abs(c - G.delay(c, 1)), 12))


@F("alpha_150", "(CLOSE+HIGH+LOW)/3*VOL 累计变化? → 判定不确定", 20, "uncertain")
def f150(p):
    mfv = (p[C_] + p[H_] + p[L_]) / 3 * p[V_]
    return G.sma_nm(mfv, 20, 1) - G.sma_nm(mfv, 5, 1)


@F("alpha_151", "SMA(CLOSE-DELAY(CLOSE,20)? ... → 判定不确定", 20, "uncertain")
def f151(p):
    return G.sma_nm(p["ret"], 20, 1)


@F("alpha_152", "SMA(MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),12)-MEAN(...,26),9,1)? → MACD 变体，判定不确定", 35, "uncertain")
def f152(p):
    c = p[C_]
    m = G.sma_nm(G.delay(_sd(c, G.delay(c, 9)), 1), 9, 1)
    return G.sma_nm(G.ts_mean(G.delay(m, 1), 12) - G.ts_mean(G.delay(m, 1), 26), 9, 1)


@F("alpha_153", "(MEAN(CLOSE,3)+MEAN(CLOSE,6)+MEAN(CLOSE,12)+MEAN(CLOSE,24))/(4*CLOSE)? → BIAS 类", 24, "uncertain")
def f153(p):
    c = p[C_]
    return (G.ts_mean(c, 3) + G.ts_mean(c, 6) + G.ts_mean(c, 12) + G.ts_mean(c, 24)) / (4 * c)


@F("alpha_154", "((VWAP-CLOSE)/STD(CLOSE,20))*100? → 判定不确定", 20, "uncertain")
def f154(p):
    return _sd(p[VW_] - p[C_], G.ts_std(p[C_], 20)) * 100


@F("alpha_155", "SMA(VOL/(SUM? ... → 量 RSI，判定不确定", 15, "uncertain")
def f155(p):
    d = p[V_] - G.delay(p[V_], 1)
    up = G.sma_nm(np.maximum(d, 0), 15, 1)
    dn = G.sma_nm(np.maximum(-d, 0), 15, 1)
    return _sd(up, dn) * 100


@F("alpha_156", "(MAX(RANK(DECAY_LINEAR(CORR? ... → 同 WQ#87 类", 33, "uncertain")
def f156(p):
    return f087(p)


@F("alpha_157", "RANK(CORR(ADV20,LOW,5)+((HIGH+LOW)/2)-CLOSE)? → 同 WQ#28 类", 5)
def f157(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r(G.correlation(adv, p[L_], 5) + (p[H_] + p[L_]) / 2 - p[C_])


@F("alpha_158", "((HIGH-SMA(CLOSE,15,2))/SMA(CLOSE,15,2))*(-1*VOL/ADV20)? → 判定不确定", 20, "uncertain")
def f158(p):
    adv = G.ts_mean(p["amount"], 20)
    ma = G.sma_nm(p[C_], 15, 2)
    return _sd(p[H_] - ma, ma) * (-1 * p[V_] / adv)


@F("alpha_159", "RANK((SUM(CLOSE,7)/7)-CLOSE)*(-1*ABS(RANK(CLOSE-VWAP)))? → 同 WQ#5 类", 10, "uncertain")
def f159(p):
    return _r(G.ts_sum(p[C_], 7) / 7 - p[C_]) * (-1 * np.abs(_r(p[C_] - p[VW_])))


@F("alpha_160", "SMA(IF(0.5? ... → 判定不确定", 20, "uncertain")
def f160(p):
    c = p[C_]
    x = np.where(G.ts_mean(G.delay(p["ret"], 1), 20) > 0, (c - p[O_]) ** 2, -1 * (c - p[O_]) ** 2)
    return x


@F("alpha_161", "MEAN(MAX(MAX(HIGH-LOW,ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),12)? → 真实波幅", 12, "uncertain")
def f161(p):
    c1 = G.delay(p[C_], 1)
    tr = np.maximum(np.maximum(p[H_] - p[L_], np.abs(c1 - p[H_])), np.abs(c1 - p[L_]))
    return G.ts_mean(tr, 12)


@F("alpha_162", "SMA(MAX(MAX(HIGH-LOW,ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),12,3)? → TR 的 SMA", 12, "uncertain")
def f162(p):
    c1 = G.delay(p[C_], 1)
    tr = np.maximum(np.maximum(p[H_] - p[L_], np.abs(c1 - p[H_])), np.abs(c1 - p[L_]))
    return G.sma_nm(tr, 12, 3)


@F("alpha_163", "RANK((-1*RET*MEAN(VOL,20)*VWAP*(HIGH-CLOSE)))? → 同 WQ#25 类", 20, "uncertain")
def f163(p):
    adv = G.ts_mean(p["amount"], 20)
    return _r((-1 * p["ret"]) * adv * p[VW_] * (p[H_] - p[C_]))


@F("alpha_164", "SMA(((CLOSE>DELAY(CLOSE,1))?1:(CLOSE<DELAY(CLOSE,1)?-1:0)),20,1)*RANK(VOL/ADV20)? → 判定不确定", 21, "uncertain")
def f164(p):
    c = p[C_]
    s = np.sign(c - G.delay(c, 1))
    adv = G.ts_mean(p["amount"], 20)
    return G.sma_nm(s, 20, 1) * _r(p[V_] / adv)


@F("alpha_165", "RANK(SUM(CLOSE-MEAN(CLOSE,20)? ... → 判定不确定", 20, "uncertain")
def f165(p):
    c = p[C_]
    return _r(G.ts_sum(c - G.ts_mean(c, 20), 20))


@F("alpha_166", "-1*CORR(CLOSE,VOL,10)? → 判定不确定", 10, "uncertain")
def f166(p):
    return -1 * G.correlation(p[C_], p[V_], 10)


@F("alpha_167", "SUM(IF((CLOSE-MEAN(CLOSE,12))>0? ... → 判定不确定", 12, "uncertain")
def f167(p):
    c = p[C_]
    m = G.ts_mean(c, 12)
    x = np.where(c - m > 0, p[V_], -p[V_])
    return G.ts_sum(x, 12)


@F("alpha_168", "-1*VOL/ADV20*(CLOSE-OPEN)? → 判定不确定", 20, "uncertain")
def f168(p):
    adv = G.ts_mean(p["amount"], 20)
    return -1 * p[V_] / adv * (p[C_] - p[O_])


@F("alpha_169", "SMA(MEAN(DELAY(SMA(CLOSE-DELAY(CLOSE,1)? ... → 判定不确定", 20, "uncertain")
def f169(p):
    c = p[C_]
    x = G.sma_nm(c - G.delay(c, 1), 9, 1)
    return G.sma_nm(G.ts_mean(G.delay(x, 1), 12) - G.ts_mean(G.delay(x, 1), 26), 9, 1)


@F("alpha_170", "RANK(1/CLOSE)*VOL/ADV20*HIGH*RANK(HIGH-CLOSE)/(SUM(HIGH,5)/5)? → 同 WQ#47 前半", 24, "uncertain")
def f170(p):
    adv = G.ts_mean(p["amount"], 20)
    h = p[H_]
    return _r(_sd(1.0, p[C_])) * p[V_] / adv * h * _r(h - p[C_]) / (G.ts_sum(h, 5) / 5)


@F("alpha_171", "-1*RANK(LOW-DELAY(LOW,1))*RANK(CORR(VOLUME? ... → 判定不确定", 15, "uncertain")
def f171(p):
    return -1 * _r(p[L_] - G.delay(p[L_], 1)) * _r(G.correlation(p[V_], G.delay(p[V_], 1), 15))


@F("alpha_172", "RANK(DELTA(CLOSE,1))*RANK(DELTA(VWAP,1))? → 判定不确定", 2, "uncertain")
def f172(p):
    return _r(G.delta(p[C_], 1)) * _r(G.delta(p[VW_], 1))


@F("alpha_173", "-1*SMA(ABS(SUM(BAR? ... → 判定不确定", 20, "uncertain")
def f173(p):
    c = p[C_]
    o = p[O_]
    h = p[H_]
    l = p[L_]
    x = 0.5 * (h - l) - (o - c) * 0.25
    return -1 * G.sma_nm(np.abs(G.ts_sum(x, 20)), 20, 1)


@F("alpha_174", "SMA(CLOSE-DELAY(CLOSE,20)? ... → 判定不确定", 20, "uncertain")
def f174(p):
    return G.sma_nm(p[C_] - G.delay(p[C_], 20), 20, 1)


@F("alpha_175", "RANK(DELAY(CLOSE,5)+... → 判定不确定", 20, "uncertain")
def f175(p):
    c = p[C_]
    return -1 * _r(G.ts_mean(c, 15) - c)


@F("alpha_176", "RANK(CORR(RANK((CLOSE-DELAY(CLOSE,5)? ... → 判定不确定", 15, "uncertain")
def f176(p):
    c = p[C_]
    return G.correlation(_r(G.delta(c, 5)), _r(p[V_]), 15)


@F("alpha_177", "((-20*(19*HIGH? ... → 线性回归动量（研报著名公式 #177），判定不确定", 20, "uncertain")
def f177(p):
    c = p[C_]
    # 近似：-20*(20日线性回归外推动量)
    slope, _, _ = G.ols_rolling(c, 20)
    return -20 * slope


@F("alpha_178", "(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*VOL? → 判定不确定", 1, "uncertain")
def f178(p):
    return p["ret"] * p[V_]


@F("alpha_179", "RANK(CORR(VWAP,VOL,4))? → 判定不确定", 4, "uncertain")
def f179(p):
    return _r(G.correlation(p[VW_], p[V_], 4))


@F("alpha_180", "((MEAN(VOL,20)<VOL)?((-1*TSRANK(ABS(DELTA(CLOSE,7)),60))*SIGN(DELTA(CLOSE,7))):-1)? → 同 WQ#7", 66)
def f180(p):
    adv = G.ts_mean(p[V_], 20)
    d7 = G.delta(p[C_], 7)
    return _sp(adv < p[V_], (-1 * G.ts_rank(np.abs(d7), 60)) * np.sign(d7), -1.0)


@F("alpha_181", "SUM(IF(CLOSE=DELAY(CLOSE,1),0,VOL),20)? → 判定不确定", 20, "uncertain")
def f181(p):
    x = np.where(p[C_] == G.delay(p[C_], 1), 0.0, p[V_])
    return G.ts_sum(x, 20)


@F("alpha_182", "SUM(IF(CLOSE>DELAY(CLOSE,1),VOL,-VOL),6)? → 判定不确定", 6, "uncertain")
def f182(p):
    c = p[C_]
    x = np.where(c > G.delay(c, 1), p[V_], -p[V_])
    x = np.where(np.isnan(c) | np.isnan(G.delay(c, 1)), np.nan, x)
    return G.ts_sum(x, 6)


@F("alpha_183", "SUM(IF(CLOSE>OPEN,VOL,0),20)? → 判定不确定", 20, "uncertain")
def f183(p):
    x = np.where(p[C_] > p[O_], p[V_], 0.0)
    x = np.where(np.isnan(p[C_]) | np.isnan(p[O_]), np.nan, x)
    return G.ts_sum(x, 20)


@F("alpha_184", "RANK(CORR(HIGH,ADV20? ... → 判定不确定", 15, "uncertain")
def f184(p):
    adv = G.ts_mean(p["amount"], 20)
    return G.ts_rank(G.correlation(_r(p[C_]), _r(adv), 15), 20)


@F("alpha_185", "RANK(-1*(1-(OPEN/CLOSE))^1)? → 同 WQ#33", 1)
def f185(p):
    return _r(p[O_] / p[C_] - 1)


@F("alpha_186", "(MEAN(ABS(CLOSE-VWAP),12))? → 判定不确定", 12, "uncertain")
def f186(p):
    return G.ts_mean(np.abs(p[C_] - p[VW_]), 12)


@F("alpha_187", "RANK(HIGH*0.6+VWAP*0.4-ADV20 相关系数)? → 同 WQ#84 部分，判定不确定", 26, "uncertain")
def f187(p):
    return G.ts_rank(p[VW_] - G.ts_max(p[VW_], 15), 20)


@F("alpha_188", "((HIGH-LOW-SMA(HIGH-LOW,11,2))/SMA(HIGH-LOW,11,2))*100? → 判定不确定", 11, "uncertain")
def f188(p):
    x = p[H_] - p[L_]
    m = G.sma_nm(x, 11, 2)
    return _sd(x - m, m) * 100


@F("alpha_189", "MEAN(ABS(CLOSE-MEAN(CLOSE,6)),6)? → 判定不确定", 6, "uncertain")
def f189(p):
    c = p[C_]
    return G.ts_mean(np.abs(c - G.ts_mean(c, 6)), 6)


@F("alpha_190", "((CLOSE-MEAN(CLOSE,12))/MEAN(CLOSE,12))*100? → 判定不确定", 12, "uncertain")
def f190(p):
    c = p[C_]
    return _sd(c - G.ts_mean(c, 12), G.ts_mean(c, 12)) * 100


@F("alpha_191", "((MEAN(VOL,20)<VOL)?(-1*ABS(RET)):ABS(RET))? → 判定不确定", 20, "uncertain")
def f191(p):
    cond = G.ts_mean(p[V_], 20) < p[V_]
    return _sp(cond, -1 * np.abs(p["ret"]), np.abs(p["ret"]))
