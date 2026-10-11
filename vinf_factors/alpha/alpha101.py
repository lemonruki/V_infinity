# -*- coding: utf-8 -*-
"""WorldQuant 101 Formulaic Alphas（Kakushadze, 2016, arXiv:1601.00991）。

公式源：论文原式（逐条转引自 DolphinDB 官方 wq101alpha 模块注释，
源文件存档 logs/_ref_wq101alpha.dos，docs.dolphindb.cn 抓取）。
口径说明：
- adv{d} = d 日均成交额 amount（论文原义"average daily dollar volume"；DolphinDB 用成交量，此处按论文）。
- 论文中的小数窗口（如 16.1219）按 DolphinDB 惯例取整。
- rank=截面百分位；ts_rank=窗口内 ≤当前值比例；decay_linear 权重 1..d（最新最重）；
- IndNeutralize=减申万一级行业均值（行业缺失→NaN）；cap=total_mv。
- 价格 hfq；volume=手；全部只用 ≤t 数据。
"""
import numpy as np
from . import gridops as G
from . import register

FAMILY = "alpha101"


def F(name, formula, window):
    def deco(fn):
        fn.__name__ = name
        fn.formula = formula
        fn.window = window
        fn.fields = "open,high,low,close,vwap,vol,amount,ret,cap,ind"
        fn.notes = "源已核对(DolphinDB 引用论文原式)"
        fn.status = "implemented"
        register(FAMILY)(fn)
        return fn
    return deco


def _r(x):
    return G.rank(x)


def _sp(cond, a, b):
    bad = np.isnan(cond) | np.isnan(a) & np.isnan(b)
    out = np.where(cond, a, b)
    return np.where(bad, np.nan, out)


def _b2f(x):  # 0/1 且 NaN 传播
    return np.where(np.isnan(x), np.nan, np.where(x, 1.0, 0.0))


def _adv(p, d=20):
    return G.ts_mean(p["amount"], d)


# ---------------- 1..55（无行业项） ----------------
@F("alpha_001", "(rank(ts_argmax(signedpower(((ret<0)?stddev(ret,20):close),2),5))-0.5)", 24)
def a001(p):
    ret, c = p["ret"], p["close"]
    x = np.where(ret < 0, G.ts_std(ret, 20), c)
    x = np.where(np.isnan(ret), np.nan, x)
    return _r(G.ts_argmax(G.signedpower(x, 2), 5)) - 0.5


@F("alpha_002", "-1*correlation(rank(delta(log(volume),2)),rank(((close-open)/open)),6)", 8)
def a002(p):
    return -1 * G.correlation(_r(G.delta(G.log(p["vol"]), 2)), _r((p["close"] - p["open"]) / p["open"]), 6)


@F("alpha_003", "-1*correlation(rank(open),rank(volume),10)", 10)
def a003(p):
    return -1 * G.correlation(_r(p["open"]), _r(p["vol"]), 10)


@F("alpha_004", "-1*ts_rank(rank(low),9)", 9)
def a004(p):
    return -1 * G.ts_rank(_r(p["low"]), 9)


@F("alpha_005", "(rank(open-sum(vwap,10)/10))*(-1*abs(rank(close-vwap)))", 10)
def a005(p):
    return _r(p["open"] - G.ts_sum(p["vwap"], 10) / 10) * (-1 * np.abs(_r(p["close"] - p["vwap"])))


@F("alpha_006", "-1*correlation(open,volume,10)", 10)
def a006(p):
    return -1 * G.correlation(p["open"], p["vol"], 10)


@F("alpha_007", "((adv20<volume)?((-1*ts_rank(abs(delta(close,7)),60))*sign(delta(close,7))):-1)", 66)
def a007(p):
    d7 = G.delta(p["close"], 7)
    return _sp(_adv(p) < p["vol"], (-1 * G.ts_rank(np.abs(d7), 60)) * np.sign(d7), -1.0)


@F("alpha_008", "-1*rank((sum(open,5)*sum(ret,5))-delay((sum(open,5)*sum(ret,5)),10))", 15)
def a008(p):
    s = G.ts_sum(p["open"], 5) * G.ts_sum(p["ret"], 5)
    return -1 * _r(s - G.delay(s, 10))


@F("alpha_009", "((0<ts_min(delta(close,1),5))?d1:((ts_max(d1,5)<0)?d1:(-1*d1)))，d1=delta(close,1)", 6)
def a009(p):
    d = G.delta(p["close"], 1)
    return _sp(G.ts_min(d, 5) > 0, d, _sp(G.ts_max(d, 5) < 0, d, -1 * d))


@F("alpha_010", "rank(同 alpha_009 但窗口 4)", 5)
def a010(p):
    d = G.delta(p["close"], 1)
    return _r(_sp(G.ts_min(d, 4) > 0, d, _sp(G.ts_max(d, 4) < 0, d, -1 * d)))


@F("alpha_011", "((rank(ts_max(vwap-close,3))+rank(ts_min(vwap-close,3)))*rank(delta(volume,3)))", 4)
def a011(p):
    x = p["vwap"] - p["close"]
    return (_r(G.ts_max(x, 3)) + _r(G.ts_min(x, 3))) * _r(G.delta(p["vol"], 3))


@F("alpha_012", "(sign(delta(volume,1))*(-1*delta(close,1)))", 2)
def a012(p):
    return np.sign(G.delta(p["vol"], 1)) * (-1 * G.delta(p["close"], 1))


@F("alpha_013", "-1*rank(covariance(rank(close),rank(volume),5))", 5)
def a013(p):
    return -1 * _r(G.covariance(_r(p["close"]), _r(p["vol"]), 5))


@F("alpha_014", "((-1*rank(delta(ret,3)))*correlation(open,volume,10))", 13)
def a014(p):
    return (-1 * _r(G.delta(p["ret"], 3))) * G.correlation(p["open"], p["vol"], 10)


@F("alpha_015", "-1*sum(rank(correlation(rank(high),rank(volume),3)),3)", 5)
def a015(p):
    return -1 * G.ts_sum(_r(G.correlation(_r(p["high"]), _r(p["vol"]), 3)), 3)


@F("alpha_016", "-1*rank(covariance(rank(high),rank(volume),5))", 5)
def a016(p):
    return -1 * _r(G.covariance(_r(p["high"]), _r(p["vol"]), 5))


@F("alpha_017", "((-1*rank(ts_rank(close,10)))*rank(delta(delta(close,1),1)))*rank(ts_rank(volume/adv20,5))", 15)
def a017(p):
    return (-1 * _r(G.ts_rank(p["close"], 10))) * _r(G.delta(G.delta(p["close"], 1), 1)) \
        * _r(G.ts_rank(p["vol"] / _adv(p), 5))


@F("alpha_018", "-1*rank((stddev(abs(close-open),5)+(close-open))+correlation(close,open,10))", 10)
def a018(p):
    co = p["close"] - p["open"]
    return -1 * _r(G.ts_std(np.abs(co), 5) + co + G.correlation(p["close"], p["open"], 10))


@F("alpha_019", "((-1*sign((close-delay(close,7))+delta(close,7))))*(1+rank(1+sum(ret,250)))", 250)
def a019(p):
    z = p["close"] - G.delay(p["close"], 7) + G.delta(p["close"], 7)
    return (-1 * np.sign(z)) * (1 + _r(1 + G.ts_sum(p["ret"], 250)))


@F("alpha_020", "((-1*rank(open-delay(high,1)))*rank(open-delay(close,1)))*rank(open-delay(low,1))", 2)
def a020(p):
    o = p["open"]
    return (-1 * _r(o - G.delay(p["high"], 1))) * _r(o - G.delay(p["close"], 1)) * _r(o - G.delay(p["low"], 1))


@F("alpha_021", "(sma8+std8<sma2)?-1:((sma2<sma8-std8)?1:((vol/adv20>=1)?1:-1))", 20)
def a021(p):
    c = p["close"]
    s8 = G.ts_sum(c, 8) / 8; sd8 = G.ts_std(c, 8); s2 = G.ts_sum(c, 2) / 2
    r = p["vol"] / _adv(p)
    out = np.where(s8 + sd8 < s2, -1.0,
                   np.where(s2 < s8 - sd8, 1.0, np.where(r >= 1, 1.0, -1.0)))
    return np.where(np.isnan(s8) | np.isnan(s2) | np.isnan(r), np.nan, out)


@F("alpha_022", "(-1*(delta(correlation(high,volume,5),5)*rank(stddev(close,20))))", 10)
def a022(p):
    return -1 * G.delta(G.correlation(p["high"], p["vol"], 5), 5) * _r(G.ts_std(p["close"], 20))


@F("alpha_023", "((sum(high,20)/20<high)?(-1*delta(high,2)):0)", 20)
def a023(p):
    return _sp(G.ts_sum(p["high"], 20) / 20 < p["high"], -1 * G.delta(p["high"], 2), 0.0)


@F("alpha_024", "((delta(ma100,100)/delay(close,100)<=0.05)?(-1*(close-ts_min(close,100))):(-1*delta(close,3)))", 200)
def a024(p):
    c = p["close"]
    ma = G.ts_sum(c, 100) / 100
    cond = G.delta(ma, 100) / G.delay(c, 100) <= 0.05
    return _sp(cond, -1 * (c - G.ts_min(c, 100)), -1 * G.delta(c, 3))


@F("alpha_025", "rank((((-1*ret)*adv20)*vwap)*(high-close))", 20)
def a025(p):
    return _r((-1 * p["ret"]) * _adv(p) * p["vwap"] * (p["high"] - p["close"]))


@F("alpha_026", "(-1*ts_max(correlation(ts_rank(volume,5),ts_rank(high,5),5),3))", 8)
def a026(p):
    return -1 * G.ts_max(G.correlation(G.ts_rank(p["vol"], 5), G.ts_rank(p["high"], 5), 5), 3)


@F("alpha_027", "((0.5<rank((sum(correlation(rank(volume),rank(vwap),6),2)/2.0)))?-1:1)", 7)
def a027(p):
    x = G.ts_sum(G.correlation(_r(p["vol"]), _r(p["vwap"]), 6), 2) / 2.0
    rx = _r(x)
    return np.where(np.isnan(rx), np.nan, np.where(0.5 < rx, -1.0, 1.0))


@F("alpha_028", "scale(((correlation(adv20,low,5)+((high+low)/2))-close))", 5)
def a028(p):
    return G.scale(G.correlation(_adv(p), p["low"], 5) + (p["high"] + p["low"]) / 2 - p["close"])


@F("alpha_029", "(min(product(rank(rank(scale(log(sum(ts_min(rank(rank(-1*rank(delta((close-1),5)))),2),1)))))),5)+ts_rank(delay(-1*ret,6),5))", 11)
def a029(p):
    c = p["close"]
    inner = _r(_r(-1 * _r(G.delta(c - 1, 5))))
    x = G.ts_min(inner, 2)
    x = G.scale(G.log(G.ts_sum(x, 1)))
    x = _r(_r(x))
    x = G.ts_product(x, 1)
    return G.ts_min(x, 5) + G.ts_rank(G.delay(-1 * p["ret"], 6), 5)


@F("alpha_030", "((1-rank(sign(c1)+sign(c2)+sign(c3)))*sum(volume,5))/sum(volume,20)", 20)
def a030(p):
    c = p["close"]
    s = np.sign(c - G.delay(c, 1)) + np.sign(G.delay(c, 1) - G.delay(c, 2)) + np.sign(G.delay(c, 2) - G.delay(c, 3))
    return (1.0 - _r(s)) * G.ts_sum(p["vol"], 5) / G.ts_sum(p["vol"], 20)


@F("alpha_031", "(rank(rank(rank(decay_linear((-1*rank(rank(delta(close,10)))),10))))+rank((-1*delta(close,3))))+sign(scale(correlation(adv20,low,12)))", 22)
def a031(p):
    c = p["close"]
    dl = G.decay_linear(-1 * _r(_r(G.delta(c, 10))), 10)
    part1 = _r(_r(_r(dl)))
    part2 = _r(-1 * G.delta(c, 3))
    part3 = np.sign(G.scale(G.correlation(_adv(p), p["low"], 12)))
    return part1 + part2 + part3


@F("alpha_032", "(scale((sum(close,7)/7)-close)+20*scale(correlation(vwap,delay(close,5),230)))", 230)
def a032(p):
    return G.scale(G.ts_sum(p["close"], 7) / 7 - p["close"]) + 20 * G.scale(
        G.correlation(p["vwap"], G.delay(p["close"], 5), 230))


@F("alpha_033", "rank((-1*((1-(open/close))^1)))", 1)
def a033(p):
    return _r(-1 * (1 - p["open"] / p["close"]))


@F("alpha_034", "rank(((1-rank((stddev(ret,2)/stddev(ret,5))))+(1-rank(delta(close,1)))))", 6)
def a034(p):
    r = p["ret"]
    return _r(1 - _r(G.ts_std(r, 2) / G.ts_std(r, 5)) + 1 - _r(G.delta(p["close"], 1)))


@F("alpha_035", "((ts_rank(volume,32)*(1-ts_rank((close+high)-low,16)))*(1-ts_rank(ret,32)))", 32)
def a035(p):
    return (G.ts_rank(p["vol"], 32) * (1 - G.ts_rank(p["close"] + p["high"] - p["low"], 16))
            * (1 - G.ts_rank(p["ret"], 32)))


@F("alpha_036", "((2.21*rank(corr(close-open,delay(vol,1),15)))+(0.7*rank(open-close)))+(0.73*rank(ts_rank(delay(-1*ret,6),5)))+rank(abs(corr(vwap,adv20,6)))+(0.6*rank((sum(close,200)/200-open)*(close-open)))", 200)
def a036(p):
    o, c = p["open"], p["close"]
    return (2.21 * _r(G.correlation(c - o, G.delay(p["vol"], 1), 15))
            + 0.7 * _r(o - c)
            + 0.73 * _r(G.ts_rank(G.delay(-1 * p["ret"], 6), 5))
            + _r(np.abs(G.correlation(p["vwap"], _adv(p), 6)))
            + 0.6 * _r((G.ts_sum(c, 200) / 200 - o) * (c - o)))


@F("alpha_037", "(rank(correlation(delay(open-close,1),close,200))+rank(open-close))", 200)
def a037(p):
    return _r(G.correlation(G.delay(p["open"] - p["close"], 1), p["close"], 200)) + _r(p["open"] - p["close"])


@F("alpha_038", "((-1*rank(ts_rank(close,10)))*rank(close/open))", 10)
def a038(p):
    return -1 * _r(G.ts_rank(p["close"], 10)) * _r(p["close"] / p["open"])


@F("alpha_039", "((-1*rank(delta(close,7)*(1-rank(decay_linear(volume/adv20,9))))))*(1+rank(sum(ret,250)))", 250)
def a039(p):
    x = G.delta(p["close"], 7) * (1 - _r(G.decay_linear(p["vol"] / _adv(p), 9)))
    return -1 * _r(x) * (1 + _r(G.ts_sum(p["ret"], 250)))


@F("alpha_040", "((-1*rank(stddev(high,10)))*correlation(high,volume,10))", 10)
def a040(p):
    return -1 * _r(G.ts_std(p["high"], 10)) * G.correlation(p["high"], p["vol"], 10)


@F("alpha_041", "(((high*low)^0.5)-vwap)", 1)
def a041(p):
    return np.sqrt(p["high"] * p["low"]) - p["vwap"]


@F("alpha_042", "(rank(vwap-close)/rank(vwap+close))", 1)
def a042(p):
    return _r(p["vwap"] - p["close"]) / _r(p["vwap"] + p["close"])


@F("alpha_043", "(ts_rank(volume/adv20,20)*ts_rank((-1*delta(close,7)),8))", 27)
def a043(p):
    return G.ts_rank(p["vol"] / _adv(p), 20) * G.ts_rank(-1 * G.delta(p["close"], 7), 8)


@F("alpha_044", "(-1*correlation(high,rank(volume),5))", 5)
def a044(p):
    return -1 * G.correlation(p["high"], _r(p["vol"]), 5)


@F("alpha_045", "(-1*((rank(delay(close,5),20)/20)*correlation(close,volume,2))*rank(correlation(sum(close,5),sum(close,20),2)))", 24)
def a045(p):
    c = p["close"]
    return -1 * _r(G.ts_mean(G.delay(c, 5), 20)) * G.correlation(c, p["vol"], 2) \
        * _r(G.correlation(G.ts_sum(c, 5), G.ts_sum(c, 20), 2))


@F("alpha_046", "((0.25<slope_diff)?-1:((slope_diff<0)?1:delay(close,1)-close))，slope_diff=(c20-c10)/10-(c10-c0)/10", 21)
def a046(p):
    c = p["close"]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(0.25 < cond, -1.0, _sp(cond < 0, 1.0, G.delay(c, 1) - c))


@F("alpha_047", "(((rank(1/close)*volume)/adv20)*((high*rank(high-close))/(sum(high,5)/5)))-rank(vwap-delay(vwap,5))", 24)
def a047(p):
    h = p["high"]
    return (_r(1 / p["close"]) * p["vol"] / _adv(p)) * (h * _r(h - p["close"]) / (G.ts_sum(h, 5) / 5)) \
        - _r(p["vwap"] - G.delay(p["vwap"], 5))


@F("alpha_048", "(indneutralize(corr(delta(close,1),delta(delay(close,1),1),250)*delta(close,1)/close,ind)/sum((delta(close,1)/delay(close,1))^2,250))", 250)
def a048(p):
    d1 = G.delta(p["close"], 1)
    x = G.correlation(d1, G.delta(G.delay(p["close"], 1), 1), 250) * d1 / p["close"]
    den = G.ts_sum((d1 / G.delay(p["close"], 1)) ** 2, 250)
    return G.safe_div(G.indneutralize(x, p.ind), den)


@F("alpha_049", "((slope_diff<-0.1)?1:(delay(close,1)-close))", 21)
def a049(p):
    c = p["close"]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(cond < -0.1, 1.0, G.delay(c, 1) - c)


@F("alpha_050", "(-1*ts_max(rank(correlation(rank(volume),rank(vwap),5)),5))", 9)
def a050(p):
    return -1 * G.ts_max(_r(G.correlation(_r(p["vol"]), _r(p["vwap"]), 5)), 5)


@F("alpha_051", "((slope_diff<-0.05)?1:(-1*(close-delay(close,1))))", 21)
def a051(p):
    c = p["close"]
    cond = (G.delay(c, 20) - G.delay(c, 10)) / 10 - (G.delay(c, 10) - c) / 10
    return _sp(cond < -0.05, 1.0, -1 * (c - G.delay(c, 1)))


@F("alpha_052", "((-1*ts_min(low,5)+delay(ts_min(low,5),5))*rank((sum(ret,240)-sum(ret,20))/220))*ts_rank(volume,5)", 240)
def a052(p):
    term = -1 * G.ts_min(p["low"], 5) + G.delay(G.ts_min(p["low"], 5), 5)
    return term * _r((G.ts_sum(p["ret"], 240) - G.ts_sum(p["ret"], 20)) / 220) * G.ts_rank(p["vol"], 5)


@F("alpha_053", "(-1*delta((((close-low)-(high-close))/(close-low)),9))", 10)
def a053(p):
    x = G.safe_div((p["close"] - p["low"]) - (p["high"] - p["close"]), (p["close"] - p["low"]))
    return -1 * G.delta(x, 9)


@F("alpha_054", "((-1*((low-close)*(open^5)))/((low-high)*(close^5)))", 1)
def a054(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -1 * ((p["low"] - p["close"]) * p["open"] ** 5) / ((p["low"] - p["high"]) * p["close"] ** 5)


@F("alpha_055", "(-1*correlation(rank((close-ts_min(low,12))/(ts_max(high,12)-ts_min(low,12))),rank(volume),6))", 18)
def a055(p):
    x = (p["close"] - G.ts_min(p["low"], 12)) / (G.ts_max(p["high"], 12) - G.ts_min(p["low"], 12))
    return -1 * G.correlation(_r(x), _r(p["vol"]), 6)


# ---------------- 56（cap，无行业） ----------------
@F("alpha_056", "(0-(1*(rank(sum(ret,10)/sum(sum(ret,2),3))*rank(ret*cap))))", 10)
def a056(p):
    r = p["ret"]
    t1 = G.ts_sum(r, 10) / G.ts_sum(G.ts_sum(r, 2), 3)
    t2 = r * p["cap"]
    return -1 * (_r(t1) * _r(t2))


# ---------------- 57（无行业） ----------------
@F("alpha_057", "(0-(1*((close-vwap)/decay_linear(rank(ts_argmax(close,30)),2))))", 30)
def a057(p):
    den = G.decay_linear(_r(G.ts_argmax(p["close"], 30)), 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -1 * (p["close"] - p["vwap"]) / den


@F("alpha_058", "(-1*ts_rank(decay_linear(correlation(IndNeutralize(vwap,ind),volume,4),8),6))", 12)
def a058(p):
    x = G.indneutralize(p["vwap"], p.ind)
    return -1 * G.ts_rank(G.decay_linear(G.correlation(x, p["vol"], 4), 8), 6)


@F("alpha_059", "(-1*ts_rank(decay_linear(correlation(IndNeutralize(vwap,ind),volume,4),16),8))", 20)
def a059(p):
    x = G.indneutralize(p["vwap"], p.ind)
    return -1 * G.ts_rank(G.decay_linear(G.correlation(x, p["vol"], 4), 16), 8)


@F("alpha_060", "(0-(1*((2*scale(rank(((close-low)-(high-close))/(high-low)*volume)))-scale(rank(ts_argmax(close,10))))))", 10)
def a060(p):
    s1 = G.scale(_r(((p["close"] - p["low"]) - (p["high"] - p["close"])) / (p["high"] - p["low"]) * p["vol"]))
    s2 = G.scale(_r(G.ts_argmax(p["close"], 10)))
    return -1 * (2 * s1 - s2)


@F("alpha_061", "(rank(vwap-ts_min(vwap,16))<rank(correlation(vwap,adv180,18)))", 198)
def a061(p):
    return -1 * _b2f(_r(p["vwap"] - G.ts_min(p["vwap"], 16))
                      < _r(G.correlation(p["vwap"], _adv(p, 180), 18)))


@F("alpha_062", "((rank(correlation(vwap,sum(adv20,22),10))<rank((rank(open)+rank(open))<(rank((high+low)/2)+rank(high))))*-1)", 32)
def a062(p):
    left = _r(G.correlation(p["vwap"], G.ts_sum(_adv(p), 22), 10))
    right = _r(_b2f(_r(p["open"]) + _r(p["open"])
                    < _r((p["high"] + p["low"]) / 2) + _r(p["high"])))
    return -1 * _b2f(left < right)


@F("alpha_063", "((rank(decay_linear(delta(IndNeutralize(close,ind),2),8))-rank(decay_linear(correlation(vwap*0.318+open*0.682,sum(adv180,37),14),12)))*-1)", 51)
def a063(p):
    x = G.indneutralize(p["close"], p.ind)
    d1 = _r(G.decay_linear(G.delta(x, 2), 8))
    d2 = _r(G.decay_linear(G.correlation(0.318108 * p["vwap"] + (1 - 0.318108) * p["open"],
                                          G.ts_sum(_adv(p, 180), 37), 14), 12))
    return -1 * (d1 - d2)


@F("alpha_064", "((rank(correlation(sum(open*0.178+low*0.822,13),sum(adv120,13),17))<rank(delta(((high+low)/2*0.178+vwap*0.822),5)))*-1)", 30)
def a064(p):
    a = _r(G.correlation(G.ts_sum(0.178404 * p["open"] + (1 - 0.178404) * p["low"], 13),
                          G.ts_sum(_adv(p, 120), 13), 17))
    x = 0.178404 * (p["high"] + p["low"]) / 2 + (1 - 0.178404) * p["vwap"]
    b = _r(G.delta(x, 5))
    return -1 * _b2f(a < b)


@F("alpha_065", "((rank(correlation(open*0.008+vwap*0.992,sum(adv60,9),6))<rank(open-ts_min(open,14)))*-1)", 23)
def a065(p):
    a = _r(G.correlation(0.00817205 * p["open"] + (1 - 0.00817205) * p["vwap"],
                          G.ts_sum(_adv(p, 60), 9), 6))
    b = _r(p["open"] - G.ts_min(p["open"], 14))
    return -1 * _b2f(a < b)


@F("alpha_066", "((rank(decay_linear(delta(vwap,5),7))+ts_rank(decay_linear((low-vwap)/(open-(high+low)/2),11),11))*-1)", 17)
def a066(p):
    hl2 = (p["high"] + p["low"]) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (p["low"] - p["vwap"]) / (p["open"] - hl2)
    return -1 * (_r(G.decay_linear(G.delta(p["vwap"], 5), 7))
                 + G.ts_rank(G.decay_linear(inner, 11), 11))


@F("alpha_067", "((rank(high-ts_min(high,2))^rank(correlation(IndNeutralize(vwap,ind),IndNeutralize(adv20,ind),6)))*-1)", 26)
def a067(p):
    corr = G.correlation(G.indneutralize(p["vwap"], p.ind), G.indneutralize(_adv(p), p.ind), 6)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -1 * (_r(p["high"] - G.ts_min(p["high"], 2)) ** _r(corr))


@F("alpha_068", "((ts_rank(correlation(rank(high),rank(adv15),9),14)<rank(delta(close*0.518+low*0.482,2)))*-1)", 23)
def a068(p):
    a = G.ts_rank(G.correlation(_r(p["high"]), _r(_adv(p, 15)), 9), 14)
    x = 0.518371 * p["close"] + (1 - 0.518371) * p["low"]
    b = _r(G.delta(x, 2))
    return -1 * _b2f(a < b)


@F("alpha_069", "((rank(ts_max(delta(IndNeutralize(vwap,ind),4),5))^ts_rank(correlation(close*0.491+vwap*0.509,adv20,5),9))*-1)", 14)
def a069(p):
    x = G.indneutralize(p["vwap"], p.ind)
    a = _r(G.ts_max(G.delta(x, 4), 5))
    b = G.ts_rank(G.correlation(0.490655 * p["close"] + (1 - 0.490655) * p["vwap"], _adv(p), 5), 9)
    return -1 * G.safe_pow(a, b)


@F("alpha_070", "((rank(delta(vwap,2))^ts_rank(correlation(IndNeutralize(close,ind),adv50,18),18))*-1)", 68)
def a070(p):
    x = G.indneutralize(p["close"], p.ind)
    a = _r(G.delta(p["vwap"], 2))
    b = G.ts_rank(G.correlation(x, _adv(p, 50), 18), 18)
    return -1 * G.safe_pow(a, b)


@F("alpha_071", "max(ts_rank(decay_linear(correlation(ts_rank(close,3),ts_rank(adv180,12),18),4),16),ts_rank(decay_linear((rank((low+open)-(vwap+vwap))^2),16),4))", 34)
def a071(p):
    d1 = G.ts_rank(G.decay_linear(G.correlation(G.ts_rank(p["close"], 3),
                                                 G.ts_rank(_adv(p, 180), 12), 18), 4), 16)
    d2 = G.ts_rank(G.decay_linear(_r(p["low"] + p["open"] - (p["vwap"] + p["vwap"])) ** 2, 16), 4)
    return np.maximum(d1, d2)


@F("alpha_072", "(rank(decay_linear(correlation((high+low)/2,adv40,9),10))/rank(decay_linear(correlation(ts_rank(vwap,4),ts_rank(volume,19),7),3)))", 19)
def a072(p):
    a = _r(G.decay_linear(G.correlation((p["high"] + p["low"]) / 2, _adv(p, 40), 9), 10))
    b = _r(G.decay_linear(G.correlation(G.ts_rank(p["vwap"], 4), G.ts_rank(p["vol"], 19), 7), 3))
    return G.safe_div(a, b)


@F("alpha_073", "(max(rank(decay_linear(delta(vwap,6),3)),ts_rank(decay_linear((-1*delta(open*0.147+low*0.853,3)/(open*0.147+low*0.853)),3),17))*-1)", 20)
def a073(p):
    a = _r(G.decay_linear(G.delta(p["vwap"], 6), 3))
    x = 0.147155 * p["open"] + (1 - 0.147155) * p["low"]
    with np.errstate(divide="ignore", invalid="ignore"):
        b = G.ts_rank(G.decay_linear(-1 * G.delta(x, 3) / x, 3), 17)
    return -1 * np.maximum(a, b)


@F("alpha_074", "((rank(correlation(close,sum(adv30,37),15))<rank(correlation(rank(high*0.026+vwap*0.974),rank(volume),11)))*-1)", 52)
def a074(p):
    a = _r(G.correlation(p["close"], G.ts_sum(_adv(p, 30), 37), 15))
    x = _r(0.0261661 * p["high"] + (1 - 0.0261661) * p["vwap"])
    b = _r(G.correlation(x, _r(p["vol"]), 11))
    return -1 * _b2f(a < b)


@F("alpha_075", "(rank(correlation(vwap,volume,4))<rank(correlation(rank(low),rank(adv50),12)))", 62)
def a075(p):
    return _b2f(_r(G.correlation(p["vwap"], p["vol"], 4))
                < _r(G.correlation(_r(p["low"]), _r(_adv(p, 50)), 12)))


@F("alpha_076", "(max(rank(decay_linear(delta(vwap,2),12)),ts_rank(decay_linear(ts_rank(correlation(IndNeutralize(low,ind),adv81,8),20),17),19))*-1)", 44)
def a076(p):
    a = _r(G.decay_linear(G.delta(p["vwap"], 2), 12))
    x = G.indneutralize(p["low"], p.ind)
    b = G.ts_rank(G.decay_linear(G.ts_rank(G.correlation(x, _adv(p, 81), 8), 20), 17), 19)
    return -1 * np.maximum(a, b)


@F("alpha_077", "min(rank(decay_linear((((high+low)/2)+high)-(vwap+high),20)),rank(decay_linear(correlation((high+low)/2,adv40,3),6)))", 26)
def a077(p):
    hl2 = (p["high"] + p["low"]) / 2
    a = _r(G.decay_linear(hl2 + p["high"] - (p["vwap"] + p["high"]), 20))
    b = _r(G.decay_linear(G.correlation(hl2, _adv(p, 40), 3), 6))
    return np.minimum(a, b)


@F("alpha_078", "(rank(correlation(sum(low*0.352+vwap*0.648,20),sum(adv40,20),7))^rank(correlation(rank(vwap),rank(volume),6)))", 27)
def a078(p):
    a = _r(G.correlation(G.ts_sum(0.352233 * p["low"] + (1 - 0.352233) * p["vwap"], 20),
                          G.ts_sum(_adv(p, 40), 20), 7))
    b = _r(G.correlation(_r(p["vwap"]), _r(p["vol"]), 6))
    return G.safe_pow(a, b)


@F("alpha_079", "(rank(delta(IndNeutralize(close*0.607+open*0.393,ind),2))<rank(correlation(ts_rank(vwap,4),ts_rank(adv150,9),15)))", 24)
def a079(p):
    x = G.indneutralize(0.60733 * p["close"] + (1 - 0.60733) * p["open"], p.ind)
    a = _r(G.delta(x, 2))
    b = _r(G.correlation(G.ts_rank(p["vwap"], 4), G.ts_rank(_adv(p, 150), 9), 15))
    return _b2f(a < b)


@F("alpha_080", "((rank(sign(delta(IndNeutralize(open*0.868+high*0.132,ind),5)))^ts_rank(correlation(high,adv10,5),6))*-1)", 17)
def a080(p):
    x = G.indneutralize(0.868128 * p["open"] + (1 - 0.868128) * p["high"], p.ind)
    a = _r(np.sign(G.delta(x, 5)))
    b = G.ts_rank(G.correlation(p["high"], _adv(p, 10), 5), 6)
    return -1 * G.safe_pow(a, b)


@F("alpha_081", "((rank(log(product(rank(rank(correlation(vwap,sum(adv10,49),8)^4)),15)))<rank(correlation(rank(vwap),rank(volume),5)))*-1)", 64)
def a081(p):
    c = G.correlation(p["vwap"], G.ts_sum(_adv(p, 10), 49), 8)
    x = G.ts_product(_r(_r(c) ** 4), 15)
    a = _r(G.log(x))
    b = _r(G.correlation(_r(p["vwap"]), _r(p["vol"]), 5))
    return -1 * _b2f(a < b)


@F("alpha_082", "(min(rank(decay_linear(delta(open,2),15)),ts_rank(decay_linear(correlation(IndNeutralize(volume,ind),open,17),7),13))*-1)", 34)
def a082(p):
    a = _r(G.decay_linear(G.delta(p["open"], 2), 15))
    x = G.indneutralize(p["vol"], p.ind)
    b = G.ts_rank(G.decay_linear(G.correlation(x, p["open"], 17), 7), 13)
    return -1 * np.minimum(a, b)


@F("alpha_083", "((rank(delay((high-low)/(sum(close,5)/5),3))*rank(rank(volume)))/(((high-low)/(sum(close,5)/5))/(vwap-close)))", 7)
def a083(p):
    x = (p["high"] - p["low"]) / (G.ts_sum(p["close"], 5) / 5)
    return G.safe_div(_r(G.delay(x, 3)) * _r(_r(p["vol"])), G.safe_div(x, p["vwap"] - p["close"]))


@F("alpha_084", "signedpower(ts_rank(vwap-ts_max(vwap,15),20),delta(close,6))", 26)
def a084(p):
    return G.signedpower(np.clip(G.ts_rank(p["vwap"] - G.ts_max(p["vwap"], 15), 20), 1e-6, None),
                         np.clip(G.delta(p["close"], 6), -50, 50))


@F("alpha_085", "(rank(correlation(high*0.877+close*0.123,adv30,10))^rank(correlation(ts_rank((high+low)/2,4),ts_rank(volume,10),7)))", 20)
def a085(p):
    a = _r(G.correlation(0.876703 * p["high"] + (1 - 0.876703) * p["close"], _adv(p, 30), 10))
    b = _r(G.correlation(G.ts_rank((p["high"] + p["low"]) / 2, 4), G.ts_rank(p["vol"], 10), 7))
    return G.safe_pow(a, b)


@F("alpha_086", "((ts_rank(correlation(close,sum(adv20,15),6),20)<rank((open+close)-(vwap+open)))*-1)", 41)
def a086(p):
    a = G.ts_rank(G.correlation(p["close"], G.ts_sum(_adv(p), 15), 6), 20)
    b = _r(p["open"] + p["close"] - (p["vwap"] + p["open"]))
    return -1 * _b2f(a < b)


@F("alpha_087", "(max(rank(decay_linear(delta(close*0.370+vwap*0.630,3),3)),ts_rank(decay_linear(abs(correlation(IndNeutralize(adv81,ind),close,13)),5),14))*-1)", 33)
def a087(p):
    x = 0.369701 * p["close"] + (1 - 0.369701) * p["vwap"]
    a = _r(G.decay_linear(G.delta(x, 3), 3))
    adv = G.indneutralize(_adv(p, 81), p.ind)
    b = G.ts_rank(G.decay_linear(np.abs(G.correlation(adv, p["close"], 13)), 5), 14)
    return -1 * np.maximum(a, b)


@F("alpha_088", "min(rank(decay_linear((rank(open)+rank(low))-(rank(high)+rank(close)),8)),ts_rank(decay_linear(correlation(ts_rank(close,8),ts_rank(adv60,21),8),7),3))", 29)
def a088(p):
    a = _r(G.decay_linear(_r(p["open"]) + _r(p["low"]) - (_r(p["high"]) + _r(p["close"])), 8))
    b = G.ts_rank(G.decay_linear(G.correlation(G.ts_rank(p["close"], 8),
                                                G.ts_rank(_adv(p, 60), 21), 8), 7), 3)
    return np.minimum(a, b)


@F("alpha_089", "(ts_rank(decay_linear(correlation(low,adv10,7),6),4)-ts_rank(decay_linear(delta(IndNeutralize(vwap,ind),4),10),15))", 25)
def a089(p):
    a = G.ts_rank(G.decay_linear(G.correlation(p["low"], _adv(p, 10), 7), 6), 4)
    x = G.indneutralize(p["vwap"], p.ind)
    b = G.ts_rank(G.decay_linear(G.delta(x, 4), 10), 15)
    return a - b


@F("alpha_090", "((rank(close-ts_max(close,5))^ts_rank(correlation(IndNeutralize(adv40,ind),low,5),3))*-1)", 43)
def a090(p):
    a = _r(p["close"] - G.ts_max(p["close"], 5))
    x = G.indneutralize(_adv(p, 40), p.ind)
    b = G.ts_rank(G.correlation(x, p["low"], 5), 3)
    return -1 * G.safe_pow(a, b)


@F("alpha_091", "((ts_rank(decay_linear(decay_linear(correlation(IndNeutralize(close,ind),volume,10),16),4),5)-rank(decay_linear(correlation(vwap,adv30,4),3)))*-1)", 30)
def a091(p):
    x = G.indneutralize(p["close"], p.ind)
    a = G.ts_rank(G.decay_linear(G.decay_linear(G.correlation(x, p["vol"], 10), 16), 4), 5)
    b = _r(G.decay_linear(G.correlation(p["vwap"], _adv(p, 30), 4), 3))
    return -1 * (a - b)


@F("alpha_092", "min(ts_rank(decay_linear(((high+low)/2+close)<(low+open),15),19),ts_rank(decay_linear(correlation(rank(low),rank(adv30),8),7),7))", 34)
def a092(p):
    a = G.ts_rank(G.decay_linear(_b2f((p["high"] + p["low"]) / 2 + p["close"]
                                       < p["low"] + p["open"]), 15), 19)
    b = G.ts_rank(G.decay_linear(G.correlation(_r(p["low"]), _r(_adv(p, 30)), 8), 7), 7)
    return np.minimum(a, b)


@F("alpha_093", "(ts_rank(decay_linear(correlation(IndNeutralize(vwap,ind),adv81,17),20),8)/rank(decay_linear(delta(close*0.524+vwap*0.476,4),16)))", 37)
def a093(p):
    x = G.indneutralize(p["vwap"], p.ind)
    a = G.ts_rank(G.decay_linear(G.correlation(x, _adv(p, 81), 17), 20), 8)
    y = 0.524434 * p["close"] + (1 - 0.524434) * p["vwap"]
    b = _r(G.decay_linear(G.delta(y, 4), 16))
    return G.safe_div(a, b)


@F("alpha_094", "((rank(vwap-ts_min(vwap,12))^ts_rank(correlation(ts_rank(vwap,20),ts_rank(adv60,4),18),3))*-1)", 38)
def a094(p):
    a = _r(p["vwap"] - G.ts_min(p["vwap"], 12))
    b = G.ts_rank(G.correlation(G.ts_rank(p["vwap"], 20), G.ts_rank(_adv(p, 60), 4), 18), 3)
    return -1 * G.safe_pow(a, b)


@F("alpha_095", "(rank(open-ts_min(open,12))<ts_rank((rank(correlation(sum((high+low)/2,19),sum(adv40,19),13))^5),12))", 32)
def a095(p):
    a = _r(p["open"] - G.ts_min(p["open"], 12))
    b = G.ts_rank(_r(G.correlation(G.ts_sum((p["high"] + p["low"]) / 2, 19),
                                    G.ts_sum(_adv(p, 40), 19), 13)) ** 5, 12)
    return _b2f(a < b)


@F("alpha_096", "(max(ts_rank(decay_linear(correlation(rank(vwap),rank(volume),4),4),8),ts_rank(decay_linear(ts_argmax(correlation(ts_rank(close,7),ts_rank(adv60,4),4),13),14),13))*-1)", 23)
def a096(p):
    a = G.ts_rank(G.decay_linear(G.correlation(_r(p["vwap"]), _r(p["vol"]), 4), 4), 8)
    b = G.ts_rank(G.decay_linear(G.ts_argmax(G.correlation(G.ts_rank(p["close"], 7),
                                                            G.ts_rank(_adv(p, 60), 4), 4), 13), 14), 13)
    return -1 * np.maximum(a, b)


@F("alpha_097", "((rank(decay_linear(delta(IndNeutralize(low*0.721+vwap*0.279,ind),4),20))-ts_rank(decay_linear(ts_rank(correlation(ts_rank(low,8),ts_rank(adv60,17),5),19),16),7))*-1)", 36)
def a097(p):
    x = 0.721001 * p["low"] + (1 - 0.721001) * p["vwap"]
    a = _r(G.decay_linear(G.delta(G.indneutralize(x, p.ind), 4), 20))
    b = G.ts_rank(G.decay_linear(G.ts_rank(G.correlation(G.ts_rank(p["low"], 8),
                                                          G.ts_rank(_adv(p, 60), 17), 5), 19), 16), 7)
    return -1 * (a - b)


@F("alpha_098", "(rank(decay_linear(correlation(vwap,sum(adv5,26),5),7))-rank(decay_linear(ts_rank(ts_argmin(correlation(rank(open),rank(adv15),21),9),7),8)))", 32)
def a098(p):
    a = _r(G.decay_linear(G.correlation(p["vwap"], G.ts_sum(_adv(p, 5), 26), 5), 7))
    b = _r(G.decay_linear(G.ts_rank(G.ts_argmin(G.correlation(_r(p["open"]), _r(_adv(p, 15)), 21), 9), 7), 8))
    return a - b


@F("alpha_099", "((rank(correlation(sum((high+low)/2,20),sum(adv60,20),9))<rank(correlation(low,volume,6)))*-1)", 29)
def a099(p):
    a = _r(G.correlation(G.ts_sum((p["high"] + p["low"]) / 2, 20), G.ts_sum(_adv(p, 60), 20), 9))
    b = _r(G.correlation(p["low"], p["vol"], 6))
    return -1 * _b2f(a < b)


@F("alpha_100", "(0-(1*((1.5*scale(indneutralize(indneutralize(rank(((close-low)-(high-close))/(high-low)*volume),ind),ind)))-scale(indneutralize((correlation(close,rank(adv20),5)-rank(ts_argmin(close,30))),ind)))*(volume/adv20)))", 35)
def a100(p):
    tmprank = _r(((p["close"] - p["low"]) - (p["high"] - p["close"])) / (p["high"] - p["low"]) * p["vol"])
    ind1 = G.indneutralize(tmprank, p.ind)
    ind2 = G.indneutralize(ind1, p.ind)
    x = G.correlation(p["close"], _r(_adv(p)), 5) - _r(G.ts_argmin(p["close"], 30))
    ind3 = G.indneutralize(x, p.ind)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(1.5 * G.scale(ind2) - G.scale(ind3)) * (p["vol"] / _adv(p))


@F("alpha_101", "((close-open)/((high-low)+0.001))", 1)
def a101(p):
    return (p["close"] - p["open"]) / ((p["high"] - p["low"]) + 0.001)
