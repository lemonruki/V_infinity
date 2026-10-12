# 因子库清单（自动生成，勿手改；`python scripts/export_library.py`）

状态：ok = 可计算、进入库内 W2（每个 1 次试验）；数据缺 = 快照里没有输入；重复 = 与主登记表或库内更早的公式每个截面排序完全相同或相反。sign_prior 是文献方向（Alpha101 / Alpha191 原式记 +1，Alpha158 记 0），不是检验结论。

| 来源 | ok | 数据缺 | 重复 | 合计 |
|---|---|---|---|---|
| alpha101 | 83 | 18 | 0 | 101 |
| alpha191 | 146 | 5 | 40 | 191 |
| alpha158 | 130 | 0 | 28 | 158 |
| 合计 | 359 | 23 | 68 | 450 |

可计算清单（登记顺序）的 sha256：`59a996681e2b1dc262b5f89912541728595dc399900c265b7035a68a684e2a9a`

| # | 名字 | 来源 | 状态 | sign_prior | 输入字段 | 回看 | 原式 | 说明 |
|---|---|---|---|---|---|---|---|---|
| 1 | a101_001 | alpha101 | ok | +1 | returns, close | 26 | `rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5` |  |
| 2 | a101_002 | alpha101 | ok | +1 | volume, close, open | 9 | `-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6)` |  |
| 3 | a101_003 | alpha101 | ok | +1 | open, volume | 10 | `-1 * correlation(rank(open), rank(volume), 10)` |  |
| 4 | a101_004 | alpha101 | ok | +1 | low | 9 | `-1 * Ts_Rank(rank(low), 9)` |  |
| 5 | a101_005 | alpha101 | ok | +1 | open, vwap, close | 10 | `rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap))))` |  |
| 6 | a101_006 | alpha101 | ok | +1 | open, volume | 10 | `-1 * correlation(open, volume, 10)` |  |
| 7 | a101_007 | alpha101 | ok | +1 | volume, close | 67 | `((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))` |  |
| 8 | a101_008 | alpha101 | ok | +1 | open, returns | 16 | `-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10)))` |  |
| 9 | a101_009 | alpha101 | ok | +1 | close | 6 | `((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))` |  |
| 10 | a101_010 | alpha101 | ok | +1 | close | 5 | `rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))` |  |
| 11 | a101_011 | alpha101 | ok | +1 | vwap, close, volume | 4 | `((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))` |  |
| 12 | a101_012 | alpha101 | ok | +1 | volume, close | 2 | `sign(delta(volume, 1)) * (-1 * delta(close, 1))` |  |
| 13 | a101_013 | alpha101 | ok | +1 | close, volume | 5 | `-1 * rank(covariance(rank(close), rank(volume), 5))` |  |
| 14 | a101_014 | alpha101 | ok | +1 | returns, open, volume | 10 | `(-1 * rank(delta(returns, 3))) * correlation(open, volume, 10)` |  |
| 15 | a101_015 | alpha101 | ok | +1 | high, volume | 6 | `-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3)` |  |
| 16 | a101_016 | alpha101 | ok | +1 | high, volume | 5 | `-1 * rank(covariance(rank(high), rank(volume), 5))` |  |
| 17 | a101_017 | alpha101 | ok | +1 | close, volume | 25 | `(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))` |  |
| 18 | a101_018 | alpha101 | ok | +1 | close, open | 10 | `-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10)))` |  |
| 19 | a101_019 | alpha101 | ok | +1 | close, returns | 251 | `((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))` |  |
| 20 | a101_020 | alpha101 | ok | +1 | open, high, close, low | 1 | `(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))` |  |
| 21 | a101_021 | alpha101 | ok | +1 | close, volume | 20 | `((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < (volume / adv20)) \|\| ((volume / adv20) == 1)) ? 1 : (-1 * 1))))` |  |
| 22 | a101_022 | alpha101 | ok | +1 | high, volume, close | 20 | `-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20)))` |  |
| 23 | a101_023 | alpha101 | ok | +1 | high | 20 | `(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)` |  |
| 24 | a101_024 | alpha101 | ok | +1 | close | 200 | `((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) \|\| ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ? (-1 * (close - ts_min(close, 100))) : (-1 * delta(close, 3)))` |  |
| 25 | a101_025 | alpha101 | ok | +1 | returns, volume, vwap, high, close | 20 | `rank(((((-1 * returns) * adv20) * vwap) * (high - close)))` |  |
| 26 | a101_026 | alpha101 | ok | +1 | volume, high | 13 | `-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)` |  |
| 27 | a101_027 | alpha101 | ok | +1 | volume, vwap | 8 | `((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1)` |  |
| 28 | a101_028 | alpha101 | ok | +1 | volume, low, high, close | 25 | `scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))` |  |
| 29 | a101_029 | alpha101 | ok | +1 | close, returns | 12 | `(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(delay((-1 * returns), 6), 5))` | 外层 min(x, 5) 按原文约定为 ts_min(x, 5)；product(·, 1)、sum(·, 1) 为恒等 |
| 30 | a101_030 | alpha101 | ok | +1 | close, volume | 20 | `(((1.0 - rank(((sign((close - delay(close, 1))) + sign((delay(close, 1) - delay(close, 2)))) + sign((delay(close, 2) - delay(close, 3)))))) * sum(volume, 5)) / sum(volume, 20))` |  |
| 31 | a101_031 | alpha101 | ok | +1 | close, volume, low | 32 | `((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) + rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))` |  |
| 32 | a101_032 | alpha101 | ok | +1 | close, vwap | 235 | `(scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230))))` |  |
| 33 | a101_033 | alpha101 | ok | +1 | open, close | 1 | `rank((-1 * ((1 - (open / close))^1)))` |  |
| 34 | a101_034 | alpha101 | ok | +1 | returns, close | 6 | `rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))` |  |
| 35 | a101_035 | alpha101 | ok | +1 | volume, close, high, low, returns | 33 | `((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))` |  |
| 36 | a101_036 | alpha101 | ok | +1 | close, open, volume, returns, vwap | 200 | `(((((2.21 * rank(correlation((close - open), delay(volume, 1), 15))) + (0.7 * rank((open - close)))) + (0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)))) + rank(abs(correlation(vwap, adv20, 6)))) + (0.6 * rank((((sum(close, 200) / 200) - open) * (close - open)))))` |  |
| 37 | a101_037 | alpha101 | ok | +1 | open, close | 201 | `(rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close)))` |  |
| 38 | a101_038 | alpha101 | ok | +1 | close, open | 10 | `((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))` |  |
| 39 | a101_039 | alpha101 | ok | +1 | close, volume, returns | 251 | `((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * (1 + rank(sum(returns, 250))))` |  |
| 40 | a101_040 | alpha101 | ok | +1 | high, volume | 10 | `((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))` |  |
| 41 | a101_041 | alpha101 | ok | +1 | high, low, vwap | 1 | `(((high * low)^0.5) - vwap)` |  |
| 42 | a101_042 | alpha101 | ok | +1 | vwap, close | 1 | `(rank((vwap - close)) / rank((vwap + close)))` |  |
| 43 | a101_043 | alpha101 | ok | +1 | volume, close | 40 | `(ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8))` |  |
| 44 | a101_044 | alpha101 | ok | +1 | high, volume | 5 | `(-1 * correlation(high, rank(volume), 5))` |  |
| 45 | a101_045 | alpha101 | ok | +1 | close, volume | 25 | `(-1 * ((rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2)) * rank(correlation(sum(close, 5), sum(close, 20), 2))))` |  |
| 46 | a101_046 | alpha101 | ok | +1 | close | 21 | `((0.25 < (((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10))) ? (-1 * 1) : (((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < 0) ? 1 : ((-1 * 1) * (close - delay(close, 1)))))` |  |
| 47 | a101_047 | alpha101 | ok | +1 | close, volume, high, vwap | 20 | `((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))` |  |
|  | a101_048 | alpha101 | 数据缺 |  |  |  | `(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1), 1), 250) * delta(close, 1)) / close), IndClass.subindustry) / sum(((delta(close, 1) / delay(close, 1))^2), 250))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 48 | a101_049 | alpha101 | ok | +1 | close | 21 | `(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.1)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))` |  |
| 49 | a101_050 | alpha101 | ok | +1 | volume, vwap | 10 | `(-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5))` |  |
| 50 | a101_051 | alpha101 | ok | +1 | close | 21 | `(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.05)) ? 1 : ((-1 * 1) * (close - delay(close, 1))))` |  |
| 51 | a101_052 | alpha101 | ok | +1 | low, returns, volume | 241 | `((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume, 5))` |  |
| 52 | a101_053 | alpha101 | ok | +1 | close, low, high | 10 | `(-1 * delta((((close - low) - (high - close)) / (close - low)), 9))` |  |
| 53 | a101_054 | alpha101 | ok | +1 | low, close, open, high | 1 | `((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))` |  |
| 54 | a101_055 | alpha101 | ok | +1 | close, low, high, volume | 18 | `(-1 * correlation(rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))), rank(volume), 6))` |  |
| 55 | a101_056 | alpha101 | ok | +1 | returns, cap | 11 | `(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))` | cap = total_mv（万元）；只进横截面 rank，单位不影响 |
| 56 | a101_057 | alpha101 | ok | +1 | close, vwap | 31 | `(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))` |  |
|  | a101_058 | alpha101 | 数据缺 |  |  |  | `(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, 3.92795), 7.89291), 5.50322))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
|  | a101_059 | alpha101 | 数据缺 |  |  |  | `(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197), 16.2289), 8.19648))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 57 | a101_060 | alpha101 | ok | +1 | close, low, high, volume | 10 | `(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))` |  |
| 58 | a101_061 | alpha101 | ok | +1 | vwap, volume | 198 | `(rank((vwap - ts_min(vwap, 16.1219))) < rank(correlation(vwap, adv180, 17.9282)))` |  |
| 59 | a101_062 | alpha101 | ok | +1 | vwap, volume, open, high, low | 51 | `((rank(correlation(vwap, sum(adv20, 22.4101), 9.91009)) < rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) + rank(high))))) * -1)` |  |
|  | a101_063 | alpha101 | 数据缺 |  |  |  | `((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 60 | a101_064 | alpha101 | ok | +1 | open, low, volume, high, vwap | 148 | `((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12.7054), sum(adv120, 12.7054), 16.6208)) < rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3.69741))) * -1)` |  |
| 61 | a101_065 | alpha101 | ok | +1 | open, vwap, volume | 74 | `((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8.6911), 6.40374)) < rank((open - ts_min(open, 13.635)))) * -1)` |  |
| 62 | a101_066 | alpha101 | ok | +1 | vwap, low, open, high | 17 | `((rank(decay_linear(delta(vwap, 3.51013), 7.23052)) + Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2))), 11.4157), 6.72611)) * -1)` |  |
|  | a101_067 | alpha101 | 数据缺 |  |  |  | `((rank((high - ts_min(high, 2.14593)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20, IndClass.subindustry), 6.02936))) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 63 | a101_068 | alpha101 | ok | +1 | high, volume, close, low | 36 | `((Ts_Rank(correlation(rank(high), rank(adv15), 8.91644), 13.9333) < rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1.06157))) * -1)` |  |
|  | a101_069 | alpha101 | 数据缺 |  |  |  | `((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4.92416), 9.0615)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
|  | a101_070 | alpha101 | 数据缺 |  |  |  | `((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), adv50, 17.8256), 17.9171)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 64 | a101_071 | alpha101 | ok | +1 | close, volume, low, open, vwap | 229 | `max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3.43976), Ts_Rank(adv180, 12.0647), 18.0175), 4.20501), 15.6948), Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16.4662), 4.4388))` |  |
| 65 | a101_072 | alpha101 | ok | +1 | high, low, volume, vwap | 58 | `(rank(decay_linear(correlation(((high + low) / 2), adv40, 8.93345), 10.1519)) / rank(decay_linear(correlation(Ts_Rank(vwap, 3.72469), Ts_Rank(volume, 18.5188), 6.86671), 2.95011)))` |  |
| 66 | a101_073 | alpha101 | ok | +1 | vwap, open, low | 23 | `(max(rank(decay_linear(delta(vwap, 4.72775), 2.91864)), Ts_Rank(decay_linear(((delta(((open * 0.147155) + (low * (1 - 0.147155))), 2.03608) / ((open * 0.147155) + (low * (1 - 0.147155)))) * -1), 3.33829), 16.7411)) * -1)` |  |
| 67 | a101_074 | alpha101 | ok | +1 | close, volume, high, vwap | 82 | `((rank(correlation(close, sum(adv30, 37.4843), 15.1365)) < rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))), rank(volume), 11.4791))) * -1)` |  |
| 68 | a101_075 | alpha101 | ok | +1 | vwap, volume, low | 62 | `(rank(correlation(vwap, volume, 4.24304)) < rank(correlation(rank(low), rank(adv50), 12.4413)))` |  |
|  | a101_076 | alpha101 | 数据缺 |  |  |  | `(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)), Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low, IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 69 | a101_077 | alpha101 | ok | +1 | high, low, vwap, volume | 48 | `min(rank(decay_linear(((((high + low) / 2) + high) - (vwap + high)), 20.0451)), rank(decay_linear(correlation(((high + low) / 2), adv40, 3.1614), 5.64125)))` |  |
| 70 | a101_078 | alpha101 | ok | +1 | low, vwap, volume | 65 | `(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19.7428), sum(adv40, 19.7428), 6.83313))^rank(correlation(rank(vwap), rank(volume), 5.77492)))` |  |
|  | a101_079 | alpha101 | 数据缺 |  |  |  | `(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973), Ts_Rank(adv150, 9.18637), 14.6644)))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
|  | a101_080 | alpha101 | 数据缺 |  |  |  | `((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high, adv10, 5.11456), 5.53756)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 71 | a101_081 | alpha101 | ok | +1 | vwap, volume | 81 | `((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49.6054), 8.47743))^4)), 14.9655))) < rank(correlation(rank(vwap), rank(volume), 5.07914))) * -1)` |  |
|  | a101_082 | alpha101 | 数据缺 |  |  |  | `(min(rank(decay_linear(delta(open, 1.46063), 14.8717)), Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector), ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131), 13.4283)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 72 | a101_083 | alpha101 | ok | +1 | high, low, close, volume, vwap | 7 | `((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) / (((high - low) / (sum(close, 5) / 5)) / (vwap - close)))` |  |
| 73 | a101_084 | alpha101 | ok | +1 | vwap, close | 36 | `SignedPower(Ts_Rank((vwap - ts_max(vwap, 15.3217)), 20.7127), delta(close, 4.96796))` |  |
| 74 | a101_085 | alpha101 | ok | +1 | high, close, volume, low | 39 | `(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9.61331))^rank(correlation(Ts_Rank(((high + low) / 2), 3.70596), Ts_Rank(volume, 10.1595), 7.11408)))` |  |
| 75 | a101_086 | alpha101 | ok | +1 | close, volume, open, vwap | 60 | `((Ts_Rank(correlation(close, sum(adv20, 14.7444), 6.00049), 20.4195) < rank(((open + close) - (vwap + open)))) * -1)` |  |
|  | a101_087 | alpha101 | 数据缺 |  |  |  | `(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1.91233), 2.65461)), Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 76 | a101_088 | alpha101 | ok | +1 | open, low, high, close, volume | 96 | `min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8.06882)), Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8.44728), Ts_Rank(adv60, 20.6966), 8.01266), 6.65053), 2.61957))` |  |
|  | a101_089 | alpha101 | 数据缺 |  |  |  | `(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, 6.94279), 5.51607), 3.79744) - Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), 3.48158), 10.1466), 15.3012))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
|  | a101_090 | alpha101 | 数据缺 |  |  |  | `((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
|  | a101_091 | alpha101 | 数据缺 |  |  |  | `((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) - rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 77 | a101_092 | alpha101 | ok | +1 | high, low, close, open, volume | 49 | `min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14.7221), 18.8683), Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7.58555), 6.94024), 6.80584))` |  |
|  | a101_093 | alpha101 | 数据缺 |  |  |  | `(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193), 19.848), 7.54455) / rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2.77377), 16.2664)))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 78 | a101_094 | alpha101 | ok | +1 | vwap, volume | 84 | `((rank((vwap - ts_min(vwap, 11.5783)))^Ts_Rank(correlation(Ts_Rank(vwap, 19.6462), Ts_Rank(adv60, 4.02992), 18.0926), 2.70756)) * -1)` |  |
| 79 | a101_095 | alpha101 | ok | +1 | open, high, low, volume | 82 | `(rank((open - ts_min(open, 12.4105))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19.1351), sum(adv40, 19.1351), 12.8742))^5), 11.7584))` |  |
| 80 | a101_096 | alpha101 | ok | +1 | vwap, volume, close | 106 | `(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3.83878), 4.16783), 8.38151), Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7.45404), Ts_Rank(adv60, 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)) * -1)` |  |
|  | a101_097 | alpha101 | 数据缺 |  |  |  | `((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), IndClass.industry), 3.3705), 20.4523)) - Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871), Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 81 | a101_098 | alpha101 | ok | +1 | vwap, volume, open | 57 | `(rank(decay_linear(correlation(vwap, sum(adv5, 26.4719), 4.58418), 7.18088)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))` |  |
| 82 | a101_099 | alpha101 | ok | +1 | high, low, volume | 87 | `((rank(correlation(sum(((high + low) / 2), 19.8975), sum(adv60, 19.8975), 8.8136)) < rank(correlation(low, volume, 6.28259))) * -1)` |  |
|  | a101_100 | alpha101 | 数据缺 |  |  |  | `(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) - scale(indneutralize((correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) * (volume / adv20))))` | IndNeutralize 需要 PIT 行业网格；sw_l1 只有当前截面，不进 ALLOWED_INPUTS（D-C8-5） |
| 83 | a101_101 | alpha101 | ok | +1 | close, open, high, low | 1 | `((close - open) / ((high - low) + .001))` | +.001 按原文保留（原文针对美股价格量级；这里价格为后复权价） |
| 84 | a191_001 | alpha191 | ok | +1 | volume, close, open | 7 | `(-1 * CORR(RANK(DELTA(LOG(VOLUME), 1)), RANK(((CLOSE - OPEN) / OPEN)), 6))` | 与 a101_002 相近（那里是 DELTA(LOG(VOLUME), 2)），不等价 |
| 85 | a191_002 | alpha191 | ok | +1 | close, low, high | 1 | `(-1 * DELTA((((CLOSE - LOW) - (HIGH - CLOSE)) / (HIGH - LOW)), 1))` |  |
| 86 | a191_003 | alpha191 | ok | +1 | close, low, high | 7 | `SUM((CLOSE=DELAY(CLOSE,1)?0:CLOSE-(CLOSE>DELAY(CLOSE,1)?MIN(LOW,DELAY(CLOSE,1)):MAX(HIGH,DELAY(CLOSE,1)))),6)` |  |
|  | a191_004 | alpha191 | 重复 |  | close, volume |  | `((((SUM(CLOSE, 8) / 8) + STD(CLOSE, 8)) < (SUM(CLOSE, 2) / 2)) ? (-1 * 1) : (((SUM(CLOSE, 2) / 2) < ((SUM(CLOSE, 8) / 8) - STD(CLOSE, 8))) ? 1 : (((1 < (VOLUME / MEAN(VOLUME,20))) \|\| ((VOLUME / MEAN(VOLUME,20)) == 1)) ? 1 : (-1 * 1))))` | 与 a101_021 重复：与 a101_021 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_005 | alpha191 | 重复 |  | volume, high |  | `(-1 * TSMAX(CORR(TSRANK(VOLUME, 5), TSRANK(HIGH, 5), 5), 3))` | 与 a101_026 重复：与 a101_026 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 87 | a191_006 | alpha191 | ok | +1 | open, high | 4 | `(RANK(SIGN(DELTA((((OPEN * 0.85) + (HIGH * 0.15))), 4)))* -1)` |  |
|  | a191_007 | alpha191 | 重复 |  | vwap, close, volume |  | `((RANK(MAX((VWAP - CLOSE), 3)) + RANK(MIN((VWAP - CLOSE), 3))) * RANK(DELTA(VOLUME, 3)))` | 与 a101_011 重复：与 a101_011 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 88 | a191_008 | alpha191 | ok | +1 | high, low, vwap | 4 | `RANK(DELTA(((((HIGH + LOW) / 2) * 0.2) + (VWAP * 0.8)), 4) * -1)` |  |
| 89 | a191_009 | alpha191 | ok | +1 | high, low, volume | 22 | `SMA(((HIGH+LOW)/2-(DELAY(HIGH,1)+DELAY(LOW,1))/2)*(HIGH-LOW)/VOLUME,7,2)` |  |
| 90 | a191_010 | alpha191 | ok | +1 | returns, close | 25 | `(RANK(MAX(((RET < 0) ? STD(RET, 20) : CLOSE)^2),5))` | 原文括号不配；按 RANK(TSMAX(((RET<0)?STD(RET,20):CLOSE)^2, 5)) 理解（MAX(x,5) 取 TSMAX） |
| 91 | a191_011 | alpha191 | ok | +1 | close, low, high, volume | 6 | `SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,6)` |  |
| 92 | a191_012 | alpha191 | ok | +1 | open, vwap, close | 10 | `(RANK((OPEN - (SUM(VWAP, 10) / 10)))) * (-1 * (RANK(ABS((CLOSE - VWAP)))))` | 与 a101_005 接近（那里是 ABS(RANK(CLOSE-VWAP))，这里是 RANK(ABS(CLOSE-VWAP))），不等价 |
|  | a191_013 | alpha191 | 重复 |  | high, low, vwap |  | `(((HIGH * LOW)^0.5) - VWAP)` | 与 a101_041 重复：与 a101_041 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 93 | a191_014 | alpha191 | ok | +1 | close | 5 | `CLOSE-DELAY(CLOSE,5)` |  |
| 94 | a191_015 | alpha191 | ok | +1 | open, close | 1 | `OPEN/DELAY(CLOSE,1)-1` |  |
|  | a191_016 | alpha191 | 重复 |  | volume, vwap |  | `(-1 * TSMAX(RANK(CORR(RANK(VOLUME), RANK(VWAP), 5)), 5))` | 与 a101_050 重复：与 a101_050 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 95 | a191_017 | alpha191 | ok | +1 | vwap, close | 15 | `RANK((VWAP - MAX(VWAP, 15)))^DELTA(CLOSE, 5)` | 原文 MAX(VWAP, 15) 按 Alpha101 原意理解为 TSMAX(VWAP, 15)（第二个参数是窗口长度，不是逐元素比较） |
|  | a191_018 | alpha191 | 重复 |  |  |  | `CLOSE/DELAY(CLOSE,5)` | 与 mom_5 重复：CLOSE/DELAY(CLOSE,5) = mom_5 + 1（后复权收盘价），截面排序完全相同 |
|  | a191_019 | alpha191 | 重复 |  | close |  | `(CLOSE<DELAY(CLOSE,5)?(CLOSE-DELAY(CLOSE,5))/DELAY(CLOSE,5):(CLOSE=DELAY(CLOSE,5)?0:(CLOSE-DELAY(CLOSE,5))/CLOSE))` | 与 mom_5 重复：两段都是 CLOSE/DELAY(CLOSE,5) 的严格递增函数，每个截面排序与 mom_5 完全相同 |
| 96 | a191_020 | alpha191 | ok | +1 | close | 6 | `(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*100` |  |
| 97 | a191_021 | alpha191 | ok | +1 | close | 11 | `REGBETA(MEAN(CLOSE,6),SEQUENCE(6))` |  |
| 98 | a191_022 | alpha191 | ok | +1 | close | 45 | `SMA(((CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6)-DELAY((CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6),3)),12,1)` |  |
| 99 | a191_023 | alpha191 | ok | +1 | close | 80 | `SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)/(SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)+SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1))*100` |  |
| 100 | a191_024 | alpha191 | ok | +1 | close | 20 | `SMA(CLOSE-DELAY(CLOSE,5),5,1)` |  |
|  | a191_025 | alpha191 | 重复 |  | close, volume, returns |  | `((-1 * RANK((DELTA(CLOSE, 7) * (1 - RANK(DECAYLINEAR((VOLUME / MEAN(VOLUME,20)), 9)))))) * (1 + RANK(SUM(RET, 250))))` | 与 a101_039 重复：与 a101_039 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 101 | a191_026 | alpha191 | ok | +1 | close, vwap | 235 | `((((SUM(CLOSE, 7) / 7) - CLOSE)) + ((CORR(VWAP, DELAY(CLOSE, 5), 230))))` |  |
| 102 | a191_027 | alpha191 | ok | +1 | close | 18 | `WMA((CLOSE-DELAY(CLOSE,3))/DELAY(CLOSE,3)*100+(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*100,12)` |  |
| 103 | a191_028 | alpha191 | ok | +1 | close, low, high | 27 | `3*SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1)-2*SMA(SMA((CLOSE-TSMIN(LOW,9))/(MAX(HIGH,9)-TSMAX(LOW,9))*100,3,1),3,1)` | 笔误修正：第二项分母 MAX(HIGH,9)-TSMAX(LOW,9) 按 KDJ 的 J 线改为 TSMAX(HIGH,9)-TSMIN(LOW,9) |
| 104 | a191_029 | alpha191 | ok | +1 | close, volume | 6 | `(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*VOLUME` |  |
|  | a191_030 | alpha191 | 数据缺 |  |  |  | `WMA((REGRESI(CLOSE/DELAY(CLOSE)-1,MKT,SMB,HML,60))^2,20)` | 需要 MKT / SMB / HML 三因子日收益序列，快照里没有 |
| 105 | a191_031 | alpha191 | ok | +1 | close | 12 | `(CLOSE-MEAN(CLOSE,12))/MEAN(CLOSE,12)*100` |  |
|  | a191_032 | alpha191 | 重复 |  | high, volume |  | `(-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))` | 与 a101_015 重复：与 a101_015 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_033 | alpha191 | 重复 |  | low, returns, volume |  | `((((-1 * TSMIN(LOW, 5)) + DELAY(TSMIN(LOW, 5), 5)) * RANK(((SUM(RET, 240) - SUM(RET, 20)) / 220))) * TSRANK(VOLUME, 5))` | 与 a101_052 重复：与 a101_052 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_034 | alpha191 | 重复 |  |  |  | `MEAN(CLOSE,12)/CLOSE` | 与 a191_031 重复：a191_031 = 100 × (CLOSE/MEAN(CLOSE,12) − 1) = 100 × (1/本式 − 1)，本式为正，截面排序完全相反 |
| 106 | a191_035 | alpha191 | ok | +1 | open, volume | 24 | `(MIN(RANK(DECAYLINEAR(DELTA(OPEN, 1), 15)), RANK(DECAYLINEAR(CORR((VOLUME), ((OPEN * 0.65) + (OPEN *0.35)), 17),7))) * -1)` | (OPEN*0.65)+(OPEN*0.35) 照原文就是 OPEN |
| 107 | a191_036 | alpha191 | ok | +1 | volume, vwap | 8 | `RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP)), 6), 2)` | 笔误修正：括号错位，按 RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2)) 实现 |
|  | a191_037 | alpha191 | 重复 |  | open, returns |  | `(-1 * RANK(((SUM(OPEN, 5) * SUM(RET, 5)) - DELAY((SUM(OPEN, 5) * SUM(RET, 5)), 10))))` | 与 a101_008 重复：与 a101_008 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_038 | alpha191 | 重复 |  | high |  | `(((SUM(HIGH, 20) / 20) < HIGH) ? (-1 * DELTA(HIGH, 2)) : 0)` | 与 a101_023 重复：与 a101_023 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 108 | a191_039 | alpha191 | ok | +1 | close, vwap, open, volume | 243 | `((RANK(DECAYLINEAR(DELTA((CLOSE), 2),8)) - RANK(DECAYLINEAR(CORR(((VWAP * 0.3) + (OPEN * 0.7)), SUM(MEAN(VOLUME,180), 37), 14), 12))) * -1)` |  |
| 109 | a191_040 | alpha191 | ok | +1 | close, volume | 27 | `SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:0),26)/SUM((CLOSE<=DELAY(CLOSE,1)?VOLUME:0),26)*100` |  |
| 110 | a191_041 | alpha191 | ok | +1 | vwap | 8 | `(RANK(MAX(DELTA((VWAP), 3), 5))* -1)` | 原文 MAX(x, 5) 按 Alpha101 原意理解为 TSMAX(x, 5)（第二个参数是窗口长度，不是逐元素比较） |
|  | a191_042 | alpha191 | 重复 |  | high, volume |  | `((-1 * RANK(STD(HIGH, 10))) * CORR(HIGH, VOLUME, 10))` | 与 a101_040 重复：与 a101_040 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 111 | a191_043 | alpha191 | ok | +1 | close, volume | 7 | `SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),6)` |  |
| 112 | a191_044 | alpha191 | ok | +1 | low, volume, vwap | 28 | `(TSRANK(DECAYLINEAR(CORR(((LOW )), MEAN(VOLUME,10), 7), 6),4) + TSRANK(DECAYLINEAR(DELTA((VWAP), 3), 10), 15))` |  |
| 113 | a191_045 | alpha191 | ok | +1 | close, open, vwap, volume | 165 | `(RANK(DELTA((((CLOSE * 0.6) + (OPEN *0.4))), 1)) * RANK(CORR(VWAP, MEAN(VOLUME,150), 15)))` |  |
| 114 | a191_046 | alpha191 | ok | +1 | close | 24 | `(MEAN(CLOSE,3)+MEAN(CLOSE,6)+MEAN(CLOSE,12)+MEAN(CLOSE,24))/(4*CLOSE)` |  |
| 115 | a191_047 | alpha191 | ok | +1 | high, close, low | 33 | `SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,9,1)` |  |
| 116 | a191_048 | alpha191 | ok | +1 | close, volume | 20 | `(-1*((RANK(((SIGN((CLOSE - DELAY(CLOSE, 1))) + SIGN((DELAY(CLOSE, 1) - DELAY(CLOSE, 2)))) + SIGN((DELAY(CLOSE, 2) - DELAY(CLOSE, 3)))))) * SUM(VOLUME, 5)) / SUM(VOLUME, 20))` |  |
| 117 | a191_049 | alpha191 | ok | +1 | high, low | 13 | `SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/(SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))` |  |
|  | a191_050 | alpha191 | 重复 |  |  |  | `SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/(SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))-SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/(SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))` | 与 a191_049 重复：记 a191_049 = dn/(dn+up)，本式 = up/(up+dn) − dn/(dn+up) = 1 − 2 × a191_049，截面排序完全相反 |
|  | a191_051 | alpha191 | 重复 |  |  |  | `SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)/(SUM(((HIGH+LOW)<=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12)+SUM(((HIGH+LOW)>=(DELAY(HIGH,1)+DELAY(LOW,1))?0:MAX(ABS(HIGH-DELAY(HIGH,1)),ABS(LOW-DELAY(LOW,1)))),12))` | 与 a191_049 重复：本式 = up/(up+dn) = 1 − a191_049（分母相同），截面排序完全相反 |
| 118 | a191_052 | alpha191 | ok | +1 | high, low, close | 27 | `SUM(MAX(0,HIGH-DELAY((HIGH+LOW+CLOSE)/3,1)),26)/SUM(MAX(0,DELAY((HIGH+LOW+CLOSE)/3,1)-LOW),26)*100` |  |
| 119 | a191_053 | alpha191 | ok | +1 | close | 13 | `COUNT(CLOSE>DELAY(CLOSE,1),12)/12*100` |  |
| 120 | a191_054 | alpha191 | ok | +1 | close, open | 10 | `(-1 * RANK((STD(ABS(CLOSE - OPEN)) + (CLOSE - OPEN)) + CORR(CLOSE, OPEN,10)))` | 原文 STD 缺窗口，取 10（与同式 CORR 窗口一致）；Alpha101 #18 同式用 stddev(abs(close-open), 5) |
| 121 | a191_055 | alpha191 | ok | +1 | close, open, high, low | 21 | `SUM(16*(CLOSE-DELAY(CLOSE,1)+(CLOSE-OPEN)/2+DELAY(CLOSE,1)-DELAY(OPEN,1))/((ABS(HIGH-DELAY(CLOSE,1))>ABS(LOW-DELAY(CLOSE,1)) & ABS(HIGH-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1))?ABS(HIGH-DELAY(CLOSE,1))+ABS(LOW-DELAY(CLOSE,1))/2+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:(ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1)) & ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(CLOSE,1))?ABS(LOW-DELAY(CLOSE,1))+ABS(HIGH-DELAY(CLOSE,1))/2+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:ABS(HIGH-DELAY(LOW,1))+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4)))*MAX(ABS(HIGH-DELAY(CLOSE,1)),ABS(LOW-DELAY(CLOSE,1))),20)` |  |
| 122 | a191_056 | alpha191 | ok | +1 | open, high, low, volume | 72 | `(RANK((OPEN - TSMIN(OPEN, 12))) < RANK((RANK(CORR(SUM(((HIGH + LOW) / 2), 19), SUM(MEAN(VOLUME,40), 19), 13))^5)))` |  |
| 123 | a191_057 | alpha191 | ok | +1 | close, low, high | 18 | `SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1)` |  |
| 124 | a191_058 | alpha191 | ok | +1 | close | 21 | `COUNT(CLOSE>DELAY(CLOSE,1),20)/20*100` |  |
| 125 | a191_059 | alpha191 | ok | +1 | close, low, high | 21 | `SUM((CLOSE=DELAY(CLOSE,1)?0:CLOSE-(CLOSE>DELAY(CLOSE,1)?MIN(LOW,DELAY(CLOSE,1)):MAX(HIGH,DELAY(CLOSE,1)))),20)` |  |
| 126 | a191_060 | alpha191 | ok | +1 | close, low, high, volume | 20 | `SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,20)` |  |
| 127 | a191_061 | alpha191 | ok | +1 | vwap, low, volume | 105 | `(MAX(RANK(DECAYLINEAR(DELTA(VWAP, 1), 12)), RANK(DECAYLINEAR(RANK(CORR((LOW),MEAN(VOLUME,80), 8)), 17))) * -1)` |  |
|  | a191_062 | alpha191 | 重复 |  | high, volume |  | `(-1 * CORR(HIGH, RANK(VOLUME), 5))` | 与 a101_044 重复：与 a101_044 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 128 | a191_063 | alpha191 | ok | +1 | close | 19 | `SMA(MAX(CLOSE-DELAY(CLOSE,1),0),6,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),6,1)*100` |  |
| 129 | a191_064 | alpha191 | ok | +1 | vwap, volume, close | 91 | `(MAX(RANK(DECAYLINEAR(CORR(RANK(VWAP), RANK(VOLUME), 4), 4)), RANK(DECAYLINEAR(MAX(CORR(RANK(CLOSE), RANK(MEAN(VOLUME,60)), 4), 13), 14))) * -1)` | 原文 内层 MAX(CORR(...), 13) 按 Alpha101 原意理解为 TSMAX(CORR(...), 13)（第二个参数是窗口长度，不是逐元素比较）；外层 MAX 是两项逐元素 |
| 130 | a191_065 | alpha191 | ok | +1 | close | 6 | `MEAN(CLOSE,6)/CLOSE` |  |
|  | a191_066 | alpha191 | 重复 |  |  |  | `(CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6)*100` | 与 a191_065 重复：本式 = 100 × (1/a191_065 − 1)，a191_065 为正，截面排序完全相反 |
| 131 | a191_067 | alpha191 | ok | +1 | close | 73 | `SMA(MAX(CLOSE-DELAY(CLOSE,1),0),24,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),24,1)*100` |  |
| 132 | a191_068 | alpha191 | ok | +1 | high, low, volume | 46 | `SMA(((HIGH+LOW)/2-(DELAY(HIGH,1)+DELAY(LOW,1))/2)*(HIGH-LOW)/VOLUME,15,2)` |  |
| 133 | a191_069 | alpha191 | ok | +1 | open, high, low | 21 | `(SUM(DTM,20)>SUM(DBM,20)?(SUM(DTM,20)-SUM(DBM,20))/SUM(DTM,20):(SUM(DTM,20)=SUM(DBM,20)?0:(SUM(DTM,20)-SUM(DBM,20))/SUM(DBM,20)))` |  |
| 134 | a191_070 | alpha191 | ok | +1 | amount | 6 | `STD(AMOUNT,6)` |  |
| 135 | a191_071 | alpha191 | ok | +1 | close | 24 | `(CLOSE-MEAN(CLOSE,24))/MEAN(CLOSE,24)*100` |  |
| 136 | a191_072 | alpha191 | ok | +1 | high, close, low | 51 | `SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,15,1)` |  |
| 137 | a191_073 | alpha191 | ok | +1 | close, volume, vwap | 35 | `((TSRANK(DECAYLINEAR(DECAYLINEAR(CORR((CLOSE), VOLUME, 10), 16), 4), 5) - RANK(DECAYLINEAR(CORR(VWAP, MEAN(VOLUME,30), 4),3))) * -1)` |  |
| 138 | a191_074 | alpha191 | ok | +1 | low, vwap, volume | 67 | `(RANK(CORR(SUM(((LOW * 0.35) + (VWAP * 0.65)), 20), SUM(MEAN(VOLUME,40), 20), 7)) + RANK(CORR(RANK(VWAP), RANK(VOLUME), 6)))` |  |
|  | a191_075 | alpha191 | 数据缺 |  |  |  | `COUNT(CLOSE>OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50)/COUNT(BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50)` | 需要基准指数日行情（BANCHMARKINDEXOPEN / BANCHMARKINDEXCLOSE），快照里没有 |
| 139 | a191_076 | alpha191 | ok | +1 | close, volume | 21 | `STD(ABS((CLOSE/DELAY(CLOSE,1)-1))/VOLUME,20)/MEAN(ABS((CLOSE/DELAY(CLOSE,1)-1))/VOLUME,20)` |  |
| 140 | a191_077 | alpha191 | ok | +1 | high, low, vwap, volume | 49 | `MIN(RANK(DECAYLINEAR(((((HIGH + LOW) / 2) + HIGH) - (VWAP + HIGH)), 20)), RANK(DECAYLINEAR(CORR(((HIGH + LOW) / 2), MEAN(VOLUME,40), 3), 6)))` |  |
| 141 | a191_078 | alpha191 | ok | +1 | high, low, close | 23 | `((HIGH+LOW+CLOSE)/3-MA((HIGH+LOW+CLOSE)/3,12))/(0.015*MEAN(ABS(CLOSE-MEAN((HIGH+LOW+CLOSE)/3,12)),12))` | 分母照原文用 ABS(CLOSE − MEAN(TP,12))（标准 CCI 用 TP），未改 |
| 142 | a191_079 | alpha191 | ok | +1 | close | 37 | `SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100` |  |
| 143 | a191_080 | alpha191 | ok | +1 | volume | 5 | `(VOLUME-DELAY(VOLUME,5))/DELAY(VOLUME,5)*100` |  |
| 144 | a191_081 | alpha191 | ok | +1 | volume | 63 | `SMA(VOLUME,21,2)` |  |
| 145 | a191_082 | alpha191 | ok | +1 | high, close, low | 66 | `SMA((TSMAX(HIGH,6)-CLOSE)/(TSMAX(HIGH,6)-TSMIN(LOW,6))*100,20,1)` |  |
|  | a191_083 | alpha191 | 重复 |  | high, volume |  | `(-1 * RANK(COVIANCE(RANK(HIGH), RANK(VOLUME), 5)))` | 与 a101_016 重复：与 a101_016 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 146 | a191_084 | alpha191 | ok | +1 | close, volume | 21 | `SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),20)` |  |
|  | a191_085 | alpha191 | 重复 |  | volume, close |  | `(TSRANK((VOLUME / MEAN(VOLUME,20)), 20) * TSRANK((-1 * DELTA(CLOSE, 7)), 8))` | 与 a101_043 重复：与 a101_043 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_086 | alpha191 | 重复 |  | close |  | `((0.25 < (((DELAY(CLOSE, 20) - DELAY(CLOSE, 10)) / 10) - ((DELAY(CLOSE, 10) - CLOSE) / 10))) ? (-1 * 1) : (((((DELAY(CLOSE, 20) - DELAY(CLOSE, 10)) / 10) - ((DELAY(CLOSE, 10) - CLOSE) / 10)) < 0) ? 1 : ((-1 * 1) * (CLOSE - DELAY(CLOSE, 1)))))` | 与 a101_046 重复：与 a101_046 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 147 | a191_087 | alpha191 | ok | +1 | vwap, low, open, high | 18 | `((RANK(DECAYLINEAR(DELTA(VWAP, 4), 7)) + TSRANK(DECAYLINEAR(((((LOW * 0.9) + (LOW * 0.1)) - VWAP) / (OPEN - ((HIGH + LOW) / 2))), 11), 7)) * -1)` | (LOW*0.9)+(LOW*0.1) 照原文就是 LOW |
|  | a191_088 | alpha191 | 重复 |  |  |  | `(CLOSE-DELAY(CLOSE,20))/DELAY(CLOSE,20)*100` | 与 mom_20 重复：本式 = 100 × mom_20（后复权收盘价 20 日收益），截面排序完全相同 |
| 148 | a191_089 | alpha191 | ok | +1 | close | 111 | `2*(SMA(CLOSE,13,2)-SMA(CLOSE,27,2)-SMA(SMA(CLOSE,13,2)-SMA(CLOSE,27,2),10,2))` |  |
| 149 | a191_090 | alpha191 | ok | +1 | vwap, volume | 5 | `(RANK(CORR(RANK(VWAP), RANK(VOLUME), 5)) * -1)` |  |
| 150 | a191_091 | alpha191 | ok | +1 | close, volume, low | 45 | `((RANK((CLOSE - MAX(CLOSE, 5)))*RANK(CORR((MEAN(VOLUME,40)), LOW, 5))) * -1)` | 原文 MAX(CLOSE, 5) 按 Alpha101 原意理解为 TSMAX(CLOSE, 5)（第二个参数是窗口长度，不是逐元素比较） |
| 151 | a191_092 | alpha191 | ok | +1 | close, vwap, volume | 213 | `(MAX(RANK(DECAYLINEAR(DELTA(((CLOSE * 0.35) + (VWAP *0.65)), 2), 3)), TSRANK(DECAYLINEAR(ABS(CORR((MEAN(VOLUME,180)), CLOSE, 13)), 5), 15)) * -1)` |  |
| 152 | a191_093 | alpha191 | ok | +1 | open, low | 21 | `SUM((OPEN>=DELAY(OPEN,1)?0:MAX((OPEN-LOW),(OPEN-DELAY(OPEN,1)))),20)` |  |
| 153 | a191_094 | alpha191 | ok | +1 | close, volume | 31 | `SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<DELAY(CLOSE,1)?-VOLUME:0)),30)` |  |
| 154 | a191_095 | alpha191 | ok | +1 | amount | 20 | `STD(AMOUNT,20)` |  |
| 155 | a191_096 | alpha191 | ok | +1 | close, low, high | 27 | `SMA(SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1),3,1)` |  |
| 156 | a191_097 | alpha191 | ok | +1 | volume | 10 | `STD(VOLUME,10)` |  |
|  | a191_098 | alpha191 | 重复 |  | close |  | `((((DELTA((SUM(CLOSE, 100) / 100), 100) / DELAY(CLOSE, 100)) < 0.05) \|\| ((DELTA((SUM(CLOSE, 100) / 100), 100) / DELAY(CLOSE, 100)) == 0.05)) ? (-1 * (CLOSE - TSMIN(CLOSE, 100))) : (-1 * DELTA(CLOSE, 3)))` | 与 a101_024 重复：与 a101_024 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_099 | alpha191 | 重复 |  | close, volume |  | `(-1 * RANK(COVIANCE(RANK(CLOSE), RANK(VOLUME), 5)))` | 与 a101_013 重复：与 a101_013 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 157 | a191_100 | alpha191 | ok | +1 | volume | 20 | `STD(VOLUME,20)` |  |
| 158 | a191_101 | alpha191 | ok | +1 | close, volume, high, vwap | 82 | `((RANK(CORR(CLOSE, SUM(MEAN(VOLUME,30), 37), 15)) < RANK(CORR(RANK(((HIGH * 0.1) + (VWAP * 0.9))), RANK(VOLUME), 11))) * -1)` |  |
| 159 | a191_102 | alpha191 | ok | +1 | volume | 19 | `SMA(MAX(VOLUME-DELAY(VOLUME,1),0),6,1)/SMA(ABS(VOLUME-DELAY(VOLUME,1)),6,1)*100` |  |
| 160 | a191_103 | alpha191 | ok | +1 | low | 20 | `((20-LOWDAY(LOW,20))/20)*100` |  |
|  | a191_104 | alpha191 | 重复 |  | high, volume, close |  | `(-1 * (DELTA(CORR(HIGH, VOLUME, 5), 5) * RANK(STD(CLOSE, 20))))` | 与 a101_022 重复：与 a101_022 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_105 | alpha191 | 重复 |  |  |  | `(-1 * CORR(RANK(OPEN), RANK(VOLUME), 10))` | 与 a101_003 重复：与 a101_003（-1 * correlation(rank(open), rank(volume), 10)）逐字相同 |
| 161 | a191_106 | alpha191 | ok | +1 | close | 20 | `CLOSE-DELAY(CLOSE,20)` |  |
|  | a191_107 | alpha191 | 重复 |  | open, high, close, low |  | `(((-1 * RANK((OPEN - DELAY(HIGH, 1)))) * RANK((OPEN - DELAY(CLOSE, 1)))) * RANK((OPEN - DELAY(LOW, 1))))` | 与 a101_020 重复：与 a101_020 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 162 | a191_108 | alpha191 | ok | +1 | high, vwap, volume | 126 | `((RANK((HIGH - MIN(HIGH, 2)))^RANK(CORR((VWAP), (MEAN(VOLUME,120)), 6))) * -1)` | 原文 MIN(HIGH, 2) 按 Alpha101 原意理解为 TSMIN(HIGH, 2)（第二个参数是窗口长度，不是逐元素比较） |
| 163 | a191_109 | alpha191 | ok | +1 | high, low | 60 | `SMA(HIGH-LOW,10,2)/SMA(SMA(HIGH-LOW,10,2),10,2)` |  |
| 164 | a191_110 | alpha191 | ok | +1 | high, close, low | 21 | `SUM(MAX(0,HIGH-DELAY(CLOSE,1)),20)/SUM(MAX(0,DELAY(CLOSE,1)-LOW),20)*100` |  |
| 165 | a191_111 | alpha191 | ok | +1 | volume, close, low, high | 33 | `SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),11,2)-SMA(VOL*((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW),4,2)` | VOL 即 VOLUME |
| 166 | a191_112 | alpha191 | ok | +1 | close | 13 | `(SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)-SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12))/(SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)+SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12))*100` |  |
|  | a191_113 | alpha191 | 重复 |  | close, volume |  | `(-1 * ((RANK((SUM(DELAY(CLOSE, 5), 20) / 20)) * CORR(CLOSE, VOLUME, 2)) * RANK(CORR(SUM(CLOSE, 5), SUM(CLOSE, 20), 2))))` | 与 a101_045 重复：与 a101_045 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a191_114 | alpha191 | 重复 |  | high, low, close, volume, vwap |  | `((RANK(DELAY(((HIGH - LOW) / (SUM(CLOSE, 5) / 5)), 2)) * RANK(RANK(VOLUME))) / (((HIGH - LOW) / (SUM(CLOSE, 5) / 5)) / (VWAP - CLOSE)))` | 与 a101_083 重复：与 a101_083 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 167 | a191_115 | alpha191 | ok | +1 | high, close, volume, low | 40 | `(RANK(CORR(((HIGH * 0.9) + (CLOSE * 0.1)), MEAN(VOLUME,30), 10))^RANK(CORR(TSRANK(((HIGH + LOW) / 2), 4), TSRANK(VOLUME, 10), 7)))` |  |
| 168 | a191_116 | alpha191 | ok | +1 | close | 20 | `REGBETA(CLOSE,SEQUENCE,20)` |  |
|  | a191_117 | alpha191 | 重复 |  | volume, close, high, low, returns |  | `((TSRANK(VOLUME, 32) * (1 - TSRANK(((CLOSE + HIGH) - LOW), 16))) * (1 - TSRANK(RET, 32)))` | 与 a101_035 重复：与 a101_035 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 169 | a191_118 | alpha191 | ok | +1 | high, open, low | 20 | `SUM(HIGH-OPEN,20)/SUM(OPEN-LOW,20)*100` |  |
| 170 | a191_119 | alpha191 | ok | +1 | vwap, volume, open | 60 | `(RANK(DECAYLINEAR(CORR(VWAP, SUM(MEAN(VOLUME,5), 26), 5), 7)) - RANK(DECAYLINEAR(TSRANK(MIN(CORR(RANK(OPEN), RANK(MEAN(VOLUME,15)), 21), 9), 7), 8)))` | 原文 MIN(CORR(...), 9) 按 Alpha101 原意理解为 TSMIN(CORR(...), 9)（第二个参数是窗口长度，不是逐元素比较） |
|  | a191_120 | alpha191 | 重复 |  | vwap, close |  | `(RANK((VWAP - CLOSE)) / RANK((VWAP + CLOSE)))` | 与 a101_042 重复：与 a101_042 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 171 | a191_121 | alpha191 | ok | +1 | vwap, volume | 83 | `((RANK((VWAP - MIN(VWAP, 12)))^TSRANK(CORR(TSRANK(VWAP, 20), TSRANK(MEAN(VOLUME,60), 2), 18), 3)) * -1)` | 原文 MIN(VWAP, 12) 按 Alpha101 原意理解为 TSMIN(VWAP, 12)（第二个参数是窗口长度，不是逐元素比较） |
| 172 | a191_122 | alpha191 | ok | +1 | close | 118 | `(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2)-DELAY(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2),1))/DELAY(SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2),1)` |  |
| 173 | a191_123 | alpha191 | ok | +1 | high, low, volume | 89 | `((RANK(CORR(SUM(((HIGH + LOW) / 2), 20), SUM(MEAN(VOLUME,60), 20), 9)) < RANK(CORR(LOW, VOLUME, 6))) * -1)` |  |
| 174 | a191_124 | alpha191 | ok | +1 | close, vwap | 31 | `(CLOSE - VWAP) / DECAYLINEAR(RANK(TSMAX(CLOSE, 30)),2)` |  |
| 175 | a191_125 | alpha191 | ok | +1 | vwap, volume, close | 117 | `(RANK(DECAYLINEAR(CORR((VWAP), MEAN(VOLUME,80),17), 20)) / RANK(DECAYLINEAR(DELTA(((CLOSE * 0.5) + (VWAP * 0.5)), 3), 16)))` |  |
| 176 | a191_126 | alpha191 | ok | +1 | close, high, low | 0 | `(CLOSE+HIGH+LOW)/3` |  |
| 177 | a191_127 | alpha191 | ok | +1 | close | 23 | `(MEAN((100*(CLOSE-MAX(CLOSE,12))/(MAX(CLOSE,12)))^2))^(1/2)` | 笔误修正：外层 MEAN 缺窗口，取 12；MAX(CLOSE,12) 按 TSMAX(CLOSE,12) 理解（溃疡指数） |
| 178 | a191_128 | alpha191 | ok | +1 | high, low, close, volume | 15 | `100-(100/(1+SUM(((HIGH+LOW+CLOSE)/3>DELAY((HIGH+LOW+CLOSE)/3,1)?(HIGH+LOW+CLOSE)/3*VOLUME:0),14)/SUM(((HIGH+LOW+CLOSE)/3<DELAY((HIGH+LOW+CLOSE)/3,1)?(HIGH+LOW+CLOSE)/3*VOLUME:0),14)))` |  |
| 179 | a191_129 | alpha191 | ok | +1 | close | 13 | `SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12)` |  |
| 180 | a191_130 | alpha191 | ok | +1 | high, low, volume, vwap | 59 | `(RANK(DECAYLINEAR(CORR(((HIGH + LOW) / 2), MEAN(VOLUME,40), 9), 10)) / RANK(DECAYLINEAR(CORR(RANK(VWAP), RANK(VOLUME), 7),3)))` |  |
| 181 | a191_131 | alpha191 | ok | +1 | vwap, close, volume | 86 | `(RANK(DELAT(VWAP, 1))^TSRANK(CORR(CLOSE,MEAN(VOLUME,50), 18), 18))` | 笔误修正：DELAT → DELTA |
| 182 | a191_132 | alpha191 | ok | +1 | amount | 20 | `MEAN(AMOUNT,20)` |  |
| 183 | a191_133 | alpha191 | ok | +1 | high, low | 20 | `((20-HIGHDAY(HIGH,20))/20)*100-((20-LOWDAY(LOW,20))/20)*100` |  |
| 184 | a191_134 | alpha191 | ok | +1 | close, volume | 12 | `(CLOSE-DELAY(CLOSE,12))/DELAY(CLOSE,12)*VOLUME` |  |
| 185 | a191_135 | alpha191 | ok | +1 | close | 81 | `SMA(DELAY(CLOSE/DELAY(CLOSE,20),1),20,1)` |  |
|  | a191_136 | alpha191 | 重复 |  | returns, open, volume |  | `((-1 * RANK(DELTA(RET, 3))) * CORR(OPEN, VOLUME, 10))` | 与 a101_014 重复：与 a101_014 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 186 | a191_137 | alpha191 | ok | +1 | close, open, high, low | 1 | `16*(CLOSE-DELAY(CLOSE,1)+(CLOSE-OPEN)/2+DELAY(CLOSE,1)-DELAY(OPEN,1))/((ABS(HIGH-DELAY(CLOSE,1))>ABS(LOW-DELAY(CLOSE,1)) & ABS(HIGH-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1))?ABS(HIGH-DELAY(CLOSE,1))+ABS(LOW-DELAY(CLOSE,1))/2+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:(ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(LOW,1)) & ABS(LOW-DELAY(CLOSE,1))>ABS(HIGH-DELAY(CLOSE,1))?ABS(LOW-DELAY(CLOSE,1))+ABS(HIGH-DELAY(CLOSE,1))/2+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4:ABS(HIGH-DELAY(LOW,1))+ABS(DELAY(CLOSE,1)-DELAY(OPEN,1))/4)))*MAX(ABS(HIGH-DELAY(CLOSE,1)),ABS(LOW-DELAY(CLOSE,1)))` |  |
| 187 | a191_138 | alpha191 | ok | +1 | low, vwap, volume | 124 | `((RANK(DECAYLINEAR(DELTA((((LOW * 0.7) + (VWAP *0.3))), 3), 20)) - TSRANK(DECAYLINEAR(TSRANK(CORR(TSRANK(LOW, 8), TSRANK(MEAN(VOLUME,60), 17), 5), 19), 16), 7)) * -1)` |  |
|  | a191_139 | alpha191 | 重复 |  | open, volume |  | `(-1 * CORR(OPEN, VOLUME, 10))` | 与 a101_006 重复：与 a101_006 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 188 | a191_140 | alpha191 | ok | +1 | open, low, high, close, volume | 98 | `MIN(RANK(DECAYLINEAR(((RANK(OPEN) + RANK(LOW)) - (RANK(HIGH) + RANK(CLOSE))), 8)), TSRANK(DECAYLINEAR(CORR(TSRANK(CLOSE, 8), TSRANK(MEAN(VOLUME,60), 20), 8), 7), 3))` |  |
| 189 | a191_141 | alpha191 | ok | +1 | high, volume | 24 | `(RANK(CORR(RANK(HIGH), RANK(MEAN(VOLUME,15)), 9))* -1)` |  |
|  | a191_142 | alpha191 | 重复 |  | close, volume |  | `(((-1 * RANK(TSRANK(CLOSE, 10))) * RANK(DELTA(DELTA(CLOSE, 1), 1))) * RANK(TSRANK((VOLUME /MEAN(VOLUME,20)), 5)))` | 与 a101_017 重复：与 a101_017 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 190 | a191_143 | alpha191 | ok | +1 | returns, close | 1 | `CLOSE>DELAY(CLOSE,1)?(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*SELF:SELF` | 原文 SELF 递归没有初值；按“上涨日乘 (1 + 当日收益)、否则不变、数据第一行起初值 1”的累乘实现（字面上乘收益本身会很快下溢为 0）。取值依赖样本起点（上市早的股票累乘期更长），解读需谨慎 |
| 191 | a191_144 | alpha191 | ok | +1 | close, amount | 21 | `SUMIF(ABS(CLOSE/DELAY(CLOSE,1)-1)/AMOUNT,20,CLOSE<DELAY(CLOSE,1))/COUNT(CLOSE<DELAY(CLOSE,1),20)` |  |
| 192 | a191_145 | alpha191 | ok | +1 | volume | 26 | `(MEAN(VOLUME,9)-MEAN(VOLUME,26))/MEAN(VOLUME,12)*100` |  |
| 193 | a191_146 | alpha191 | ok | +1 | returns | 300 | `MEAN((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2),20)*((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2))/SMA(((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)-SMA((CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1),61,2)))^2,60)` | 笔误修正：分母 SMA(…,60) 缺第三个参数，按 SMA(…,61,2) 实现；lookback 按 3×n 应为 386，合成数据只有 320 行，记 300 |
| 194 | a191_147 | alpha191 | ok | +1 | close | 23 | `REGBETA(MEAN(CLOSE,12),SEQUENCE(12))` |  |
| 195 | a191_148 | alpha191 | ok | +1 | open, volume | 75 | `((RANK(CORR((OPEN), SUM(MEAN(VOLUME,60), 9), 6)) < RANK((OPEN - TSMIN(OPEN, 14)))) * -1)` |  |
|  | a191_149 | alpha191 | 数据缺 |  |  |  | `REGBETA(FILTER(CLOSE/DELAY(CLOSE,1)-1,BANCHMARKINDEXCLOSE<DELAY(BANCHMARKINDEXCLOSE,1)),FILTER(BANCHMARKINDEXCLOSE/DELAY(BANCHMARKINDEXCLOSE,1)-1,BANCHMARKINDEXCLOSE<DELAY(BANCHMARKINDEXCLOSE,1)),252)` | 需要基准指数日行情（BANCHMARKINDEXOPEN / BANCHMARKINDEXCLOSE），快照里没有 |
| 196 | a191_150 | alpha191 | ok | +1 | close, high, low, volume | 0 | `(CLOSE+HIGH+LOW)/3*VOLUME` |  |
| 197 | a191_151 | alpha191 | ok | +1 | close | 80 | `SMA(CLOSE-DELAY(CLOSE,20),20,1)` |  |
| 198 | a191_152 | alpha191 | ok | +1 | close | 91 | `SMA(MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),12)-MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),26),9,1)` |  |
| 199 | a191_153 | alpha191 | ok | +1 | close | 24 | `(MEAN(CLOSE,3)+MEAN(CLOSE,6)+MEAN(CLOSE,12)+MEAN(CLOSE,24))/4` |  |
| 200 | a191_154 | alpha191 | ok | +1 | vwap, volume | 198 | `(((VWAP - MIN(VWAP, 16))) < (CORR(VWAP, MEAN(VOLUME,180), 18)))` | 原文 MIN(VWAP, 16) 按 Alpha101 原意理解为 TSMIN(VWAP, 16)（第二个参数是窗口长度，不是逐元素比较） |
| 201 | a191_155 | alpha191 | ok | +1 | volume | 111 | `SMA(VOLUME,13,2)-SMA(VOLUME,27,2)-SMA(SMA(VOLUME,13,2)-SMA(VOLUME,27,2),10,2)` |  |
| 202 | a191_156 | alpha191 | ok | +1 | vwap, open, low | 8 | `(MAX(RANK(DECAYLINEAR(DELTA(VWAP, 5), 3)), RANK(DECAYLINEAR(((DELTA(((OPEN * 0.15) + (LOW *0.85)), 2) / ((OPEN * 0.15) + (LOW * 0.85))) * -1), 3))) * -1)` |  |
|  | a191_157 | alpha191 | 重复 |  | close, returns |  | `(MIN(PROD(RANK(RANK(LOG(SUM(TSMIN(RANK(RANK((-1 * RANK(DELTA((CLOSE - 1), 5))))), 2), 1)))), 1), 5) + TSRANK(DELAY((-1 * RET), 6), 5))` | 与 a101_029 重复：与 a101_029 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 203 | a191_158 | alpha191 | ok | +1 | high, low, close | 45 | `((HIGH-SMA(CLOSE,15,2))-(LOW-SMA(CLOSE,15,2)))/CLOSE` | 代数上等于 (HIGH − LOW)/CLOSE；照原式计算 |
| 204 | a191_159 | alpha191 | ok | +1 | close, low, high | 25 | `((CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),6))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),6)*12*24+(CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),12))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),12)*6*24+(CLOSE-SUM(MIN(LOW,DELAY(CLOSE,1)),24))/SUM(MAX(HGIH,DELAY(CLOSE,1))-MIN(LOW,DELAY(CLOSE,1)),24)*6*24)*100/(6*12+6*24+12*24)` | 笔误修正：HGIH → HIGH；其余照原文（CLOSE 减的是 SUM(MIN(LOW,前收))，与标准终极指标不同，未改） |
| 205 | a191_160 | alpha191 | ok | +1 | close | 80 | `SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)` |  |
| 206 | a191_161 | alpha191 | ok | +1 | high, low, close | 13 | `MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),12)` |  |
| 207 | a191_162 | alpha191 | ok | +1 | close | 49 | `(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100-MIN(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100,12))/(MAX(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100,12)-MIN(SMA(MAX(CLOSE-DELAY(CLOSE,1),0),12,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),12,1)*100,12))` | 原文 MAX/MIN(RSI, 12) 按 Alpha101 原意理解为 TSMAX/TSMIN(RSI, 12)（第二个参数是窗口长度，不是逐元素比较） |
|  | a191_163 | alpha191 | 重复 |  | returns, volume, vwap, high, close |  | `RANK(((((-1 * RET) * MEAN(VOLUME,20)) * VWAP) * (HIGH - CLOSE)))` | 与 a101_025 重复：与 a101_025 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 208 | a191_164 | alpha191 | ok | +1 | close, high, low | 52 | `SMA((((CLOSE>DELAY(CLOSE,1))?1/(CLOSE-DELAY(CLOSE,1)):1)-MIN(((CLOSE>DELAY(CLOSE,1))?1/(CLOSE-DELAY(CLOSE,1)):1),12))/(HIGH-LOW)*100,13,2)` | 原文 MIN(x, 12) 按 Alpha101 原意理解为 TSMIN(x, 12)（第二个参数是窗口长度，不是逐元素比较） |
| 209 | a191_165 | alpha191 | ok | +1 | close | 48 | `MAX(SUMAC(CLOSE-MEAN(CLOSE,48)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,48)))/STD(CLOSE,48)` | 原文 SUMAC / 单参数 MAX、MIN 没有窗口；按 48 日窗口内的 R/S 实现：窗口内从最早一天起累加 CLOSE − MEAN(CLOSE,48)_t，取累加和的 (最大 − 最小) / STD(CLOSE,48)（原文运算优先级看似只除 MIN 项，按 R/S 原意整体相除）；窗口内有缺失则 NaN |
| 210 | a191_166 | alpha191 | ok | +1 | close | 40 | `-20*(20-1)^1.5*SUM(CLOSE/DELAY(CLOSE,1)-1-MEAN(CLOSE/DELAY(CLOSE,1)-1,20),20)/((20-1)*(20-2)(SUM((CLOSE/DELAY(CLOSE,1),20)^2,20))^1.5)` | 笔误修正：分母缺乘号、括号错位，按 ((20-1)*(20-2)*(SUM((CLOSE/DELAY(CLOSE,1))^2,20))^1.5) 实现；分子照原文为一次方之和（原意疑为偏度，但未改成三次方） |
| 211 | a191_167 | alpha191 | ok | +1 | close | 13 | `SUM((CLOSE-DELAY(CLOSE,1)>0?CLOSE-DELAY(CLOSE,1):0),12)` |  |
| 212 | a191_168 | alpha191 | ok | +1 | volume | 20 | `(-1*VOLUME/MEAN(VOLUME,20))` |  |
| 213 | a191_169 | alpha191 | ok | +1 | close | 85 | `SMA(MEAN(DELAY(SMA(CLOSE-DELAY(CLOSE,1),9,1),1),12)-MEAN(DELAY(SMA(CLOSE-DELAY(CLOSE,1),9,1),1),26),10,1)` |  |
|  | a191_170 | alpha191 | 重复 |  | close, volume, high, vwap |  | `((((RANK((1 / CLOSE)) * VOLUME) / MEAN(VOLUME,20)) * ((HIGH * RANK((HIGH - CLOSE))) / (SUM(HIGH, 5) / 5))) - RANK((VWAP - DELAY(VWAP, 5))))` | 与 a101_047 重复：与 a101_047 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 214 | a191_171 | alpha191 | ok | +1 | low, close, open, high | 0 | `((-1 * ((LOW - CLOSE) * (OPEN^5))) / ((CLOSE - HIGH) * (CLOSE^5)))` | 与 Alpha101 #54 相近（那里分母是 (LOW − HIGH)），不等价 |
| 215 | a191_172 | alpha191 | ok | +1 | high, low, close | 20 | `MEAN(ABS(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)` |  |
| 216 | a191_173 | alpha191 | ok | +1 | close | 117 | `3*SMA(CLOSE,13,2)-2*SMA(SMA(CLOSE,13,2),13,2)+SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2)` | 照原文：前两项是价格、第三项是对数价格 |
| 217 | a191_174 | alpha191 | ok | +1 | close | 80 | `SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)` |  |
| 218 | a191_175 | alpha191 | ok | +1 | high, low, close | 7 | `MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),6)` |  |
|  | a191_176 | alpha191 | 重复 |  | close, low, high, volume |  | `CORR(RANK(((CLOSE - TSMIN(LOW, 12)) / (TSMAX(HIGH, 12) - TSMIN(LOW,12)))), RANK(VOLUME), 6)` | 与 a101_055 重复：与 a101_055 等价（每个截面排序完全相反；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 219 | a191_177 | alpha191 | ok | +1 | high | 20 | `((20-HIGHDAY(HIGH,20))/20)*100` |  |
| 220 | a191_178 | alpha191 | ok | +1 | close, volume | 1 | `(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*VOLUME` |  |
| 221 | a191_179 | alpha191 | ok | +1 | vwap, volume, low | 62 | `(RANK(CORR(VWAP, VOLUME, 4)) *RANK(CORR(RANK(LOW), RANK(MEAN(VOLUME,50)), 12)))` |  |
| 222 | a191_180 | alpha191 | ok | +1 | volume, close | 67 | `((MEAN(VOLUME,20) < VOLUME) ? ((-1 * TSRANK(ABS(DELTA(CLOSE, 7)), 60)) * SIGN(DELTA(CLOSE, 7)) : (-1 * VOLUME)))` | 与 Alpha101 #7 相近（那里否则分支是 −1），不等价 |
|  | a191_181 | alpha191 | 数据缺 |  |  |  | `SUM(((CLOSE/DELAY(CLOSE,1)-1)-MEAN((CLOSE/DELAY(CLOSE,1)-1),20))-(BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20))^2,20)/SUM((BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20))^3)` | 需要基准指数日行情（BANCHMARKINDEXOPEN / BANCHMARKINDEXCLOSE），快照里没有 |
|  | a191_182 | alpha191 | 数据缺 |  |  |  | `COUNT((CLOSE>OPEN & BANCHMARKINDEXCLOSE>BANCHMARKINDEXOPEN)OR(CLOSE<OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN),20)/20` | 需要基准指数日行情（BANCHMARKINDEXOPEN / BANCHMARKINDEXCLOSE），快照里没有 |
| 223 | a191_183 | alpha191 | ok | +1 | close | 24 | `MAX(SUMAC(CLOSE-MEAN(CLOSE,24)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,24)))/STD(CLOSE,24)` | 同 a191_165 的 R/S 口径，窗口 24 |
|  | a191_184 | alpha191 | 重复 |  | open, close |  | `(RANK(CORR(DELAY((OPEN - CLOSE), 1), CLOSE, 200)) + RANK((OPEN - CLOSE)))` | 与 a101_037 重复：与 a101_037 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
| 224 | a191_185 | alpha191 | ok | +1 | open, close | 0 | `RANK((-1 * ((1 - (OPEN / CLOSE))^2)))` |  |
| 225 | a191_186 | alpha191 | ok | +1 | high, low, close | 26 | `(MEAN(ABS(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)+DELAY(MEAN(ABS(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0 & LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0 & HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6),6))/2` |  |
| 226 | a191_187 | alpha191 | ok | +1 | open, high | 21 | `SUM((OPEN<=DELAY(OPEN,1)?0:MAX((HIGH-OPEN),(OPEN-DELAY(OPEN,1)))),20)` |  |
| 227 | a191_188 | alpha191 | ok | +1 | high, low | 33 | `((HIGH-LOW–SMA(HIGH-LOW,11,2))/SMA(HIGH-LOW,11,2))*100` | 原文的“–”即减号 |
| 228 | a191_189 | alpha191 | ok | +1 | close | 11 | `MEAN(ABS(CLOSE-MEAN(CLOSE,6)),6)` |  |
| 229 | a191_190 | alpha191 | ok | +1 | close | 40 | `LOG((COUNT(CLOSE/DELAY(CLOSE)-1>((CLOSE/DELAY(CLOSE,19))^(1/20)-1),20)-1)*(SUMIF(((CLOSE/DELAY(CLOSE)-1-(CLOSE/DELAY(CLOSE,19))^(1/20)-1))^2,20,CLOSE/DELAY(CLOSE)-1<(CLOSE/DELAY(CLOSE,19))^(1/20)-1))/((COUNT((CLOSE/DELAY(CLOSE)-1<(CLOSE/DELAY(CLOSE,19))^(1/20)-1),20))*(SUMIF((CLOSE/DELAY(CLOSE)-1-((CLOSE/DELAY(CLOSE,19))^(1/20)-1))^2,20,CLOSE/DELAY(CLOSE)-1>(CLOSE/DELAY(CLOSE,19))^(1/20)-1))))` | 笔误修正：第一个 SUMIF 里括号漏写，按 (RET − ((CLOSE/DELAY(CLOSE,19))^(1/20) − 1))^2 实现（与第二个 SUMIF 一致） |
|  | a191_191 | alpha191 | 重复 |  | volume, low, high, close |  | `((CORR(MEAN(VOLUME,20), LOW, 5) + ((HIGH + LOW) / 2)) - CLOSE)` | 与 a101_028 重复：与 a101_028 等价（每个截面排序完全相同；Alpha191 多处直接取自 Alpha101，非整数窗口取整后一致） |
|  | a158_KMID | alpha158 | 重复 |  | close, open |  | `($close-$open)/$open` | 与 a101_033 重复：($close−$open)/$open = close/open − 1 与 rank(open/close − 1) 排序完全相反 |
| 230 | a158_KLEN | alpha158 | ok | +0 | high, low, open | 0 | `($high-$low)/$open` |  |
| 231 | a158_KMID2 | alpha158 | ok | +0 | close, open, high, low | 0 | `($close-$open)/($high-$low+1e-12)` |  |
| 232 | a158_KUP | alpha158 | ok | +0 | high, open, close | 0 | `($high-Greater($open, $close))/$open` |  |
| 233 | a158_KUP2 | alpha158 | ok | +0 | high, open, close, low | 0 | `($high-Greater($open, $close))/($high-$low+1e-12)` |  |
| 234 | a158_KLOW | alpha158 | ok | +0 | open, close, low | 0 | `(Less($open, $close)-$low)/$open` |  |
| 235 | a158_KLOW2 | alpha158 | ok | +0 | open, close, low, high | 0 | `(Less($open, $close)-$low)/($high-$low+1e-12)` |  |
| 236 | a158_KSFT | alpha158 | ok | +0 | close, high, low, open | 0 | `(2*$close-$high-$low)/$open` |  |
| 237 | a158_KSFT2 | alpha158 | ok | +0 | close, high, low | 0 | `(2*$close-$high-$low)/($high-$low+1e-12)` |  |
|  | a158_OPEN0 | alpha158 | 重复 |  | open, close |  | `$open/$close` | 与 a101_033 重复：$open/$close 与 rank(−(1 − open/close)) 同序 |
| 238 | a158_HIGH0 | alpha158 | ok | +0 | high, close | 0 | `$high/$close` |  |
| 239 | a158_LOW0 | alpha158 | ok | +0 | low, close | 0 | `$low/$close` |  |
| 240 | a158_VWAP0 | alpha158 | ok | +0 | vwap, close | 0 | `$vwap/$close` |  |
|  | a158_ROC5 | alpha158 | 重复 |  |  |  | `Ref($close, 5)/$close` | 与 mom_5 重复：Ref($close,5)/$close = 1/(1+mom_5)，mom_5 = close/close.shift(5)−1；价格为正时是严格递减变换，每个截面排序与 mom_5 完全相反（都只用 shift，NaN 位置相同） |
| 241 | a158_ROC10 | alpha158 | ok | +0 | close | 10 | `Ref($close, 10)/$close` |  |
|  | a158_ROC20 | alpha158 | 重复 |  |  |  | `Ref($close, 20)/$close` | 与 mom_20 重复：Ref($close,20)/$close = 1/(1+mom_20)，mom_20 = close/close.shift(20)−1；价格为正时是严格递减变换，每个截面排序与 mom_20 完全相反（都只用 shift，NaN 位置相同） |
| 242 | a158_ROC30 | alpha158 | ok | +0 | close | 30 | `Ref($close, 30)/$close` |  |
|  | a158_ROC60 | alpha158 | 重复 |  |  |  | `Ref($close, 60)/$close` | 与 mom_60 重复：Ref($close,60)/$close = 1/(1+mom_60)，mom_60 = close/close.shift(60)−1；价格为正时是严格递减变换，每个截面排序与 mom_60 完全相反（都只用 shift，NaN 位置相同） |
| 243 | a158_MA5 | alpha158 | ok | +0 | close | 5 | `Mean($close, 5)/$close` |  |
| 244 | a158_MA10 | alpha158 | ok | +0 | close | 10 | `Mean($close, 10)/$close` |  |
| 245 | a158_MA20 | alpha158 | ok | +0 | close | 20 | `Mean($close, 20)/$close` |  |
| 246 | a158_MA30 | alpha158 | ok | +0 | close | 30 | `Mean($close, 30)/$close` |  |
| 247 | a158_MA60 | alpha158 | ok | +0 | close | 60 | `Mean($close, 60)/$close` |  |
| 248 | a158_STD5 | alpha158 | ok | +0 | close | 5 | `Std($close, 5)/$close` | 价格水平的标准差 / 收盘价，不是收益率波动率 |
| 249 | a158_STD10 | alpha158 | ok | +0 | close | 10 | `Std($close, 10)/$close` | 价格水平的标准差 / 收盘价，不是收益率波动率 |
| 250 | a158_STD20 | alpha158 | ok | +0 | close | 20 | `Std($close, 20)/$close` | 价格水平的标准差 / 收盘价，不是收益率波动率 |
| 251 | a158_STD30 | alpha158 | ok | +0 | close | 30 | `Std($close, 30)/$close` | 价格水平的标准差 / 收盘价，不是收益率波动率 |
| 252 | a158_STD60 | alpha158 | ok | +0 | close | 60 | `Std($close, 60)/$close` | 价格水平的标准差 / 收盘价，不是收益率波动率 |
| 253 | a158_BETA5 | alpha158 | ok | +0 | close | 5 | `Slope($close, 5)/$close` |  |
| 254 | a158_BETA10 | alpha158 | ok | +0 | close | 10 | `Slope($close, 10)/$close` |  |
| 255 | a158_BETA20 | alpha158 | ok | +0 | close | 20 | `Slope($close, 20)/$close` |  |
| 256 | a158_BETA30 | alpha158 | ok | +0 | close | 30 | `Slope($close, 30)/$close` |  |
| 257 | a158_BETA60 | alpha158 | ok | +0 | close | 60 | `Slope($close, 60)/$close` |  |
| 258 | a158_RSQR5 | alpha158 | ok | +0 | close | 5 | `Rsquare($close, 5)` |  |
| 259 | a158_RSQR10 | alpha158 | ok | +0 | close | 10 | `Rsquare($close, 10)` |  |
| 260 | a158_RSQR20 | alpha158 | ok | +0 | close | 20 | `Rsquare($close, 20)` |  |
| 261 | a158_RSQR30 | alpha158 | ok | +0 | close | 30 | `Rsquare($close, 30)` |  |
| 262 | a158_RSQR60 | alpha158 | ok | +0 | close | 60 | `Rsquare($close, 60)` |  |
| 263 | a158_RESI5 | alpha158 | ok | +0 | close | 5 | `Resi($close, 5)/$close` |  |
| 264 | a158_RESI10 | alpha158 | ok | +0 | close | 10 | `Resi($close, 10)/$close` |  |
| 265 | a158_RESI20 | alpha158 | ok | +0 | close | 20 | `Resi($close, 20)/$close` |  |
| 266 | a158_RESI30 | alpha158 | ok | +0 | close | 30 | `Resi($close, 30)/$close` |  |
| 267 | a158_RESI60 | alpha158 | ok | +0 | close | 60 | `Resi($close, 60)/$close` |  |
| 268 | a158_MAX5 | alpha158 | ok | +0 | high, close | 5 | `Max($high, 5)/$close` |  |
| 269 | a158_MAX10 | alpha158 | ok | +0 | high, close | 10 | `Max($high, 10)/$close` |  |
| 270 | a158_MAX20 | alpha158 | ok | +0 | high, close | 20 | `Max($high, 20)/$close` |  |
| 271 | a158_MAX30 | alpha158 | ok | +0 | high, close | 30 | `Max($high, 30)/$close` |  |
| 272 | a158_MAX60 | alpha158 | ok | +0 | high, close | 60 | `Max($high, 60)/$close` |  |
| 273 | a158_MIN5 | alpha158 | ok | +0 | low, close | 5 | `Min($low, 5)/$close` |  |
| 274 | a158_MIN10 | alpha158 | ok | +0 | low, close | 10 | `Min($low, 10)/$close` |  |
| 275 | a158_MIN20 | alpha158 | ok | +0 | low, close | 20 | `Min($low, 20)/$close` |  |
| 276 | a158_MIN30 | alpha158 | ok | +0 | low, close | 30 | `Min($low, 30)/$close` |  |
| 277 | a158_MIN60 | alpha158 | ok | +0 | low, close | 60 | `Min($low, 60)/$close` |  |
| 278 | a158_QTLU5 | alpha158 | ok | +0 | close | 5 | `Quantile($close, 5, 0.8)/$close` |  |
| 279 | a158_QTLU10 | alpha158 | ok | +0 | close | 10 | `Quantile($close, 10, 0.8)/$close` |  |
| 280 | a158_QTLU20 | alpha158 | ok | +0 | close | 20 | `Quantile($close, 20, 0.8)/$close` |  |
| 281 | a158_QTLU30 | alpha158 | ok | +0 | close | 30 | `Quantile($close, 30, 0.8)/$close` |  |
| 282 | a158_QTLU60 | alpha158 | ok | +0 | close | 60 | `Quantile($close, 60, 0.8)/$close` |  |
| 283 | a158_QTLD5 | alpha158 | ok | +0 | close | 5 | `Quantile($close, 5, 0.2)/$close` |  |
| 284 | a158_QTLD10 | alpha158 | ok | +0 | close | 10 | `Quantile($close, 10, 0.2)/$close` |  |
| 285 | a158_QTLD20 | alpha158 | ok | +0 | close | 20 | `Quantile($close, 20, 0.2)/$close` |  |
| 286 | a158_QTLD30 | alpha158 | ok | +0 | close | 30 | `Quantile($close, 30, 0.2)/$close` |  |
| 287 | a158_QTLD60 | alpha158 | ok | +0 | close | 60 | `Quantile($close, 60, 0.2)/$close` |  |
| 288 | a158_RANK5 | alpha158 | ok | +0 | close | 5 | `Rank($close, 5)` | ts_rank 口径比 Qlib 小 0.5/有效天数 |
| 289 | a158_RANK10 | alpha158 | ok | +0 | close | 10 | `Rank($close, 10)` | ts_rank 口径比 Qlib 小 0.5/有效天数 |
| 290 | a158_RANK20 | alpha158 | ok | +0 | close | 20 | `Rank($close, 20)` | ts_rank 口径比 Qlib 小 0.5/有效天数 |
| 291 | a158_RANK30 | alpha158 | ok | +0 | close | 30 | `Rank($close, 30)` | ts_rank 口径比 Qlib 小 0.5/有效天数 |
| 292 | a158_RANK60 | alpha158 | ok | +0 | close | 60 | `Rank($close, 60)` | ts_rank 口径比 Qlib 小 0.5/有效天数 |
| 293 | a158_RSV5 | alpha158 | ok | +0 | close, low, high | 5 | `($close-Min($low, 5))/(Max($high, 5)-Min($low, 5)+1e-12)` | 用 high / low，与主登记表 price_pos_60（只用 close）不同 |
| 294 | a158_RSV10 | alpha158 | ok | +0 | close, low, high | 10 | `($close-Min($low, 10))/(Max($high, 10)-Min($low, 10)+1e-12)` | 用 high / low，与主登记表 price_pos_60（只用 close）不同 |
| 295 | a158_RSV20 | alpha158 | ok | +0 | close, low, high | 20 | `($close-Min($low, 20))/(Max($high, 20)-Min($low, 20)+1e-12)` | 用 high / low，与主登记表 price_pos_60（只用 close）不同 |
| 296 | a158_RSV30 | alpha158 | ok | +0 | close, low, high | 30 | `($close-Min($low, 30))/(Max($high, 30)-Min($low, 30)+1e-12)` | 用 high / low，与主登记表 price_pos_60（只用 close）不同 |
| 297 | a158_RSV60 | alpha158 | ok | +0 | close, low, high | 60 | `($close-Min($low, 60))/(Max($high, 60)-Min($low, 60)+1e-12)` | 用 high / low，与主登记表 price_pos_60（只用 close）不同 |
| 298 | a158_IMAX5 | alpha158 | ok | +0 | high | 5 | `IdxMax($high, 5)/5` | 并列取最近一天（Qlib 取最早一天） |
| 299 | a158_IMAX10 | alpha158 | ok | +0 | high | 10 | `IdxMax($high, 10)/10` | 并列取最近一天（Qlib 取最早一天） |
|  | a158_IMAX20 | alpha158 | 重复 |  | high |  | `IdxMax($high, 20)/20` | 与 a191_177 重复：IdxMax($high,20)/20 与 HIGHDAY 口径的 Alpha191 #177 同序 |
| 300 | a158_IMAX30 | alpha158 | ok | +0 | high | 30 | `IdxMax($high, 30)/30` | 并列取最近一天（Qlib 取最早一天） |
| 301 | a158_IMAX60 | alpha158 | ok | +0 | high | 60 | `IdxMax($high, 60)/60` | 并列取最近一天（Qlib 取最早一天） |
| 302 | a158_IMIN5 | alpha158 | ok | +0 | low | 5 | `IdxMin($low, 5)/5` | 并列取最近一天（Qlib 取最早一天） |
| 303 | a158_IMIN10 | alpha158 | ok | +0 | low | 10 | `IdxMin($low, 10)/10` | 并列取最近一天（Qlib 取最早一天） |
|  | a158_IMIN20 | alpha158 | 重复 |  | low |  | `IdxMin($low, 20)/20` | 与 a191_103 重复：IdxMin($low,20)/20 与 LOWDAY 口径的 Alpha191 #103 同序 |
| 304 | a158_IMIN30 | alpha158 | ok | +0 | low | 30 | `IdxMin($low, 30)/30` | 并列取最近一天（Qlib 取最早一天） |
| 305 | a158_IMIN60 | alpha158 | ok | +0 | low | 60 | `IdxMin($low, 60)/60` | 并列取最近一天（Qlib 取最早一天） |
| 306 | a158_IMXD5 | alpha158 | ok | +0 | high, low | 5 | `(IdxMax($high, 5)-IdxMin($low, 5))/5` | 并列取最近一天（Qlib 取最早一天） |
| 307 | a158_IMXD10 | alpha158 | ok | +0 | high, low | 10 | `(IdxMax($high, 10)-IdxMin($low, 10))/10` | 并列取最近一天（Qlib 取最早一天） |
| 308 | a158_IMXD20 | alpha158 | ok | +0 | high, low | 20 | `(IdxMax($high, 20)-IdxMin($low, 20))/20` | 并列取最近一天（Qlib 取最早一天） |
| 309 | a158_IMXD30 | alpha158 | ok | +0 | high, low | 30 | `(IdxMax($high, 30)-IdxMin($low, 30))/30` | 并列取最近一天（Qlib 取最早一天） |
| 310 | a158_IMXD60 | alpha158 | ok | +0 | high, low | 60 | `(IdxMax($high, 60)-IdxMin($low, 60))/60` | 并列取最近一天（Qlib 取最早一天） |
| 311 | a158_CORR5 | alpha158 | ok | +0 | close, volume | 5 | `Corr($close, Log($volume+1), 5)` | volume 为未复权股数 |
| 312 | a158_CORR10 | alpha158 | ok | +0 | close, volume | 10 | `Corr($close, Log($volume+1), 10)` | volume 为未复权股数 |
| 313 | a158_CORR20 | alpha158 | ok | +0 | close, volume | 20 | `Corr($close, Log($volume+1), 20)` | volume 为未复权股数 |
| 314 | a158_CORR30 | alpha158 | ok | +0 | close, volume | 30 | `Corr($close, Log($volume+1), 30)` | volume 为未复权股数 |
| 315 | a158_CORR60 | alpha158 | ok | +0 | close, volume | 60 | `Corr($close, Log($volume+1), 60)` | volume 为未复权股数 |
| 316 | a158_CORD5 | alpha158 | ok | +0 | close, volume | 6 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 5)` | volume 为未复权股数 |
| 317 | a158_CORD10 | alpha158 | ok | +0 | close, volume | 11 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 10)` | volume 为未复权股数 |
| 318 | a158_CORD20 | alpha158 | ok | +0 | close, volume | 21 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 20)` | volume 为未复权股数 |
| 319 | a158_CORD30 | alpha158 | ok | +0 | close, volume | 31 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 30)` | volume 为未复权股数 |
| 320 | a158_CORD60 | alpha158 | ok | +0 | close, volume | 61 | `Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 60)` | volume 为未复权股数 |
| 321 | a158_CNTP5 | alpha158 | ok | +0 | close | 6 | `Mean($close>Ref($close, 1), 5)` | NaN 比较记 NaN（Qlib 记 0） |
| 322 | a158_CNTP10 | alpha158 | ok | +0 | close | 11 | `Mean($close>Ref($close, 1), 10)` | NaN 比较记 NaN（Qlib 记 0） |
| 323 | a158_CNTP20 | alpha158 | ok | +0 | close | 21 | `Mean($close>Ref($close, 1), 20)` | NaN 比较记 NaN（Qlib 记 0） |
| 324 | a158_CNTP30 | alpha158 | ok | +0 | close | 31 | `Mean($close>Ref($close, 1), 30)` | NaN 比较记 NaN（Qlib 记 0） |
| 325 | a158_CNTP60 | alpha158 | ok | +0 | close | 61 | `Mean($close>Ref($close, 1), 60)` | NaN 比较记 NaN（Qlib 记 0） |
| 326 | a158_CNTN5 | alpha158 | ok | +0 | close | 6 | `Mean($close<Ref($close, 1), 5)` | NaN 比较记 NaN（Qlib 记 0） |
| 327 | a158_CNTN10 | alpha158 | ok | +0 | close | 11 | `Mean($close<Ref($close, 1), 10)` | NaN 比较记 NaN（Qlib 记 0） |
| 328 | a158_CNTN20 | alpha158 | ok | +0 | close | 21 | `Mean($close<Ref($close, 1), 20)` | NaN 比较记 NaN（Qlib 记 0） |
| 329 | a158_CNTN30 | alpha158 | ok | +0 | close | 31 | `Mean($close<Ref($close, 1), 30)` | NaN 比较记 NaN（Qlib 记 0） |
| 330 | a158_CNTN60 | alpha158 | ok | +0 | close | 61 | `Mean($close<Ref($close, 1), 60)` | NaN 比较记 NaN（Qlib 记 0） |
| 331 | a158_CNTD5 | alpha158 | ok | +0 | close | 6 | `Mean($close>Ref($close, 1), 5)-Mean($close<Ref($close, 1), 5)` | NaN 比较记 NaN（Qlib 记 0） |
| 332 | a158_CNTD10 | alpha158 | ok | +0 | close | 11 | `Mean($close>Ref($close, 1), 10)-Mean($close<Ref($close, 1), 10)` | NaN 比较记 NaN（Qlib 记 0） |
| 333 | a158_CNTD20 | alpha158 | ok | +0 | close | 21 | `Mean($close>Ref($close, 1), 20)-Mean($close<Ref($close, 1), 20)` | NaN 比较记 NaN（Qlib 记 0） |
| 334 | a158_CNTD30 | alpha158 | ok | +0 | close | 31 | `Mean($close>Ref($close, 1), 30)-Mean($close<Ref($close, 1), 30)` | NaN 比较记 NaN（Qlib 记 0） |
| 335 | a158_CNTD60 | alpha158 | ok | +0 | close | 61 | `Mean($close>Ref($close, 1), 60)-Mean($close<Ref($close, 1), 60)` | NaN 比较记 NaN（Qlib 记 0） |
| 336 | a158_SUMP5 | alpha158 | ok | +0 | close | 6 | `Sum(Greater($close-Ref($close, 1), 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` |  |
| 337 | a158_SUMP10 | alpha158 | ok | +0 | close | 11 | `Sum(Greater($close-Ref($close, 1), 0), 10)/(Sum(Abs($close-Ref($close, 1)), 10)+1e-12)` |  |
| 338 | a158_SUMP20 | alpha158 | ok | +0 | close | 21 | `Sum(Greater($close-Ref($close, 1), 0), 20)/(Sum(Abs($close-Ref($close, 1)), 20)+1e-12)` |  |
| 339 | a158_SUMP30 | alpha158 | ok | +0 | close | 31 | `Sum(Greater($close-Ref($close, 1), 0), 30)/(Sum(Abs($close-Ref($close, 1)), 30)+1e-12)` |  |
| 340 | a158_SUMP60 | alpha158 | ok | +0 | close | 61 | `Sum(Greater($close-Ref($close, 1), 0), 60)/(Sum(Abs($close-Ref($close, 1)), 60)+1e-12)` |  |
|  | a158_SUMN5 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($close, 1)-$close, 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` | 与 a158_SUMP5 重复：与 a158_SUMP5 只差 ε = 1e-12 级（SUMN 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP5 相同或相反 |
|  | a158_SUMN10 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($close, 1)-$close, 0), 10)/(Sum(Abs($close-Ref($close, 1)), 10)+1e-12)` | 与 a158_SUMP10 重复：与 a158_SUMP10 只差 ε = 1e-12 级（SUMN 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP10 相同或相反 |
|  | a158_SUMN20 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($close, 1)-$close, 0), 20)/(Sum(Abs($close-Ref($close, 1)), 20)+1e-12)` | 与 a158_SUMP20 重复：与 a158_SUMP20 只差 ε = 1e-12 级（SUMN 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP20 相同或相反 |
|  | a158_SUMN30 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($close, 1)-$close, 0), 30)/(Sum(Abs($close-Ref($close, 1)), 30)+1e-12)` | 与 a158_SUMP30 重复：与 a158_SUMP30 只差 ε = 1e-12 级（SUMN 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP30 相同或相反 |
|  | a158_SUMN60 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($close, 1)-$close, 0), 60)/(Sum(Abs($close-Ref($close, 1)), 60)+1e-12)` | 与 a158_SUMP60 重复：与 a158_SUMP60 只差 ε = 1e-12 级（SUMN 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP60 相同或相反 |
|  | a158_SUMD5 | alpha158 | 重复 |  |  |  | `(Sum(Greater($close-Ref($close, 1), 0), 5)-Sum(Greater(Ref($close, 1)-$close, 0), 5))/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)` | 与 a158_SUMP5 重复：与 a158_SUMP5 只差 ε = 1e-12 级（SUMD 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP5 相同或相反 |
|  | a158_SUMD10 | alpha158 | 重复 |  |  |  | `(Sum(Greater($close-Ref($close, 1), 0), 10)-Sum(Greater(Ref($close, 1)-$close, 0), 10))/(Sum(Abs($close-Ref($close, 1)), 10)+1e-12)` | 与 a158_SUMP10 重复：与 a158_SUMP10 只差 ε = 1e-12 级（SUMD 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP10 相同或相反 |
|  | a158_SUMD20 | alpha158 | 重复 |  |  |  | `(Sum(Greater($close-Ref($close, 1), 0), 20)-Sum(Greater(Ref($close, 1)-$close, 0), 20))/(Sum(Abs($close-Ref($close, 1)), 20)+1e-12)` | 与 a158_SUMP20 重复：与 a158_SUMP20 只差 ε = 1e-12 级（SUMD 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP20 相同或相反 |
|  | a158_SUMD30 | alpha158 | 重复 |  |  |  | `(Sum(Greater($close-Ref($close, 1), 0), 30)-Sum(Greater(Ref($close, 1)-$close, 0), 30))/(Sum(Abs($close-Ref($close, 1)), 30)+1e-12)` | 与 a158_SUMP30 重复：与 a158_SUMP30 只差 ε = 1e-12 级（SUMD 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP30 相同或相反 |
|  | a158_SUMD60 | alpha158 | 重复 |  |  |  | `(Sum(Greater($close-Ref($close, 1), 0), 60)-Sum(Greater(Ref($close, 1)-$close, 0), 60))/(Sum(Abs($close-Ref($close, 1)), 60)+1e-12)` | 与 a158_SUMP60 重复：与 a158_SUMP60 只差 ε = 1e-12 级（SUMD 由 SUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_SUMP60 相同或相反 |
| 341 | a158_VMA5 | alpha158 | ok | +0 | volume | 5 | `Mean($volume, 5)/($volume+1e-12)` | volume 为未复权股数 |
| 342 | a158_VMA10 | alpha158 | ok | +0 | volume | 10 | `Mean($volume, 10)/($volume+1e-12)` | volume 为未复权股数 |
|  | a158_VMA20 | alpha158 | 重复 |  | volume |  | `Mean($volume, 20)/($volume+1e-12)` | 与 a191_168 重复：Mean($volume,20)/$volume 与 Alpha191 #168（−VOLUME/MEAN(VOLUME,20)）同序 |
| 343 | a158_VMA30 | alpha158 | ok | +0 | volume | 30 | `Mean($volume, 30)/($volume+1e-12)` | volume 为未复权股数 |
| 344 | a158_VMA60 | alpha158 | ok | +0 | volume | 60 | `Mean($volume, 60)/($volume+1e-12)` | volume 为未复权股数 |
| 345 | a158_VSTD5 | alpha158 | ok | +0 | volume | 5 | `Std($volume, 5)/($volume+1e-12)` | volume 为未复权股数 |
| 346 | a158_VSTD10 | alpha158 | ok | +0 | volume | 10 | `Std($volume, 10)/($volume+1e-12)` | volume 为未复权股数 |
| 347 | a158_VSTD20 | alpha158 | ok | +0 | volume | 20 | `Std($volume, 20)/($volume+1e-12)` | volume 为未复权股数 |
| 348 | a158_VSTD30 | alpha158 | ok | +0 | volume | 30 | `Std($volume, 30)/($volume+1e-12)` | volume 为未复权股数 |
| 349 | a158_VSTD60 | alpha158 | ok | +0 | volume | 60 | `Std($volume, 60)/($volume+1e-12)` | volume 为未复权股数 |
| 350 | a158_WVMA5 | alpha158 | ok | +0 | close, volume | 6 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 5)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 5)+1e-12)` | volume 为未复权股数 |
| 351 | a158_WVMA10 | alpha158 | ok | +0 | close, volume | 11 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 10)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 10)+1e-12)` | volume 为未复权股数 |
| 352 | a158_WVMA20 | alpha158 | ok | +0 | close, volume | 21 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 20)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 20)+1e-12)` | volume 为未复权股数 |
| 353 | a158_WVMA30 | alpha158 | ok | +0 | close, volume | 31 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 30)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 30)+1e-12)` | volume 为未复权股数 |
| 354 | a158_WVMA60 | alpha158 | ok | +0 | close, volume | 61 | `Std(Abs($close/Ref($close, 1)-1)*$volume, 60)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, 60)+1e-12)` | volume 为未复权股数 |
| 355 | a158_VSUMP5 | alpha158 | ok | +0 | volume | 6 | `Sum(Greater($volume-Ref($volume, 1), 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` | volume 为未复权股数 |
| 356 | a158_VSUMP10 | alpha158 | ok | +0 | volume | 11 | `Sum(Greater($volume-Ref($volume, 1), 0), 10)/(Sum(Abs($volume-Ref($volume, 1)), 10)+1e-12)` | volume 为未复权股数 |
| 357 | a158_VSUMP20 | alpha158 | ok | +0 | volume | 21 | `Sum(Greater($volume-Ref($volume, 1), 0), 20)/(Sum(Abs($volume-Ref($volume, 1)), 20)+1e-12)` | volume 为未复权股数 |
| 358 | a158_VSUMP30 | alpha158 | ok | +0 | volume | 31 | `Sum(Greater($volume-Ref($volume, 1), 0), 30)/(Sum(Abs($volume-Ref($volume, 1)), 30)+1e-12)` | volume 为未复权股数 |
| 359 | a158_VSUMP60 | alpha158 | ok | +0 | volume | 61 | `Sum(Greater($volume-Ref($volume, 1), 0), 60)/(Sum(Abs($volume-Ref($volume, 1)), 60)+1e-12)` | volume 为未复权股数 |
|  | a158_VSUMN5 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($volume, 1)-$volume, 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` | 与 a158_VSUMP5 重复：与 a158_VSUMP5 只差 ε = 1e-12 级（VSUMN 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP5 相同或相反 |
|  | a158_VSUMN10 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($volume, 1)-$volume, 0), 10)/(Sum(Abs($volume-Ref($volume, 1)), 10)+1e-12)` | 与 a158_VSUMP10 重复：与 a158_VSUMP10 只差 ε = 1e-12 级（VSUMN 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP10 相同或相反 |
|  | a158_VSUMN20 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($volume, 1)-$volume, 0), 20)/(Sum(Abs($volume-Ref($volume, 1)), 20)+1e-12)` | 与 a158_VSUMP20 重复：与 a158_VSUMP20 只差 ε = 1e-12 级（VSUMN 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP20 相同或相反 |
|  | a158_VSUMN30 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($volume, 1)-$volume, 0), 30)/(Sum(Abs($volume-Ref($volume, 1)), 30)+1e-12)` | 与 a158_VSUMP30 重复：与 a158_VSUMP30 只差 ε = 1e-12 级（VSUMN 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP30 相同或相反 |
|  | a158_VSUMN60 | alpha158 | 重复 |  |  |  | `Sum(Greater(Ref($volume, 1)-$volume, 0), 60)/(Sum(Abs($volume-Ref($volume, 1)), 60)+1e-12)` | 与 a158_VSUMP60 重复：与 a158_VSUMP60 只差 ε = 1e-12 级（VSUMN 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP60 相同或相反 |
|  | a158_VSUMD5 | alpha158 | 重复 |  |  |  | `(Sum(Greater($volume-Ref($volume, 1), 0), 5)-Sum(Greater(Ref($volume, 1)-$volume, 0), 5))/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)` | 与 a158_VSUMP5 重复：与 a158_VSUMP5 只差 ε = 1e-12 级（VSUMD 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP5 相同或相反 |
|  | a158_VSUMD10 | alpha158 | 重复 |  |  |  | `(Sum(Greater($volume-Ref($volume, 1), 0), 10)-Sum(Greater(Ref($volume, 1)-$volume, 0), 10))/(Sum(Abs($volume-Ref($volume, 1)), 10)+1e-12)` | 与 a158_VSUMP10 重复：与 a158_VSUMP10 只差 ε = 1e-12 级（VSUMD 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP10 相同或相反 |
|  | a158_VSUMD20 | alpha158 | 重复 |  |  |  | `(Sum(Greater($volume-Ref($volume, 1), 0), 20)-Sum(Greater(Ref($volume, 1)-$volume, 0), 20))/(Sum(Abs($volume-Ref($volume, 1)), 20)+1e-12)` | 与 a158_VSUMP20 重复：与 a158_VSUMP20 只差 ε = 1e-12 级（VSUMD 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP20 相同或相反 |
|  | a158_VSUMD30 | alpha158 | 重复 |  |  |  | `(Sum(Greater($volume-Ref($volume, 1), 0), 30)-Sum(Greater(Ref($volume, 1)-$volume, 0), 30))/(Sum(Abs($volume-Ref($volume, 1)), 30)+1e-12)` | 与 a158_VSUMP30 重复：与 a158_VSUMP30 只差 ε = 1e-12 级（VSUMD 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP30 相同或相反 |
|  | a158_VSUMD60 | alpha158 | 重复 |  |  |  | `(Sum(Greater($volume-Ref($volume, 1), 0), 60)-Sum(Greater(Ref($volume, 1)-$volume, 0), 60))/(Sum(Abs($volume-Ref($volume, 1)), 60)+1e-12)` | 与 a158_VSUMP60 重复：与 a158_VSUMP60 只差 ε = 1e-12 级（VSUMD 由 VSUMP 与 Σ\|Δ\|/(Σ\|Δ\|+ε) 线性组合得到），每个截面排序与 a158_VSUMP60 相同或相反 |
