# 特征登记表（自动生成，勿手改）

由 `python scripts/export_registry.py` 从 `vinf/alpha/registry.py` 的 REGISTRY 生成；
新增或修改特征后重跑本脚本。CI 用 `--check` 核对本文件没有过期。

- 预期方向：事先假设（sign_prior），**不是检验结论**；`未知` = 不预设方向。`未知（冻结 ±）` = 衰减监控用的方向，
  只用 2020–2021 淘汰窗口的平均 IC 算一次并冻结（`vinf/alpha/frozen_signs.json`），也不是检验结论。
- 数据：特征声明的输入网格，必须都在 `registry.ALLOWED_INPUTS`（point-in-time 的 T×N 网格）里。
- 预热：需要的历史交易日数（lookback）。

共 58 个特征（price_volume 19，event 16，flow_chips 14，fundamental 9）；来源模块：features_basic, features_behavior, features_daily, features_fin, features_flow, features_info, features_market。

| 名称 | 类别 | 事先理由 | 预期方向 | 数据 | 预热 | 版本 |
| --- | --- | --- | --- | --- | --- | --- |
| mom_5 | price_volume | 5 日收益；A 股短期偏反转、中长期偏动量（事先假设，待检验） | − | chfq | 5 | 1 |
| mom_20 | price_volume | 20 日收益；A 股短期偏反转、中长期偏动量（事先假设，待检验） | − | chfq | 20 | 1 |
| mom_60 | price_volume | 60 日收益；A 股短期偏反转、中长期偏动量（事先假设，待检验） | − | chfq | 60 | 1 |
| mom_120 | price_volume | 120 日收益；A 股短期偏反转、中长期偏动量（事先假设，待检验） | + | chfq | 120 | 1 |
| rev_1 | price_volume | 前一日收益，短期反转 | − | chfq | 1 | 1 |
| vol_20 | price_volume | 20 日波动率，低波动异象 | − | chfq | 21 | 1 |
| vol_60 | price_volume | 60 日波动率，低波动异象 | − | chfq | 61 | 1 |
| downside_vol_20 | price_volume | 20 日下行波动（min(r,0) 的标准差），下行风险厌恶 | − | chfq | 21 | 1 |
| skew_20 | price_volume | 20 日收益偏度，彩票型偏好被高估 | − | chfq | 21 | 1 |
| max_ret_20 | price_volume | 20 日最大单日涨幅，彩票效应（MAX） | − | chfq | 21 | 1 |
| amihud_20 | price_volume | Amihud 非流动性，流动性溢价 | + | chfq, amount | 21 | 1 |
| turnover_20 | price_volume | 20 日平均换手（成交额/总市值），高换手被高估 | − | amount, total_mv | 20 | 1 |
| turn_shock | price_volume | 5 日成交额相对 60 日均值，放量后偏反转 | − | amount | 60 | 1 |
| log_mv | price_volume | 对数总市值，小市值效应 | − | total_mv | 0 | 1 |
| overnight_20 | price_volume | 20 日平均隔夜收益（开盘/前收），A 股隔夜与日内收益常反向 | − | chfq, ohfq | 21 | 1 |
| intraday_20 | price_volume | 20 日平均日内收益（收盘/开盘） | 未知（冻结 −） | chfq, ohfq | 20 | 1 |
| price_pos_60 | price_volume | 收盘价在 60 日高低区间里的位置 | 未知（冻结 −） | chfq | 60 | 1 |
| e1_spike_fade | event | E1：10 日涨幅全市场前 2%、量比 ≥ 3，当天长上影线或高开低走（冲高回落）；短期过热叠加抛压显现，之后 5–20 天超额为负 | − | chfq, traded, volume_ratio, raw_high, raw_low, raw_open, raw_close | 11 | 1 |
| e2_quiet_accum | event | E2：低波动、价格横盘、温和放量、大单连续净流入、股东户数减少同时出现（低位吸筹）；知情资金在不推高价格的情况下收集筹码，之后 20–60 天超额为正 | + | chfq, traded, amount, mf_buy_lg_amount, mf_sell_lg_amount, mf_buy_elg_amount, mf_sell_elg_amount, holder_num_chg | 61 | 1 |
| e2_holder_drop | event | E2：最新已知股东户数相对上一期的减少幅度（−户数变化率）；户数减少说明筹码向少数人集中 | + | holder_num_chg | 0 | 1 |
| e3_inst_net_5 | flow_chips | E3：5 日内龙虎榜机构席位净买入占成交额比例；机构上榜买入代表有研究支撑的需求，之后偏正 | + | lhb_inst_net, amount | 5 | 1 |
| e3_hot_net_5 | flow_chips | E3：5 日内龙虎榜游资（非机构营业部）净买入占成交额比例；游资接力推高的价格之后偏反转 | − | lhb_hot_net, amount | 5 | 1 |
| turnover_rate_20 | price_volume | 20 日平均换手率（daily_basic）；换手过高代表投机与关注度过剩，后续收益偏低 | − | turnover_rate | 20 | 1 |
| volume_ratio_5 | price_volume | 5 日平均量比；短期放量吸引注意力买入，事后偏反转 | − | volume_ratio | 5 | 1 |
| pe_pctl_250 | fundamental | 市盈率（TTM）在本股过去 250 日中的分位；相对自身历史越贵，后续均值回归压力越大（亏损股不计） | − | pe_ttm | 250 | 1 |
| pb_pctl_250 | fundamental | 市净率在本股过去 250 日中的分位；相对自身历史越贵，后续均值回归压力越大 | − | pb | 250 | 1 |
| lu_streak | event | 截至当日的连续涨停天数（停牌日跳过）；连板后情绪过热，可买入的样本后续偏回落 | − | close_lu, traded | 1 | 1 |
| lu_count_20 | event | 过去 20 日收盘涨停次数；频繁涨停代表游资炒作，热度消退后偏弱 | − | close_lu, traded | 20 | 1 |
| lu_break_20 | event | 过去 20 日炸板次数（盘中触及涨停但收盘未封住）；封不住说明涨停价上抛压大，后续偏弱 | − | touch_lu, close_lu, traded | 20 | 1 |
| lu_seal_5 | event | 过去 5 日涨停封单金额合计占流通市值；封单越大说明涨停价上买盘越坚决，短期偏延续 | + | ll_fd_amount, circ_mv, traded | 5 | 1 |
| top10_conc | flow_chips | 前十大股东持股比例合计（股权集中度）；文献结论不一，事先不设方向 | 未知（冻结 +） | top10_ratio | 0 | 1 |
| top10_conc_chg | flow_chips | 前十大股东合计持股较上一报告期的变化；文献结论不一，事先不设方向 | 未知（冻结 +） | top10_ratio_chg | 0 | 1 |
| ni_yoy | fundamental | 归母净利润累计同比；盈利增长的信息被市场逐步吸收，存在盈利动量 | + | fin_ni_yoy | 0 | 1 |
| rev_yoy | fundamental | 营业收入累计同比；收入增长更难被会计手段操纵，反映真实需求扩张 | + | fin_rev_yoy | 0 | 1 |
| sue_ni | fundamental | 归母净利润 SUE（季节性随机游走）；业绩超预期后股价反应不足，公告后漂移（PEAD） | + | fin_ni_sue | 0 | 1 |
| sue_rev | fundamental | 营业收入 SUE（季节性随机游走）；收入超预期同样存在公告后漂移，且比利润更难粉饰 | + | fin_rev_sue | 0 | 1 |
| margin_bal_chg_5 | flow_chips | 5 日融资余额对数变化；杠杆资金短期快速加仓多为追涨，拥挤后偏反转 | − | margin_rzye_lag | 7 | 1 |
| margin_bal_chg_20 | flow_chips | 20 日融资余额对数变化；杠杆资金中期持续加仓代表乐观情绪累积，事后偏反转 | − | margin_rzye_lag | 22 | 1 |
| margin_buy_share_20 | flow_chips | 20 日融资买入额占成交额比例；杠杆买盘占比高说明交易拥挤，后续收益偏低 | − | margin_rzmre_lag, amount | 22 | 1 |
| margin_crowding | flow_chips | 融资余额占流通市值比例（拥挤度）；杠杆持仓越重，去杠杆时抛压越大 | − | margin_rzye_lag, circ_mv | 2 | 1 |
| mf_large_net_5 | flow_chips | 5 日大单+特大单净流入占成交额；大额委托更可能来自有信息优势的资金 | + | mf_buy_lg_amount, mf_sell_lg_amount, mf_buy_elg_amount, mf_sell_elg_amount, amount | 5 | 1 |
| mf_large_net_20 | flow_chips | 20 日大单+特大单净流入占成交额；有信息优势的资金持续净买入 | + | mf_buy_lg_amount, mf_sell_lg_amount, mf_buy_elg_amount, mf_sell_elg_amount, amount | 20 | 1 |
| mf_elg_net_5 | flow_chips | 5 日特大单净流入占成交额；最大档委托最接近机构行为，信息含量最高 | + | mf_buy_elg_amount, mf_sell_elg_amount, amount | 5 | 1 |
| mf_small_net_20 | flow_chips | 20 日小单净流入占成交额；小单多为散户噪声交易，散户集中买入的股票后续偏弱 | − | mf_buy_sm_amount, mf_sell_sm_amount, amount | 20 | 1 |
| e6_fcst_upgrade_60 | event | E6：60 日内最近一次业绩预告相对同期上一次预告的上修幅度（百分点）；预告上修是管理层释放的超预期信息，市场反应不足，公告后 20–60 天正向漂移 | + | ev_fcst_up | 60 | 1 |
| e6_yoy_ann_60 | event | E6：60 日内最近一次业绩预告（下限）或快报的归母净利润同比（%）；大幅超过去年同期的业绩，公告后存在盈余公告漂移 | + | ev_yoy_ann | 60 | 1 |
| e7_insider_net_60 | event | E7：60 日内公告的董监高与大股东增减持合计（占流通股本 %，增持为正）；内部人掌握更多信息，增持看好、减持看空 | + | ev_insider_net | 60 | 1 |
| e8_unlock_ahead | event | E8：已公告、在今天前 7 天到后 30 天（自然日）内解禁的比例合计（占公告前一交易日流通盘 %）；解禁带来潜在供给，解禁前后承压 | − | unlock_ahead_ratio | 0 | 2 |
| e9_crowd_chg_10 | flow_chips | E9：融资余额占流通市值比例的 10 日变化（短期急升）；杠杆资金快速拥挤，之后反转 | − | margin_rzye_lag, circ_mv | 12 | 1 |
| e9_crowd_pctl_250 | flow_chips | E9：融资余额占流通市值比例在本股过去 250 日中的分位（历史高位）；拥挤处于高位，之后反转 | − | margin_rzye_lag, circ_mv | 250 | 1 |
| e10_seal_ratio | event | E10：涨停当天封单金额占流通市值的比例（非涨停为 NaN）；封单越强说明买盘越坚决，次日溢价越高 | + | ll_fd_amount, circ_mv | 0 | 1 |
| e10_high_break | event | E10：高位板（此前连续涨停 ≥ 3 天）当天炸板；接力资金撤退，之后风险集中释放 | − | close_lu, touch_lu, traded | 5 | 1 |
| e11_surv_jump | event | E11：近 20 日调研机构数减去此前 120 日的 20 日平均；机构关注突然增加往往先于基本面信息被市场认识 | + | surv_inst_n | 140 | 1 |
| e12_repurchase_60 | event | E12：60 日内公告的回购预案计划金额占总市值比例；回购是管理层认为低估的信号，也是实际的买盘 | + | ev_repurchase_amt, total_mv | 60 | 1 |
| e13_block_deep_20 | event | E13：20 日内深度折价（≥ 5%）大宗交易金额占流通市值比例；大股东折价出货，二级市场承接压力大 | − | ev_block_deep_amt, circ_mv | 20 | 1 |
| e14_winner_rate | fundamental | E14：获利盘比例（cyq_perf.winner_rate，前一交易日）；获利盘多可能是抛压，也可能是趋势，事先不设方向 | 未知（冻结 −） | cyq_winner_rate_lag | 1 | 1 |
| e14_cost_dev | fundamental | E14：收盘价相对平均成本（weight_avg，前一交易日）的偏离；成本线可能是支撑或压力，事先不设方向 | 未知（冻结 +） | raw_close, cyq_weight_avg_lag | 1 | 1 |
| e14_dense_dist | fundamental | E14：收盘价离成本密集区中心（cost_50pct）的距离，按 15%–85% 成本区间宽度标准化；接近密集区时支撑或压力最强，事先不设方向 | 未知（冻结 +） | raw_close, cyq_cost_15pct_lag, cyq_cost_50pct_lag, cyq_cost_85pct_lag | 1 | 1 |

## 候选卡（`vinf/alpha/cards.py`，定义见 `docs/ALPHA_CANDIDATES.md`）

试验次数 = 卡片参数网格的大小（每个特征、每个事件定义各 1 次）。卡片只定义“测什么”，不代表有效。

| 卡 | 名称 | 状态 | 用途 | 事先方向 | 特征 | 事件定义 | 试验次数 | 依赖的表 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 冲高回落 | registered | 持仓的止盈和回避 | − | e1_spike_fade | E1_spike_fade（−，h=10） | 2 | daily, daily_basic |
| E2 | 低位吸筹 | registered | 提前布局 | + | e2_quiet_accum, e2_holder_drop | E2_quiet_accum（+，h=20） | 3 | moneyflow, stk_holdernumber |
| E3 | 龙虎榜席位 | registered | 独立信号 | + | e3_inst_net_5, e3_hot_net_5 | E3_inst_buy（+，h=5）；E3_hot_buy（−，h=5） | 4 | top_inst |
| E4 | 盘中资金反应 | definition_only | 买卖点，以及对 E1、E2 的确认 | 0 | e4_price_impact, e4_tail_strength, e4_vwap_dev, e4_close_auction | — | —（未登记） | 5 分钟线（R2 回补） |
| E5 | 试探性拉升 | definition_only | 检验“试盘”说法是否有统计意义 | 0 | e5_probe_flag | — | —（未登记） | 5 分钟线（R2 回补）, daily |
| E6 | 业绩超预期漂移 | registered | 独立信号 | + | e6_fcst_upgrade_60, e6_yoy_ann_60 | E6_fcst_upgrade（+，h=20）；E6_yoy_beat_50（+，h=20）；E6_yoy_beat_100（+，h=20） | 5 | forecast, express |
| E7 | 重要股东增减持 | registered | 独立信号；减持计划用于回避 | + | e7_insider_net_60 | E7_increase_any（+，h=20）；E7_increase_exec（+，h=20）；E7_decrease_any（−，h=20） | 4 | stk_holdertrade, pledge_stat |
| E8 | 限售股解禁 | registered | 持仓回避 | − | e8_unlock_ahead | E8_unlock_5pct（−，h=25） | 2 | share_float, daily_basic |
| E9 | 融资拥挤 | registered | 止盈与回避 | − | e9_crowd_chg_10, e9_crowd_pctl_250 | — | 2 | margin_detail, daily_basic |
| E10 | 涨停生态 | registered | 次日溢价；高位炸板用于回避 | + | e10_seal_ratio, e10_high_break | E10_high_break（−，h=5） | 3 | limit_list_d, daily, stk_limit |
| E11 | 机构调研 | registered | 独立信号 | + | e11_surv_jump | E11_surv_spike（+，h=20） | 2 | stk_surv |
| E12 | 回购 | registered | 独立信号 | + | e12_repurchase_60 | E12_plan（+，h=20） | 2 | repurchase |
| E13 | 大宗交易 | registered | 持仓回避 | − | e13_block_deep_20 | E13_deep_multi（−，h=10） | 2 | block_trade, daily |
| E14 | 筹码与成本线 | registered | 止盈和低吸 | 0 | e14_winner_rate, e14_cost_dev, e14_dense_dist | — | 3 | cyq_perf |
| E15 | 公告和新闻事件 | deferred | 负面事件回避；正面事件待定 | − | — | — | —（未登记） | news.db / cninfo |
