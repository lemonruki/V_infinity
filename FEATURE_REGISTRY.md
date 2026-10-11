# 特征登记表（自动生成，勿手改）

由 `python scripts/export_registry.py` 从 `vinf/alpha/registry.py` 的 REGISTRY 生成；
新增或修改特征后重跑本脚本。CI 用 `--check` 核对本文件没有过期。

- 预期方向：事先假设（sign_prior），**不是检验结论**；`未知` = 不预设方向。
- 数据：特征声明的输入网格，必须都在 `registry.ALLOWED_INPUTS`（point-in-time 的 T×N 网格）里。
- 预热：需要的历史交易日数（lookback）。

共 31 个特征（price_volume 17，flow_chips 10，fundamental 4）；来源模块：features_basic, features_fin, features_flow。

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
| intraday_20 | price_volume | 20 日平均日内收益（收盘/开盘） | 未知 | chfq, ohfq | 20 | 1 |
| price_pos_60 | price_volume | 收盘价在 60 日高低区间里的位置 | 未知 | chfq | 60 | 1 |
| top10_conc | flow_chips | 前十大股东持股比例合计；股权集中时大股东与公司利益绑定更紧、可流通筹码少，长期收益偏高 | + | top10_ratio | 0 | 1 |
| top10_conc_chg | flow_chips | 前十大股东合计持股较上一报告期的变化；主要股东增持反映知情者看好，减持反之 | + | top10_ratio_chg | 0 | 1 |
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
