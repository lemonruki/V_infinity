预登记：4c4e37c

# W2E 事件特征重新评估（family=w2e_events_2020_2021，开工令 SO-20261012-02，AUTH:FACTORY-LONGRUN-700）

- 窗口：决策日 20200102..20211231，出场日不越过 20211231；主周期 h = 10
- 判定：可用事件 < 30 → 无法评估；|t| < 1.5 → 淘汰；t 取 t_cluster、t_date、t_cons 中绝对值最小者
- 本阶段已用试验（运行前）：0；本次 2
- 只报“淘汰 / 存活”和原始统计量；结论由审查方裁定。

| 特征 | 事先方向 | 对照口径 | 可用事件 | h | CAR 均值 | t | t_cluster | t_date | t_cons | 结果 |
|---|---|---|---|---|---|---|---|---|---|---|
| e6_fcst_upgrade_60 | +1 | industry+size+momentum（行业 = 当前截面） | 92 | 1 | 0.0044 | 0.83 | 0.83 | 1.96 | 1.96 |  |
| e6_fcst_upgrade_60 | +1 | industry+size+momentum（行业 = 当前截面） | 92 | 5 | 0.0028 | 0.33 | 0.33 | 1.17 | 1.22 |  |
| e6_fcst_upgrade_60 | +1 | industry+size+momentum（行业 = 当前截面） | 92 | 10 | 0.0088 | 0.78 | 0.78 | 1.06 | 1.08 | 淘汰（weak） |
| e6_fcst_upgrade_60 | +1 | industry+size+momentum（行业 = 当前截面） | 92 | 20 | 0.0087 | -0.07 | 0.39 | -0.08 | -0.07 |  |
| e10_seal_ratio | +1 | size_only | 5874 | 1 | -0.0094 | -6.12 | -7.35 | -6.12 | -6.12 |  |
| e10_seal_ratio | +1 | size_only | 5874 | 5 | -0.0158 | -1.60 | -5.42 | -5.71 | -1.60 |  |
| e10_seal_ratio | +1 | size_only | 5874 | 10 | -0.0211 | -1.60 | -5.37 | -6.54 | -1.60 | 存活（sign_flip） |
| e10_seal_ratio | +1 | size_only | 5874 | 20 | -0.0303 | -1.70 | -6.34 | -8.64 | -1.70 |  |

## 剔除明细

- e6_fcst_upgrade_60：输入 168，unknown_code 0，after_window 0，sealed 0，entry_infeasible 6，no_controls 70
- e10_seal_ratio：输入 8690，unknown_code 0，after_window 0，sealed 18，entry_infeasible 2791，no_controls 7

## 说明
- 数据：`lemonruki/V_infinity_data` fc3b64a（导出代码 65ddaff，v1，verify 通过）；运行代码 2199cbb；台账运行前 59 条，运行后 61 条。
- e10_seal_ratio 判为 sign_flip：事先方向 +1，h = 10 的 CAR 为负（t = −1.60）。按 `docs/W3_PREREG.md` 第 2 节，进入 W3 时方向取 −1，
  标注“方向由 2020–2021 年数据决定”，交审查方裁定。e10 的 t_date / t_cluster 远大于 t_cons，主 t 取三者中绝对值最小者。
- e10 的事件里 2791 个因 td+1 开盘涨停或停牌买不进被剔除（红线 6）；e6 有 70 个找不到足够的同行业 × 市值 × 动量对照。
- 只报原始统计量，不构成显著性结论。
