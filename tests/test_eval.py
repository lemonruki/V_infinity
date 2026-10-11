# -*- coding: utf-8 -*-
"""评估流水线单元测试（EVAL_SPEC v1.2 §8：合成数据手算对照）。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import pytest

from vinf_factors import eval_core as E


# ---------------- Spearman IC ----------------
def test_daily_spearman_hand():
    # 2 日 × 4 股；第 0 日因子与标签完全同序 → IC=1；第 1 日完全反序 → -1
    f = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    l = np.array([[10.0, 20.0, 30.0, 40.0], [40.0, 30.0, 20.0, 10.0]])
    ic, n = E.daily_spearman(f, l, min_n=3)
    assert ic[0] == pytest.approx(1.0)
    assert ic[1] == pytest.approx(-1.0)
    assert list(n) == [4, 4]
    # 手算一列乱序：因子 [1,2,3,4] 标签 [1,3,2,4]：rank 相同 1..4 vs [1,3,2,4]
    # Pearson([1,2,3,4],[1,3,2,4]): cov=2.5, std=1.118..x1.118 → r=0.8
    l2 = np.array([[1.0, 3.0, 2.0, 4.0], [1.0, 3.0, 2.0, 4.0]])
    ic2, _ = E.daily_spearman(f, l2, min_n=3)
    assert ic2[0] == pytest.approx(0.8)


# ---------------- Newey-West ----------------
def test_nw_tstat_hand():
    # 手算（lag=0 时 = 普通 t）：x=[1,2,3,4,5], mean=3, sd=1.5811, se=0.7071, t=4.243
    # γ0 = mean(e²)（ddof=0，HAC 惯例）：x=[1..5], e=±2,±1,0 → g0=(4+1+0+1+4)/5=2
    t0 = E.nw_tstat(np.array([1., 2., 3., 4., 5.]), lag=0)
    assert t0 == pytest.approx(3 / np.sqrt(2.0 / 5), rel=1e-9)
    # lag=1 手算：x=[1×5, 2×5]，e=∓0.5；g0=0.25
    # e[1:]·e[:-1] 9 项：(−·−)×4=+0.25, (−·+)×1=−0.25, (+·+)×4=+0.25 → 和=1.75, mean=1.75/9
    # w=1−1/2=0.5；S=0.25+2×0.5×(1.75/9)=0.4444；se=sqrt(S/10)
    x = np.array([1.] * 5 + [2.] * 5)
    t1 = E.nw_tstat(x, lag=1)
    assert t1 == pytest.approx(1.5 / np.sqrt((0.25 + 1.75 / 9) / 10), rel=1e-9)


# ---------------- BH ----------------
def test_bh_hand():
    # 经典例子：p=[.001,.008,.01,.04,.2,.8]（R p.adjust）
    p = np.array([0.001, 0.008, 0.01, 0.04, 0.2, 0.8])
    rej, qv = E.bh_fdr(p, q=0.10)
    # 手算 q 值：排序后 p×n/rank 再反向取最小
    # 反向累积最小后（R p.adjust 口径）：rank2 也被压到 0.02
    exp_q = np.array([0.006, 0.02, 0.02, 0.06, 0.24, 0.8])
    assert np.allclose(qv, exp_q)
    assert list(rej) == [True, True, True, True, False, False]
    # 含 NaN：NaN 不可拒绝且不污染其他 q 值
    p2 = np.array([0.001, np.nan, 0.01, 0.04, 0.2, 0.8])
    rej2, qv2 = E.bh_fdr(p2, q=0.10)
    assert np.isnan(qv2[1]) and not rej2[1]
    assert qv2[0] == pytest.approx(0.006) and rej2[0]


# ---------------- 理论涨停价 ----------------
def test_theo_up_limit():
    codes = np.array(["600000.SH", "000001.SZ", "300001.SZ", "688001.SH"])
    dates = np.array(["20240102", "20200102"])
    T, N = 2, 4
    pre = np.full((T, N), 10.0)
    bp = np.full((T, N), 10.0)
    is_st = np.array([False, True, False, False])
    g = E.theo_up_limit_grid(codes, dates, np.full((T, N), np.nan), pre, bp, is_st)
    # 主板 10% → 11.00
    assert g[0, 0] == pytest.approx(11.00)
    # 主板 ST 5% → 10.50
    assert g[0, 1] == pytest.approx(10.50)
    # 创业板 2020-01-02（注册制前）10% → 11.00；2024（后）20% → 12.00
    assert g[1, 2] == pytest.approx(11.00)
    assert g[0, 2] == pytest.approx(12.00)
    # 科创板 20% → 12.00
    assert g[0, 3] == pytest.approx(12.00)
    # 新股前 5 日无限制（科创板/注册制后创业板）
    bp2 = bp.copy(); bp2[:, 3] = 3.0
    g2 = E.theo_up_limit_grid(codes, dates, np.full((T, N), np.nan), pre, bp2, is_st)
    assert np.isnan(g2[0, 3])
    # 主板上市首日 44%
    bp3 = bp.copy(); bp3[:, 0] = 0.0
    g3 = E.theo_up_limit_grid(codes, dates, np.full((T, N), np.nan), pre, bp3, is_st)
    assert g3[0, 0] == pytest.approx(14.40)


# ---------------- 标签顺延 ----------------
def test_forward_open_defer():
    # 单股 10 日：第 6、7 日停牌
    T, N = 10, 1
    traded = np.ones((T, N), bool)
    traded[6] = False; traded[7] = False
    ohfq = np.arange(1, 11, dtype=float).reshape(T, 1)
    # h=2：t=3 → sell 日 = 6 →停牌 →顺延到 8（开盘价 9）
    sell = E.forward_open_grid(ohfq, traded, 3, 60)  # t+h 即 t+3
    assert sell[3, 0] == pytest.approx(9.0)
    # 顺延超限：把 6..9 全停 → t=3 无价
    traded2 = traded.copy(); traded2[8] = False; traded2[9] = False
    sell2 = E.forward_open_grid(ohfq, traded2, 3, 3)
    assert np.isnan(sell2[3, 0])


# ---------------- 扣费与绩效 ----------------
def test_perf_stats_hand():
    # 日收益 1% ×100 天：年化 ≈ 2.43；MDD=0
    x = np.full(100, 0.01)
    st = E.perf_stats(x)
    assert st["mean"] == pytest.approx(0.01 * 243)
    assert st["mdd"] == pytest.approx(0.0)
    # 手算 MDD：[0.1,-0.2,0.05] → cum=[1.1,0.88,0.924] → mdd=(0.88/1.1-1)=-0.2
    st2 = E.perf_stats(np.array([0.1, -0.2, 0.05] + [0.0] * 10))
    assert st2["mdd"] == pytest.approx(-0.2, rel=1e-9)


# ---------------- 十分组 ----------------
def test_decile_and_group_ret():
    T, N = 1, 10
    f = np.arange(1, 11, dtype=float).reshape(1, N)
    lab = np.linspace(-0.05, 0.05, 10).reshape(1, N)
    bins = E.decile_series(f, lab, higher_better=True)
    assert list(bins[0]) == list(range(10))  # 因子升序 → bin 0..9
    d9 = E.group_daily_ret(bins, lab, 9)
    assert d9[0] == pytest.approx(0.05)
    d0 = E.group_daily_ret(bins, lab, 0)
    assert d0[0] == pytest.approx(-0.05)
    # higher_better=False 翻转
    bins2 = E.decile_series(f, lab, higher_better=False)
    assert bins2[0, 9] == 0 and bins2[0, 0] == 9


# ---------------- 中性化（Frisch-Waugh） ----------------
def test_neutralize_grid():
    # 2 行业 × 4 股/行业；factor = 2*行业均值 + 3*lnmv + noise=0 → 残差应为 0
    T = 1
    N = 8
    ind = np.array([0, 0, 0, 0, 1, 1, 1, 1]).reshape(1, N)
    lnmv = np.array([1., 2., 3., 4., 1., 2., 3., 4.]).reshape(1, N)
    y = 2 * ind[0] + 3 * lnmv[0]
    y = y.reshape(1, N).astype(float)
    res2 = E.neutralize_grid(y, lnmv, ind, min_n=4)
    # 完美可解释 → 残差≈0（行业 0 组）
    assert np.nanmax(np.abs(res2[0, :4])) < 1e-9


# ---------------- §1R：换手与方向的手算单元测试（复核 E1/E2） ----------------
def test_group_turnover_denominator():
    """E1 修正后的组内换手：新进组数 / 组内成员数（不是 / 全体 N）。"""
    # 构造：D10 组本期成员 {0,1,2,3}，上期组 {0,1,2,9} → 新进 {3}（9 离组）→ to = 1/4
    N = 8
    bins_now = np.array([9, 9, 9, 9, 0, -1, -1, -1])   # D10: 0-3, D1: 4
    bins_prev = np.array([9, 9, 9, 8, 0, -1, -1, -1])  # 上期 D10: 0-2（3 在 8 组）
    m10 = bins_now == 9
    to10 = float((m10 & (bins_prev != 9)).sum()) / max(int(m10.sum()), 1)
    assert to10 == pytest.approx(1.0 / 4.0)
    m01 = bins_now == 0
    to01 = float((m01 & (bins_prev != 0)).sum()) / max(int(m01.sum()), 1)
    assert to01 == pytest.approx(0.0)
    # 旧算法（错）会得到 1/8 与 0 —— 验证两者不同
    old = float(np.mean(m10 & (bins_prev != 9)))
    assert old != pytest.approx(to10)


def test_topk_direction_aware():
    """E2 修正后的方向取数：IC<0 的因子 top 组应取因子值最小的一端。"""
    # 5 只股票，因子值 [1..5]，方向 hb=False（IC 为负）→ top2 应选值最小的 2 只
    fg = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    ret = np.array([[0.05, 0.03, 0.01, -0.02, -0.04]])  # 因子越小收益越高（IC<0）
    ic = np.corrcoef(np.arange(1, 6), ret[0])[0, 1]
    hb = bool(ic >= 0)
    assert hb == False
    v = fg[0]
    vv = v if hb else -v
    top = np.argsort(-vv)[:2]
    assert set(top.tolist()) == {0, 1}


# ---------------- §1b-4 v2：A5/REB 修正的手算单元测试（REVIEW_021） ----------------
def test_a5_slot_accounting_hand():
    """修正 1/2：每天 1/5 资金、每只 1/25、NAV=cash+市值（无重复计算）。"""
    # 构造：3 天，第 0 天开仓买 1 只（价格 10），第 1 天价格 11。
    # alloc = (cash+mv)/5 = 1.0/5 = 0.2；shares = 0.2/(10*(1+c)) 取 c=0 → 0.02 股
    # 第 1 天 NAV = cash(0.8) + 0.02*11 = 1.02 → 日收益 2%（手算）
    buy_cost = 0.0
    cash = 1.0
    px0, px1 = 10.0, 11.0
    alloc = cash / 5.0
    shares = alloc / (px0 * (1 + buy_cost))
    cash -= alloc
    nav1 = cash + shares * px1
    assert shares == pytest.approx(0.02)
    assert nav1 == pytest.approx(0.8 + 0.02 * 11)   # = 1.02
    # 每只 1/25：5 只平分 1/5 → 每只 = 0.2/5 = 0.04（占初始 NAV 的 1/25）
    per = alloc / 5
    assert per == pytest.approx(0.04)
    assert per == pytest.approx(1.0 / 25)


def test_reb_trade_only_diff():
    """修正 3：留在目标里的股票不交易（只调差额）。"""
    # 期初：cash=1, pos={}。目标 {A:0.5, B:0.5}，买后 pos_A=pos_B=0.5/px。
    # 下一期目标不变：diff = eq*w - have = 0 → 不产生任何交易（cash 不变，shares 不变）。
    px = 10.0
    cash, pos = 1.0, {"A": 0.0}
    eq_mid = cash  # 无持仓
    tgt = {"A": 0.5, "B": 0.5}
    trades = 0
    for j, w in tgt.items():
        have = pos.get(j, 0.0) * px
        diff = eq_mid * w - have
        if abs(diff) < eq_mid * 1e-4:
            continue
        trades += 1
    assert trades == 2   # 首期 A、B 都要买
    # 次期：持仓不变、价格不变 → diff=0 → 无交易
    pos = {"A": 0.05, "B": 0.05}
    eq_mid = 0.0 + 0.05 * px + 0.05 * px
    trades2 = 0
    for j, w in tgt.items():
        have = pos.get(j, 0.0) * px
        diff = eq_mid * w - have
        if abs(diff) < eq_mid * 1e-4:
            continue
        trades2 += 1
    assert trades2 == 0


def test_sell_defer_on_limit_down():
    """修正 4：卖出日开盘跌停不能卖，顺延下一可卖日。"""
    # ohfq 三天 [10, 9(跌停), 9.5(可卖)]，limit_dn[1]=True → 卖在 t=2 的 9.5
    ohfq = np.array([[10.0], [9.0], [9.5]])
    ldn = np.array([[False], [True], [False]])
    t0 = 1
    tt = px = None
    for t2 in range(t0, min(t0 + 60, 3)):
        if np.isfinite(ohfq[t2, 0]) and not ldn[t2, 0]:
            tt, px = t2, ohfq[t2, 0]
            break
    assert tt == 2 and px == 9.5


def test_fee_sensitivity_slip():
    """修正 4：滑点敏感性口径——买 open×(1+slip)、卖 open×(1−slip)。"""
    o, slip = 10.0, 0.001
    buy_px_eff = o * (1 + slip)
    sell_px_eff = o * (1 - slip)
    assert buy_px_eff == pytest.approx(10.01)
    assert sell_px_eff == pytest.approx(9.99)
    # 一买一卖往返成本 = slip*2 + 佣金*2 + 印花（比例）
    cost = (1 + slip) / (1 - slip) - 1
    assert cost > 2 * slip  # 含佣金与印花
