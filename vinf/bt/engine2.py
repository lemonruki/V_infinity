# -*- coding: utf-8 -*-
"""引擎 v2（1C / 冻结模拟用）——BT-AUDIT 四项修正落地 + plan/fill 就绪的执行语义。

与 t1b_grid.periodic_backtest 的差异（全部来自审计结论）：
1. **未复权计价**（A2）：手数/名义额/涨跌停/成交价全部用当日原始价；分红以现金
   注入（dividend 表 div_proc='实施'，ex_date 到账 cash_div_tax 元/股）——真实账户
   语义；收益率由 NAV（现金+持股×原始收盘+累计分红）自然得出。
2. **日期费率**（A8）：印花税卖出侧 2023-08-28 前 0.001、之后 0.0005；过户费
   2022-04-29 前 0.00002、之后 0.00001；佣金万 2.5、最低 5 元。
3. **delist_zero**：持有期内退市当日按 0 计价平仓（P0 防御）。
4. **风控硬规则**（REVIEW_064）：收盘价<2 元、总市值<10 亿不入选（风控，非 alpha）。
5. **ST 三档**（ST1）：exclude_all / exclude_star（只剔 *ST、PT）/ include_all。
6. 容量：单笔 ≤ 前一日成交额 × capacity_pct。
7. plan/fill 分离：`plan_day()` 纯决策（输入当日视图，输出目标名单与指令），
   `fill_day()` 纯执行（开盘成交/顺延/退市/分红）——冻结模拟直接复用。
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime

FEE = 0.00025
COMM_MIN = 5.0
STAMP_SPLIT = "20230828"      # 卖出印花税 0.001 → 0.0005
TRANS_SPLIT = "20220429"      # 过户费 0.00002 → 0.00001


def fees_at(d: str, side: str):
    """按日期返回 (stamp, transfer)。买入侧无印花税。"""
    stamp = 0.001 if d < STAMP_SPLIT else 0.0005
    trans = 0.00002 if d < TRANS_SPLIT else 0.00001
    return (0.0 if side == "buy" else stamp), trans


@dataclass
class ExecConfig:
    capital: float = 300_000.0
    slip: float = 0.001
    st_policy: str = "exclude_all"       # exclude_all / exclude_star / include_all
    risk_px_min: float = 2.0             # 收盘价下限（风控）
    risk_mv_min_wan: float = 100_000.0   # 总市值下限（万元）= 10 亿
    capacity_pct: float = 0.01           # 单笔 ≤ 前一日成交额 × pct
    use_lot: bool = True
    dividends: bool = True
    delist_zero: bool = True
    price_mode: str = "raw"              # "raw"=未复权 / "hfq"=后复权（复现用）
    constant_fees: bool = False          # True=常数费率（复现旧引擎用）
    sell_on_decision: bool = False       # True=卖在决策日开盘（旧引擎口径，复现用）
    legacy_t1_filter: bool = False       # True=旧 t+1 一字过滤（REVIEW_073 二：默认改为候补名单）
    bench_mult: int = 2                  # 候补名单倍数（前 bench_mult*K 名，默认 2K）
    # ---- REVIEW_092 §3 修正开关（默认 False=旧口径；v3 逐项归因用；全关
    #      时必须复现旧基线 11.61%）----
    fix_limit_open: bool = False         # 3.1 买侧：开盘≥涨停即跳过递补（不限一字）；卖侧条件见 fix_sell_defer
    fix_sell_defer: bool = False         # 3.1卖+3.5：开盘≤跌停即顺延且**次日再试**（旧=一字才顺延+同日双试+等30日）
    fix_susp_mark: bool = False          # 3.2 停牌持仓按最后收盘价计价（旧=买入价）
    fix_delist_lookback: bool = False    # 3.4 退市对价回看不限14天（最近有收盘价之日）
    # REVIEW_098 三：S 前缀（未股改）过滤——回测与生产必须一致。
    # 用 namechange 当天的历史名称判定（PIT 安全），默认打开。
    exclude_s_prefix: bool = True


def st_kind_grid(con, dates, codes, ci):
    """ST 分级网格：0=正常 1=ST 2=*ST/PT/退市整理期。
    REVIEW_072 二.1：统一调用 vinf.data.st（全库唯一实现），不再自行匹配前缀。"""
    from vinf.data.st import st_kind_grid as _st_grid
    return _st_grid(con, dates, codes, ci)


def augment_base(base, con):
    """在 research_engine.load_base 结果上补执行层网格：
    raw_open/raw_close（未复权）、amount（千元→元）、total_mv（万元）、st_kind、
    dividends 事件表 [(j, ex_idx, per_share)]。"""
    dates = base["dates"]
    T, N = base["T"], base["N"]
    codes = list(base["codes"])
    ci = {c: j for j, c in enumerate(codes)}
    di = {d: t for t, d in enumerate(dates)}
    suf = [c + (".SH" if c.startswith(("6", "9")) else ".SZ") for c in codes]
    # REVIEW_093 三.2（C3=867s 超 600s 任务超时）：SQL 按网格日期窗收窄。
    # 窗外行本来就会被下面的 di 映射丢掉，所以输出不变、纯提速。
    d_lo, d_hi = dates[0], dates[-1]
    raw_o = np.full((T, N), np.nan)
    raw_c = np.full((T, N), np.nan)
    amt = np.full((T, N), np.nan)
    for i in range(0, len(suf), 500):
        batch = suf[i:i + 500]
        bp = ",".join("?" * len(batch))
        df = pd.read_sql_query(
            f"SELECT ts_code, trade_date, open, close, amount FROM daily "
            f"WHERE ts_code IN ({bp}) AND trade_date>=? AND trade_date<=?",
            con, params=batch + [d_lo, d_hi])
        df["bare"] = df.ts_code.str[:6]
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.bare.map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)
        for col, grid in (("open", raw_o), ("close", raw_c)):
            v = pd.to_numeric(df[col], errors="coerce").to_numpy()
            grid[ii[m].astype(int), jj[m].astype(int)] = v[m]
        v = pd.to_numeric(df.amount, errors="coerce").to_numpy() * 1000.0   # 千元→元
        amt[ii[m].astype(int), jj[m].astype(int)] = v[m]
    mv = np.full((T, N), np.nan)
    for i in range(0, len(suf), 500):
        batch = suf[i:i + 500]
        bp = ",".join("?" * len(batch))
        df = pd.read_sql_query(
            f"SELECT ts_code, trade_date, total_mv FROM daily_basic "
            f"WHERE ts_code IN ({bp}) AND trade_date>=? AND trade_date<=?",
            con, params=batch + [d_lo, d_hi])
        df["bare"] = df.ts_code.str[:6]
        ii = df.trade_date.astype(str).map(di).to_numpy()
        jj = df.bare.map(ci).to_numpy()
        m = ~pd.isna(ii) & ~pd.isna(jj)
        v = pd.to_numeric(df.total_mv, errors="coerce").to_numpy()
        mv[ii[m].astype(int), jj[m].astype(int)] = v[m]
    div = []
    dv = pd.read_sql_query(
        "SELECT ts_code, ex_date, cash_div_tax, "
        "COALESCE(stk_bo_rate,0) bo, COALESCE(stk_co_rate,0) co "
        "FROM dividend "
        "WHERE div_proc='实施' AND ex_date IS NOT NULL AND ex_date!=''", con)
    dv["bare"] = dv.ts_code.str[:6]
    # 去重：同一股票同一除权日取一条（600378 有同日双行导致现金分红双计）
    dv = dv.drop_duplicates(subset=["bare", "ex_date"], keep="first")
    for _, r in dv.iterrows():
        j = ci.get(r.bare)
        k = di.get(str(r.ex_date))
        if j is not None and k is not None:
            cash = float(r.cash_div_tax) if r.cash_div_tax and pd.notna(r.cash_div_tax) else 0.0
            bo = float(r.bo) if r.bo and pd.notna(r.bo) else 0.0
            co = float(r.co) if r.co and pd.notna(r.co) else 0.0
            if cash > 0 or bo > 0 or co > 0:
                div.append((j, k, cash, bo, co))
    base.update(raw_open=raw_o, raw_close=raw_c, amount=amt, total_mv=mv,
                dividends=sorted(div, key=lambda x: (x[1], x[0])),
                st_kind=st_kind_grid(con, dates, codes, ci),
                board=np.array([0 if str(c).startswith("68") else
                                1 if str(c).startswith("30") else 2 for c in codes]))
    return base


def min_lot(board_code: int) -> int:
    return 200 if board_code == 0 else 100          # 科创板 200 股门槛


class Engine2:
    """定期全换仓（用户结构）。plan_day=决策（t 收盘后），fill_day=执行（t+1 开盘）。
    冻结模拟可直接复用这两个入口（决策/执行分离）。"""

    def __init__(self, base, cfg: ExecConfig):
        self.b = base
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.cash = float(self.cfg.capital)
        self.positions = []            # dict(j, shares, px_in, cost, buy_t)
        self.trades = []
        self.executions = []  # R85: actual cash executions, separate from closed-trade P&L
        self.div_cash_total = 0.0
        self.stats = dict(deferred=0, delist_zero=0, max_loss=0.0)

    def _px_open(self, t, j):
        """按 price_mode 取开盘价。"""
        b = self.b
        g = b["ohfq"] if self.cfg.price_mode == "hfq" else b["raw_open"]
        return g[t, j]

    def _px_close(self, t, j):
        """按 price_mode 取收盘价。"""
        b = self.b
        g = b["chfq"] if self.cfg.price_mode == "hfq" else b["raw_close"]
        return g[t, j]

    def _fees(self, d, side):
        """按 constant_fees 取费率。"""
        if self.cfg.constant_fees:
            return (0.0 if side == "buy" else 0.0005), 0.00001
        return fees_at(d, side)

    # ---------- 决策（t 收盘后；纯读，不触碰账户） ----------
    def plan_day(self, score, t, K, pool):
        """决策日选股。REVIEW_073 二：默认只用 t 日信息，返回前 bench_mult*K 名
        作为候补名单（含目标 K + 递补），t+1 一字/停牌在成交阶段处理。
        legacy_t1_filter=True 时用旧口径（t+1 预过滤，仅回测兼容/复现）。"""
        b, cfg = self.b, self.cfg
        # REVIEW_090 修复：默认口径（非 legacy）只用 t 日信息，允许 t 为 base
        # 最后一天（生产计划：决策日=数据末日的边界情形）。legacy_t1_filter
        # 真正读 t+1 → 仍要求 t+1 < T。回测中决策日天然满足 t+1<T，行为不变。
        if cfg.legacy_t1_filter and t + 1 >= b["T"]:
            return []
        sc = score[t].copy()
        st_k = b["st_kind"][t]
        if cfg.st_policy == "exclude_all":
            sc[st_k > 0] = np.nan
        elif cfg.st_policy == "exclude_star":
            sc[st_k == 2] = np.nan
        board = b["board"]
        if pool == "main":
            sc[board != 2] = np.nan
        elif pool == "chinext":
            sc[board != 1] = np.nan
        else:
            raise ValueError(f"pool={pool}（split 由 main+chinext 两次 plan 组合；科创板 pool=star 另配）")
        # REVIEW_098 三：S 前缀过滤（未股改，涨跌停 5%）——回测=生产
        if cfg.exclude_s_prefix and "s_prefix" in b:
            sc[b["s_prefix"][t]] = np.nan
        px, mv = b["raw_close"][t], b["total_mv"][t]
        sc[np.isfinite(px) & (px < cfg.risk_px_min)] = np.nan      # 风控：<2 元
        sc[np.isfinite(mv) & (mv < cfg.risk_mv_min_wan)] = np.nan  # 风控：<10 亿

        if cfg.legacy_t1_filter:
            # 旧口径：t+1 预过滤（含未来信息，仅复现用）
            sc[~b["traded"][t + 1]] = np.nan
            sc[b["one_word_up"][t + 1]] = np.nan
            sc[b["delist"][t + 1]] = np.nan
            n_select = K                               # 旧口径选 K 即可
        else:
            # 默认（REVIEW_073 二）：只用 t 日信息；t 日已停牌/退市排除
            sc[~b["traded"][t]] = np.nan
            sc[b["delist"][t]] = np.nan
            n_select = K * cfg.bench_mult              # 候补名单 = 前 2K 名

        order = np.argsort(-np.where(np.isfinite(sc), sc, -np.inf))
        return [int(j) for j in order[:n_select] if np.isfinite(sc[int(j)])]

    # ---------- 执行 ----------
    def _is_forced_delist(self, j, ex):
        """判定是否强制退市：退市时名称含 ST/*ST/PT，或 namechange 有退市整理期。"""
        b = self.b
        st_k = int(b["st_kind"][ex, j]) if ex < b["T"] else 0
        return st_k > 0

    def _last_close_before(self, j, ex):
        """退市日 ex 前最后可得收盘价（用于合并/私有化对价近似）。
        REVIEW_092 §3.4（fix_delist_lookback）：旧版只回看 14 天——长期停牌后
        被吸收合并的股票会误记归零；修正=回看直到找到（窗口内最近有价之日）。"""
        b = self.b
        lo = 0 if self.cfg.fix_delist_lookback else max(ex - 15, 0)
        for t in range(ex - 1, lo - 1, -1):
            px = b["raw_close"][t, j]
            if np.isfinite(px) and px > 0:
                return float(px)
        return None

    def _sell_one(self, p, ex):
        """在执行日 ex（开盘）卖出一只；不可交易返回 None（顺延）。
        退市处理（REVIEW_065 二.2）：强制退市（有退市整理期或 ST/*ST 名）→ 0 计价；
        合并/私有化（无整理期且非 ST 名）→ 用最后可得收盘价近似对价。
        REVIEW_092 §3.1 卖侧（fix_sell_defer）：顺延条件从"一字跌停"放宽为
        "开盘≤跌停价"（与生产一致——开盘跌停可能卖不掉，等一字才顺延偏乐观）。"""
        b, cfg = self.b, self.cfg
        j = p["j"]
        if cfg.delist_zero and b["delist"][ex, j]:
            if self._is_forced_delist(j, ex):
                gross, fee, kind = 0.0, 0.0, "delist_zero"
            else:
                # 合并/私有化：用退市前最后可得收盘价（近似对价，保守）
                last_px = self._last_close_before(j, ex)
                if last_px and last_px > 0:
                    gross = p["shares"] * last_px
                    fee = 0.0
                    kind = "delist_ma"
                else:
                    gross, fee, kind = 0.0, 0.0, "delist_zero"
            if kind == "delist_zero":
                self.stats["delist_zero"] += 1
            else:
                self.stats["delist_ma"] = self.stats.get("delist_ma", 0) + 1
        else:
            defer_dn = (b["open_le_dn"][ex, j] if cfg.fix_sell_defer
                        else b["one_word_dn"][ex, j])
            if (not b["traded"][ex, j]) or defer_dn:
                self.stats["deferred"] += 1
                return None
            px = self._px_open(ex, j)
            if not np.isfinite(px):
                return None
            stamp, trans = self._fees(b["dates"][ex], "sell")
            gross = p["shares"] * px
            fee = max(gross * FEE, COMM_MIN) + gross * stamp + gross * trans + gross * cfg.slip
            kind = "sell"
        self.executions.append(dict(code=str(b["codes"][j]), side="SELL",
                                    execution_date=str(b["dates"][ex]),
                                    shares=int(p["shares"]), price=float(gross / p["shares"]),
                                    amount=float(gross), fee=float(fee), source="Engine2._sell_one",
                                    kind=kind))
        self.cash += gross - fee
        ret = (gross - fee - p["cost"]) / max(p["cost"], 1e-9)
        self.stats["max_loss"] = min(self.stats["max_loss"], ret)
        self.trades.append(dict(code=b["codes"][j], buy_t=p["buy_t"], sell_t=ex,
                                shares=p["shares"], kind=kind, ret=ret))
        return True

    def fill_day(self, targets, dec, K=None):
        """dec=决策日；执行日 = dec+1 开盘：先全卖（含顺延），后买入。
        REVIEW_073 二：targets 可能是候补名单（默认 2K 名）。
        在此阶段检查 t+1 涨停（开盘≥涨停→跳过）、停牌、退市，
        按排名顺序递补，最多买 K 只。K=None 时 targets 就是最终名单（legacy 口径）。
        REVIEW_092 §3.1 买侧（fix_limit_open）：旧口径只跳"一字"（开=高=低=涨停，
        用了当日高低——含未来信息且回测比生产乐观）；修正=开盘≥涨停价即跳过
        （与生产 at_limit_up 一致）。§3.3：去掉旧版 len>K 才筛选的条件
        （候补不足 K 时整段跳过检查是漏洞；实测本参数下未触发，行为无变化）。"""
        b, cfg = self.b, self.cfg
        ex = dec + 1
        for p in list(self.positions):              # 换仓：全卖
            if self._sell_one(p, ex) is None:
                p["defer"] = True
                if cfg.fix_sell_defer:
                    p["defer_from"] = ex + 1        # §3.5：次日再试（run 循环执行）
            else:
                self.positions.remove(p)
        if not cfg.fix_sell_defer:
            # 旧口径：同日再试一次顺延仓（§3.5 指出 or True 使其必试；
            # 修正口径下顺延仓由 run() 的每日重试处理，不再同日双试）
            for p in list(self.positions):
                if p.pop("defer", None) or True:
                    if self._sell_one(p, ex) is None:
                        p["defer"] = True
                    else:
                        self.positions.remove(p)

        # 筛选候补：开盘≥涨停价 → 跳过；停牌 → 跳过；退市 → 跳过（§3.3 无 len>K 条件）
        if K is not None:
            eligible = []
            for j in targets:
                if not b["traded"][ex, j]:
                    continue                          # t+1 停牌（09:15 可知）
                if b["delist"][ex, j]:
                    continue                          # t+1 退市
                # 涨停判定：修正口径=开盘≥涨停（09:25 可知，与生产一致）；
                # 旧口径=一字（开=高=低=涨停，含当日高低未来信息）
                if cfg.fix_limit_open:
                    if b["limit_up_open"][ex, j]:
                        continue
                else:
                    if b["one_word_up"][ex, j]:
                        continue
                eligible.append(j)
                if len(eligible) >= K:
                    break
            targets = eligible

        per = self.cash / max(len(targets), 1)
        for j in targets:
            px = self._px_open(ex, j)
            if not np.isfinite(px):
                continue
            lot = min_lot(int(b["board"][j])) if cfg.use_lot else 1
            shares = int(per / (px * (1 + FEE + cfg.slip))) // lot * lot
            if cfg.capacity_pct > 0:
                prev_amt = b["amount"][dec, j]      # 前一日成交额（A3）
                if np.isfinite(prev_amt):
                    shares = min(shares, int(prev_amt * cfg.capacity_pct / px) // lot * lot)
            if shares < lot:
                continue
            _, trans = self._fees(b["dates"][ex], "buy")
            cost = shares * px
            fee = max(cost * FEE, COMM_MIN) + cost * trans + cost * cfg.slip
            if cost + fee > self.cash:
                shares -= lot
                if shares < lot:
                    continue
                cost = shares * px
                fee = max(cost * FEE, COMM_MIN) + cost * trans + cost * cfg.slip
                if cost + fee > self.cash:
                    continue
            self.executions.append(dict(code=str(b["codes"][j]), side="BUY",
                                        execution_date=str(b["dates"][ex]),
                                        shares=int(shares), price=float(px), amount=float(cost),
                                        fee=float(fee), source="Engine2.fill_day", kind="buy"))
            self.cash -= cost + fee
            self.positions.append(dict(j=j, shares=shares, px_in=px, cost=cost + fee,
                                       buy_t=dec))

    def _dividends_at(self, t):
        """除权日公司行为：现金分红 + 送股/转增（股数按 (bo+co)/10 增加）。
        REVIEW_067 三：raw 计价必须完整处理送转，否则 10 送 10 除权后凭空亏一半。"""
        if not self.cfg.dividends:
            return
        for j, k, cash, bo, co in self.b["dividends"]:
            if k != t:
                continue
            for p in self.positions:
                if p["j"] == j:
                    if cash > 0:                           # 现金分红（税前）
                        amt = p["shares"] * cash
                        self.cash += amt
                        self.div_cash_total += amt
                    if bo > 0 or co > 0:                   # 送股/转增
                        old_sh = p["shares"]
                        p["shares"] = int(old_sh * (1 + bo + co))  # 每股比例（REVIEW_069 更正：不除10）
                        self.stats["stock_div_events"] = \
                            self.stats.get("stock_div_events", 0) + 1

    def _close_delisted(self, t):
        """持有中退市：当日按 0 计价平仓（delist_zero）。"""
        if not self.cfg.delist_zero:
            return
        for p in list(self.positions):
            if self.b["delist"][t, p["j"]]:
                self._sell_one(p, t)
                if p in self.positions:
                    self.positions.remove(p)

    def nav_at(self, t):
        """REVIEW_092 §3.2（fix_susp_mark）：停牌持仓旧版按买入价计价（净值/回撤/
        夏普失真）；修正=按最近一个有收盘价的日子计价。"""
        b = self.b
        mv = 0.0
        for p in self.positions:
            if self.cfg.delist_zero and b["delist"][t, p["j"]]:
                px = 0.0
            else:
                px = self._px_close(t, p["j"])
                if not np.isfinite(px):
                    if self.cfg.fix_susp_mark:
                        px = self._last_px_or_buy(p["j"], t)
                    else:
                        px = p["px_in"]
            mv += p["shares"] * px
        return self.cash + mv

    def _last_px_or_buy(self, j, t):
        """最近有收盘价之日的价（窗口内找不到再退回买入价）。"""
        b = self.b
        for k in range(t, -1, -1):
            px = b["raw_close"][k, j] if self.cfg.price_mode == "raw" \
                else b["chfq"][k, j]
            if np.isfinite(px) and px > 0:
                return float(px)
        for p in self.positions:
            if p["j"] == j:
                return p["px_in"]
        return 0.0

    def run(self, score, H, K, pool, start_offset=0):
        """全起点单跑。决策日 R={start_offset, +H,...}（收盘后 plan），
        执行日 = 决策日+1 开盘（fill 在执行日的迭代中记账，绝不预记未来成交）。
        sell_on_decision=True 时：卖在决策日 t 开盘、买在 t+1 开盘（旧引擎口径）。"""
        b = self.b
        T = b["T"]
        self.reset()
        self._plans = {}
        nav = np.full(T, np.nan)
        reb = set(range(start_offset, T - 1, H))
        for t in range(T):
            self._dividends_at(t)
            self._close_delisted(t)
            # REVIEW_092 §3.5（fix_sell_defer）：顺延仓**次日再试**（旧口径要等
            # 下一个换仓日=30 天后，且 docstring 与行为不符）。只在执行日之后
            # 有顺延仓时才动——与旧口径（全关）行为完全一致。
            if self.cfg.fix_sell_defer:
                for p in list(self.positions):
                    if p.get("defer") and t >= p.get("defer_from", 0):
                        if self._sell_one(p, t) is not None:
                            self.positions.remove(p)
            if self.cfg.sell_on_decision and t in reb:
                # 旧引擎口径：卖在决策日 t 开盘，买在 t+1 开盘
                for p in list(self.positions):
                    if self._sell_one(p, t) is None:
                        p["defer"] = True
                    else:
                        self.positions.remove(p)
                for p in list(self.positions):
                    if p.pop("defer", None):
                        if self._sell_one(p, t) is None:
                            p["defer"] = True
                        else:
                            self.positions.remove(p)
                self._plans[t] = self.plan_day(score, t, K, pool)
            elif (t - 1) in reb and not self.cfg.sell_on_decision:
                # 默认口径：卖买均在 t+1 开盘
                # REVIEW_073 二：候补名单模式传 K 给 fill_day 筛选；legacy 不传
                if self.cfg.legacy_t1_filter:
                    self.fill_day(self._plans.get(t - 1, []), t - 1)
                else:
                    self.fill_day(self._plans.get(t - 1, []), t - 1, K=K)
            if t in reb and not self.cfg.sell_on_decision:
                self._plans[t] = self.plan_day(score, t, K, pool)
            # sell_on_decision 模式：买入在 t+1 执行
            if self.cfg.sell_on_decision and (t - 1) in reb and t < T:
                targets = self._plans.get(t - 1, [])
                per = self.cash / max(len(targets), 1)
                for j in targets:
                    self._buy_one(j, t - 1, per)
            nav[t] = self.nav_at(t)
        r = nav / np.roll(nav, 1) - 1
        r[0] = nav[0] / self.cfg.capital - 1
        return r, nav, self.trades

    def _buy_one(self, j, dec, per):
        """买入一只（执行日 = dec+1 开盘）。"""
        b, cfg = self.b, self.cfg
        ex = dec + 1
        if ex >= b["T"]:
            return
        px = self._px_open(ex, j)
        if not np.isfinite(px):
            return
        lot = min_lot(int(b["board"][j])) if cfg.use_lot else 1
        shares = int(per / (px * (1 + FEE + cfg.slip))) // lot * lot
        if cfg.capacity_pct > 0:
            prev_amt = b["amount"][dec, j]
            if np.isfinite(prev_amt):
                shares = min(shares, int(prev_amt * cfg.capacity_pct / px) // lot * lot)
        if shares < lot:
            return
        _, trans = self._fees(b["dates"][ex], "buy")
        cost = shares * px
        fee = max(cost * FEE, COMM_MIN) + cost * trans + cost * cfg.slip
        if cost + fee > self.cash:
            shares -= lot
            if shares < lot:
                return
            cost = shares * px
            fee = max(cost * FEE, COMM_MIN) + cost * trans + cost * cfg.slip
            if cost + fee > self.cash:
                return
        self.cash -= cost + fee
        self.positions.append(dict(j=j, shares=shares, px_in=px, cost=cost + fee,
                                   buy_t=dec))
        self.trades.append(dict(code=b["codes"][j], buy_t=dec, sell_t=-1,
                                shares=shares, kind="buy", ret=0.0))
