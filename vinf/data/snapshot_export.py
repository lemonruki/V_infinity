# -*- coding: utf-8 -*-
"""D1a：设计期研究快照的导出（Zcode 在本机运行；入口 scripts/export_research_snapshot.py）。

快照只含设计期（20200102..20231229）的数据，供云端会话做设计期研究；2024 年以后的检验仍然只在本机做。

v2（SO-20261012-02 第一阶段；D-SO2-1 裁定 2019 年不解封）：daily 另导出 pre_close、vol（手）、amount（千元），
新增 adj_factor 表（后复权因子）；**价格网格仍从 20200102 开始，没有预热段**（WARMUP_START = START）。
预热段的机制保留、以后可能用到（D-SO2-1）：WARMUP_START 早于 START 时，base_grids、trade_cal、dividends、raw/daily、
raw/adj_factor 从 WARMUP_START 起导出，只作特征输入，读取经 protocol.guard_range（unseal=True，study = family，
purpose = WARMUP_PURPOSE），须先在 unseal_registry 登记；标签、IC 与一切统计只用决策日 ≥ DECISION_START，
由 vinf/alpha/evaluate.DECISION_FLOOR 守卫。股票范围按决策窗口 [20200102, 20231229] 内有过成交判定（与 v1 相同）。

内容（全部 parquet，zstd 压缩，单个文件 ≤ 90MB，超过就分片）：
- base_grids：load_base + augment_base 产出的 T×N 网格，长表（trade_date, ts_code, 各网格列），从预热段起点开始；
- dividends：除权事件（ts_code, ex_date, cash, bo, co）；
- codes：股票范围（窗口内有过成交的主板股票，含已退市），ts_code + board；
- trade_cal：交易日历（只到 20231229）；
- raw/<表名>：PITGrids 读的原始表，按 TABLE_SPECS 的日期规则过滤，只保留 PITGrids 用到的列；
- MANIFEST.json：每个文件的 sha256、行数、字节数、各日期列的最小值和最大值，导出代码的 commit，
  以及 dropped_rows（按表登记的剔除规则各剔除了多少行）。

剔除规则（DROP_RULES，用户 2026-10-12 裁定）：在查询阶段按表显式登记（表名、条件、理由）：top10_holders、forecast、
stk_holdernumber 剔除期间标签 end_date > 20231231 的行；pledge_stat（没有公告日，end_date 作为观测日期）剔除
end_date > 20231229 的行。剔除和保留的行数记进 MANIFEST.dropped_rows。没有登记规则的表出现越线日期，导出整体失败。

--check-only（check_only / format_check）：只连本机库，按同样的读取、过滤、剔除和校验规则扫描所有表、所有日期列，
输出各列最大值、越线行数（剔除前 / 剔除后）、剔除行数和 validate_frame 会报的错，不写任何文件。

内存（Zcode 本机可用约 8GB）：原始表用游标按 CHUNK_ROWS 行一批读取、分片写出，base_grids 按 BASE_BLOCK_DAYS 个
交易日一批展开，都不把整张表读进内存；写完的复核也是逐个分片读。

封存硬约束（validate_frame / validate_dir；任何一条不满足就整体失败，临时目录整个删除，不留半成品）：
1. 日期列分两类（DATE_KINDS 按表显式登记，没登记的按观测日期从严）：观测日期（ann_date、f_ann_date、trade_date、
   cal_date、float_date、in_date 等，以及没有公告日的 pledge_stat.end_date）的最大值 ≤ 20231229；期间标签
   （报告期 end_date）≤ 20231231（不涉及 2024 年的任何期间；用户 2026-10-12 裁定）；
2. 财报类表：每行的实际公告日（f_ann_date 非空时用它，否则 ann_date）≥ 20170101；ann_date 早于 20170101 的行，
   f_ann_date 必须非空且 ≥ 20170101（D-D1-10，与取数 SQL 同一口径）；ann_date、f_ann_date 都 ≤ 20231229
   （2024 年才公告的 2023 年年报不能进）。这类行的条数、f_ann_date 与 end_date 范围记进 MANIFEST.fin_early_ann；
3. 不导出任何“窗口之后才知道”的静态字段：delist_date、dl_map、list_status、is_new、name（当前名称）等列一律禁止；
   不导出 namechange、stock_basic 这类表；行业成分在窗口之后才退出的，out_date 置空（截至 20231229 的状态）；
   退市只以截至 20231229 的状态网格（base_grids.delist）导出；
4. 读取一律经过 S10 守卫，family = research_snapshot（load_base 带 family；原始表逐表过 pit_grids.s10_guard）。
窗口前的读取只有三类，都沿用已裁定的例外：财报类表最早到 20170101（C3c 裁定）；top10_holders 为判断“是否首次公告”
往前看 3 年，**只导出键和日期列，数值列置空**（C3a 裁定 3：窗口前只读日期，不读数值）；daily_basic 的 float_share
（D-R1b-8：窗口前公告、解禁日在窗口内的限售解禁，只导出公告日之前最近一个交易日的那一行，最早到 20170101，
**其他数值列置空**）。

可复现（D-D1-6 裁定）：工作区有未提交改动、或取不到 commit 时拒绝导出（清单里的 commit 必须能还原导出代码）。
"""
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

START, END = "20200102", "20231229"
WARMUP_START = START                            # 价格类数据的预热段起点；D-SO2-1：2019 年不解封，不设预热段（= START）
DECISION_START = START                          # 决策日下限：标签、IC 与一切统计只用决策日 ≥ 这一天
WARMUP_PURPOSE = "pit_history"                  # 预热段读取在 unseal_registry 里的 purpose（与 s10_guard 一致）
WARMUP_FRAMES = ("base_grids", "trade_cal", "dividends", "daily", "adj_factor")   # 允许有预热段行的表
FORMAT_VERSION = 2                              # 默认导出 v2（与已发布的快照相同）；export(version=3) / --format 3 导出 v3
FORMATS = (2, 3)
# v3（SO-20261018-01 补充 10-18 02:55）：为复现 ZSCAN 的排名口径（全 A 股、不含北交所），另导出创业板、科创板的行情网格，
# **只用于横截面排名，不进交易股票池**。board 编码同 engine2.augment_base：0 = 科创板（68）、1 = 创业板（30）、2 = 主板。
MAIN_BOARD = 2
RANK_ONLY_BOARDS = (0, 1)
# 只用于排名的股票只导出这几张原始表的这些列（Zcode SNAPSHOT_V3_CHECKLIST.md 第一节）；其余列置空，其余原始表不导出
RANK_ONLY_TABLES = {
    "daily": ("ts_code", "trade_date", "open", "close", "high", "low", "pre_close", "vol", "amount"),
    "daily_basic": ("ts_code", "trade_date", "turnover_rate", "volume_ratio", "total_mv", "circ_mv"),
    "stk_limit": ("ts_code", "trade_date", "up_limit", "down_limit"),
    "adj_factor": ("ts_code", "trade_date", "adj_factor"),
}
# v3 新增的表（E20、E26）：列名以 Zcode 从本机库确认的为准（SNAPSHOT_V3_CHECKLIST.md 第二节），写在这个 JSON 里；
# 还是占位（columns 为空）时 v3 导出拒绝执行，除非显式 skip_extra_tables=True（MANIFEST 记下跳过了哪些表）
V3_TABLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshot_v3_tables.json")
V3_RULES = ("fin", "ann", "trade")
FIN_FLOOR = "20170101"
PRE_KEYS_FROM = "20170102"                      # top10 窗口前 3 年（只导出键和日期）
FAMILY = "research_snapshot"
MAX_FILE_BYTES = 90 * 1024 * 1024
PILOT_BYTES = 50 * 1024 * 1024
COMPRESSION = "zstd"

FORBIDDEN_COLUMNS = {"delist_date", "dl_map", "list_status", "is_new", "name", "list_date",
                     "delist_src", "fullname", "enname"}
FORBIDDEN_TABLES = {"namechange", "stock_basic", "stock_basic_L", "stock_basic_D", "stock_basic_P"}
FIN_TABLES = ("income", "balancesheet", "cashflow", "fina_indicator")

# base 里的网格（load_base + augment_base）；dl_map 是未来静态字段，dividends / codes / board 另存
GRID_FLOAT = ("ohfq", "chfq", "dn_h", "raw_open", "raw_close", "amount", "total_mv")
GRID_BOOL = ("one_word_up", "one_word_dn", "close_lu", "close_ld", "traded", "delist", "st", "s_prefix",
             "limit_up_open", "open_le_dn")
GRID_UINT8 = ("st_kind",)
BASE_NOT_EXPORTED = {"dl_map"}

# 原始表：(列, 规则)。规则：
#   trade：trade_date ∈ [START, END]
#   trade_warmup：trade_date ∈ [WARMUP_START, END]（v2 预热段；读取另过封存段守卫）
#   ann：  ann_date ∈ [START, END]；pre_keys=True 时另导出 [PRE_KEYS_FROM, START) 的键和日期（数值置空）
#   fin：  COALESCE(f_ann_date, ann_date) ∈ [FIN_FLOOR, END] 且 ann_date ≤ END 且 f_ann_date ≤ END
#   其余见 _select
TABLE_SPECS = {
    "daily": (("ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"),
              "trade_warmup"),
    "adj_factor": (("ts_code", "trade_date", "adj_factor"), "trade_warmup"),
    "stk_limit": (("ts_code", "trade_date", "up_limit", "down_limit"), "trade"),
    "daily_basic": (("ts_code", "trade_date", "turnover_rate", "volume_ratio", "pe_ttm", "pb", "circ_mv",
                     "total_mv", "float_share"), "trade"),
    "moneyflow": (("ts_code", "trade_date", "buy_sm_amount", "sell_sm_amount", "buy_md_amount",
                   "sell_md_amount", "buy_lg_amount", "sell_lg_amount", "buy_elg_amount",
                   "sell_elg_amount", "net_mf_amount"), "trade"),
    "margin_detail": (("ts_code", "trade_date", "rzye", "rzmre"), "trade"),
    "limit_list_d": (("ts_code", "trade_date", "limit", "fd_amount"), "trade"),
    "top_inst": (("ts_code", "trade_date", "exalter", "buy", "sell", "net_buy"), "trade"),
    "block_trade": (("ts_code", "trade_date", "price", "amount"), "trade"),
    "cyq_perf": (("ts_code", "trade_date", "winner_rate", "weight_avg", "cost_15pct", "cost_50pct",
                  "cost_85pct"), "trade"),
    "top10_holders": (("ts_code", "ann_date", "end_date", "hold_ratio"), "ann_pre_keys"),
    "forecast": (("ts_code", "ann_date", "end_date", "type", "p_change_min", "p_change_max"), "ann"),
    "express": (("ts_code", "ann_date", "end_date", "yoy_net_profit"), "ann"),
    "stk_holdertrade": (("ts_code", "ann_date", "holder_type", "in_de", "change_ratio"), "ann"),
    "repurchase": (("ts_code", "ann_date", "proc", "amount", "vol", "high_limit"), "ann"),
    "stk_holdernumber": (("ts_code", "ann_date", "end_date", "holder_num"), "ann"),
    "income": (("ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "n_income_attr_p",
                "revenue"), "fin"),
    "index_member_all": (("ts_code", "l1_code", "in_date", "out_date"), "sw"),
    "share_float": (("ts_code", "ann_date", "float_date", "float_share"), "float"),
    "pledge_stat": (("ts_code", "end_date", "pledge_ratio"), "end"),
    "stk_surv": (("ts_code", "surv_date", "rece_org"), "surv"),
}
KEY_COLS = {"ts_code", "ann_date", "end_date", "trade_date", "f_ann_date", "in_date", "out_date",
            "float_date", "surv_date", "report_type"}

CHUNK_ROWS = 500_000                 # 原始表每批读取的行数，也是每个分片文件的最大行数（控制内存峰值）
BASE_BLOCK_DAYS = 60                 # base_grids 每批的交易日数

# ---------------- 日期列的两类上限（用户 2026-10-12 裁定） ----------------
# 观测日期（公告日、交易日、日历日、解禁日、调入调出日等：那一天才知道的信息）≤ END（20231229）；
# 期间标签（报告期 end_date 等：说的是哪个期间，不是哪天知道的）≤ PERIOD_END（20231231，不涉及 2024 年的任何期间）。
# 按表显式列出每个日期列属于哪一类；没有列出的日期列一律按观测日期处理（从严）。
PERIOD_END = "20231231"
OBS, PERIOD = "observation", "period"
DATE_KINDS = {
    "base_grids": {"trade_date": OBS},
    "trade_cal": {"cal_date": OBS},
    "dividends": {"ex_date": OBS},
    "daily": {"trade_date": OBS}, "adj_factor": {"trade_date": OBS}, "stk_limit": {"trade_date": OBS}, "daily_basic": {"trade_date": OBS},
    "moneyflow": {"trade_date": OBS}, "margin_detail": {"trade_date": OBS}, "limit_list_d": {"trade_date": OBS},
    "top_inst": {"trade_date": OBS}, "block_trade": {"trade_date": OBS}, "cyq_perf": {"trade_date": OBS},
    "top10_holders": {"ann_date": OBS, "end_date": PERIOD},
    "forecast": {"ann_date": OBS, "end_date": PERIOD},
    "express": {"ann_date": OBS, "end_date": PERIOD},
    "stk_holdertrade": {"ann_date": OBS},
    "repurchase": {"ann_date": OBS},
    "stk_holdernumber": {"ann_date": OBS, "end_date": PERIOD},
    "income": {"ann_date": OBS, "f_ann_date": OBS, "end_date": PERIOD},
    "index_member_all": {"in_date": OBS, "out_date": OBS},
    "share_float": {"ann_date": OBS, "float_date": OBS},
    "pledge_stat": {"end_date": OBS},          # 没有公告日：以 end_date 作为观测日期
    "stk_surv": {"surv_date": OBS},
}
# v3 新增的表（E20、E26）的日期列，单独登记（v2 的登记表不变）
V3_DATE_KINDS = {
    "balancesheet": {"ann_date": OBS, "f_ann_date": OBS, "end_date": PERIOD},
    "cashflow": {"ann_date": OBS, "f_ann_date": OBS, "end_date": PERIOD},
    "fina_indicator": {"ann_date": OBS, "end_date": PERIOD},
    "index_weight": {"trade_date": OBS},
}


def date_kind(table, col):
    """日期列的类别：显式登记的按登记；没有登记的按观测日期（从严）。"""
    name = table.split("/")[-1]
    return DATE_KINDS.get(name, V3_DATE_KINDS.get(name, {})).get(col, OBS)


def date_limit(table, col):
    return PERIOD_END if date_kind(table, col) == PERIOD else END


# 按表登记的剔除规则（查询阶段执行；validate_frame 不放宽）。没有登记的表出现越线日期，导出整体失败。
# 每条：rule 规则名、column 列、above 剔除该列（非空且）大于此值的行、condition 条件、reason 理由。
# 剔除的行数和保留的行数逐表记进 MANIFEST.dropped_rows。
_PERIOD_REASON = ("期间标签（报告期）在 2024 年的行：设计期内不存在这个期间，导出只到期间标签 20231231"
                  "（用户 2026-10-12 裁定）。validate_frame 不放宽，没有登记规则的表出现越线日期仍整体失败")
DROP_RULES = {
    "top10_holders": {
        "rule": "period_after_2023", "column": "end_date", "above": PERIOD_END,
        "condition": f"end_date > {PERIOD_END}",
        "reason": _PERIOD_REASON + "。本机实测 002439.SZ 于 20231228 公告、end_date=20240104 的 20 行（报告期晚于公告日，"
                                   "属数据源异常）",
    },
    "forecast": {
        "rule": "period_after_2023", "column": "end_date", "above": PERIOD_END,
        "condition": f"end_date > {PERIOD_END}",
        "reason": _PERIOD_REASON + "。本机实测 65 行（2023 年内公告 2024 年一季报等的预告，end_date 最大 20240331）",
    },
    "stk_holdernumber": {
        "rule": "period_after_2023", "column": "end_date", "above": PERIOD_END,
        "condition": f"end_date > {PERIOD_END}",
        "reason": _PERIOD_REASON + "。本机实测 4 行",
    },
    "pledge_stat": {
        "rule": "observation_after_seal", "column": "end_date", "above": END,
        "condition": f"end_date > {END}",
        "reason": "pledge_stat 没有公告日，以 end_date 作为观测日期，只保留 ≤ 20231229 的行（用户 2026-10-12 裁定）；"
                  "保留的行数写进 MANIFEST，行数过少时 E7 的质押过滤项标为“设计期数据不可用”",
    },
}


class SnapshotError(RuntimeError):
    """违反封存硬约束：整次导出失败。"""


# ---------------- 守卫与校验 ----------------

def is_date_col(c):
    return c == "date" or c.endswith("_date") or c in ("cal_date",)


def _dates(s):
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    bad = v[~v.str.fullmatch(r"\d{8}")]
    if len(bad):
        raise SnapshotError(f"日期列含非 YYYYMMDD 的值：{sorted(set(bad))[:3]}")
    return v


ALL_COLS = "*"
PRE_ALLOWED = {                                    # 窗口前允许的行：表 → (日期列, 最早日期, 可以有值的非键列)
    "top10_holders": ("ann_date", PRE_KEYS_FROM, ()),
    "daily_basic": ("trade_date", FIN_FLOOR, ("float_share",)),
    # v2 预热段：价格类数据从 WARMUP_START 起全部列都有值（只作特征输入，统计由 evaluate.DECISION_FLOOR 守卫）
    "daily": ("trade_date", "WARMUP", ALL_COLS),            # "WARMUP"：运行时取 WARMUP_START（= START 时等于没有窗口前的行）
    "adj_factor": ("trade_date", "WARMUP", ALL_COLS),
    "base_grids": ("trade_date", "WARMUP", ALL_COLS),
}


def validate_frame(table, df, universe=None):
    """单个表的封存检查；返回 {日期列: [min, max]}。"""
    if table in FORBIDDEN_TABLES or table.split("/")[-1] in FORBIDDEN_TABLES:
        raise SnapshotError(f"禁止导出表 {table}（含窗口之后的改名、退市等静态信息）")
    bad_cols = sorted(set(df.columns) & FORBIDDEN_COLUMNS)
    if bad_cols:
        raise SnapshotError(f"{table} 含禁止导出的未来静态字段 {bad_cols}")
    ranges = {}
    name = table.split("/")[-1]
    for c in df.columns:
        if not is_date_col(c):
            continue
        v = _dates(df[c])
        if len(v):
            lo, hi = v.min(), v.max()
            if name in WARMUP_FRAMES and lo < WARMUP_START:
                raise SnapshotError(f"{table}.{c} 最小值 {lo} 早于预热段起点 {WARMUP_START}")
            lim = date_limit(table, c)
            if hi > lim:
                kind = "期间标签" if lim == PERIOD_END else "观测日期"
                raise SnapshotError(f"{table}.{c} 最大值 {hi} 晚于封存线（{kind}上限 {lim}）")
            ranges[c] = [lo, hi]
    if name in FIN_TABLES and len(df):
        # 下限按每行的实际公告日（f_ann_date 非空时用它，否则 ann_date）检查，与取数 SQL 的规则一致（D-D1-10）；
        # ann_date 早于 FIN_FLOOR 的行，f_ann_date 必须非空且 ≥ FIN_FLOOR。上限（两列都 ≤ END）照上面的逐列检查。
        a = df["ann_date"].astype("string").fillna("").str.strip() if "ann_date" in df.columns \
            else pd.Series("", index=df.index, dtype="string")
        f = df["f_ann_date"].astype("string").fillna("").str.strip() if "f_ann_date" in df.columns \
            else pd.Series("", index=df.index, dtype="string")
        actual = f.where(f != "", a)
        bad = (actual != "") & (actual < FIN_FLOOR)
        if bad.any():
            raise SnapshotError(f"{table} 有 {int(bad.sum())} 行的实际公告日（f_ann_date 优先，否则 ann_date）早于 "
                                f"{FIN_FLOOR}，最早 {actual[bad].min()}")
        early = (a != "") & (a < FIN_FLOOR)
        if early.any() and ((f[early] == "") | (f[early] < FIN_FLOOR)).any():
            raise SnapshotError(f"{table} 有 ann_date 早于 {FIN_FLOOR} 的行，其 f_ann_date 为空或也早于 {FIN_FLOOR}")
    elif name in TABLE_SPECS or name == "index_weight" or table == "base_grids":     # index_weight：v3 新增
        # 窗口前的行：只有 PRE_ALLOWED 里的表允许（top10_holders 只能有键和日期列、不早于 PRE_KEYS_FROM；
        # daily_basic 只能有 float_share、不早于 FIN_FLOOR）；share_float 的公告日可以早于窗口
        # （解禁安排，D-R1b-7），按 float_date 选行
        checks = ("trade_date",) if name == "share_float" else ("trade_date", "ann_date")
        for c in checks:
            if c not in df.columns:
                continue
            d = df[c].astype("string").fillna("").str.strip()
            pre = (d != "") & (d < START)
            if not pre.any():
                continue
            rule = PRE_ALLOWED.get(name)
            num = [] if rule is not None and rule[2] == ALL_COLS else \
                [x for x in df.columns if x not in KEY_COLS and (rule is None or x not in rule[2])]
            floor = None if rule is None else (WARMUP_START if rule[1] == "WARMUP" else rule[1])
            if rule is None or rule[0] != c or df.loc[pre, num].notna().any().any() \
                    or (d[pre] < floor).any():
                raise SnapshotError(f"{table}.{c} 有早于窗口 {START} 的行（只有 top10_holders 允许键和日期列、"
                                    f"不早于 {PRE_KEYS_FROM}；daily_basic 只允许 float_share、不早于 {FIN_FLOOR}；"
                                    f"daily、adj_factor、base_grids 的预热段不早于 {WARMUP_START}）")
    if universe is not None and "ts_code" in df.columns:
        out = set(df["ts_code"].astype(str).str[:6]) - set(universe)
        if out:
            raise SnapshotError(f"{table} 含股票范围以外的代码 {sorted(out)[:3]}")
    return ranges


# ---------------- 读取 ----------------

def _guard(family, warmup=False):
    """family 必填；窗口在设计期内。warmup=True：另读预热段 [WARMUP_START, START)，落在 2016–2019 封存段里，
    经 guard_range(unseal=True, study=family, purpose=WARMUP_PURPOSE) 查 unseal_registry（不改守卫）。"""
    from vinf.data.pit_grids import s10_guard
    s10_guard(family, START, END, history_start=WARMUP_START if warmup else None)


def _columns(con, table):
    return [r[1] for r in con.execute(f"PRAGMA table_info([{table}])")]


def _queries(con, table, cols, rule):
    """按规则生成这张表的查询列表 [(sql, params, 后处理)]（只读需要的列）。缺表返回 None；缺列直接报错。"""
    have = _columns(con, table)
    if not have:
        return None
    use = [c for c in cols if c in have]
    if table in FIN_TABLES and "f_ann_date" not in have:
        use = [c for c in use if c != "f_ann_date"]
    miss = [c for c in cols if c not in have and not (c == "f_ann_date" and table in FIN_TABLES)]
    if miss:
        raise KeyError(f"{table} 缺少列 {miss}")
    sel = ", ".join(f"[{c}]" for c in use)

    def q(where, params, post=None):
        return (f"SELECT {sel} FROM [{table}] WHERE {where}", tuple(params), post)
    if rule == "trade":
        return use, [q("trade_date>=? AND trade_date<=?", (START, END))]
    if rule == "trade_warmup":
        return use, [q("trade_date>=? AND trade_date<=?", (WARMUP_START, END))]
    if rule in ("ann", "ann_pre_keys"):
        out = []
        if rule == "ann_pre_keys":
            keys = [c for c in use if c in KEY_COLS]

            def fill(df):                        # 窗口前只导出键和日期，数值列置空
                for c in use:
                    if c not in keys:
                        df[c] = None
                return df[use]
            out.append((f"SELECT DISTINCT {', '.join(f'[{c}]' for c in keys)} FROM [{table}] "
                        "WHERE ann_date>=? AND ann_date<?", (PRE_KEYS_FROM, START), fill))
        out.append(q("ann_date>=? AND ann_date<=?", (START, END)))
        return use, out
    if rule == "fin":
        has_f = "f_ann_date" in use
        ann = "COALESCE(NULLIF(f_ann_date,''), ann_date)" if has_f else "ann_date"
        extra = " AND (f_ann_date IS NULL OR f_ann_date='' OR f_ann_date<=?)" if has_f else ""
        params = (FIN_FLOOR, END, END) + ((END,) if has_f else ())
        return use, [q(f"{ann}>=? AND {ann}<=? AND ann_date<=?{extra}", params)]
    if rule == "sw":
        def cut_out(df):                         # 窗口之后才退出 → 截至 END 仍在册
            out = df["out_date"].astype("string").fillna("").str.strip()
            df["out_date"] = out.where((out != "") & (out <= END), None).astype(object)
            return df
        return use, [q("in_date<=?", (END,), cut_out)]
    if rule == "float":
        lo = (pd.Timestamp(START) - pd.Timedelta(days=7)).strftime("%Y%m%d")
        return use, [q("float_date>=? AND float_date<=? AND ann_date<=?", (lo, END, END))]
    if rule == "end":                      # 上限由登记的剔除规则执行并计数（pledge_stat）
        return use, [q("CAST(end_date AS TEXT)>=?", (START,))]
    if rule == "surv":
        return use, [q("surv_date>=? AND surv_date<=?", (START, END))]
    raise ValueError(rule)


def iter_select(con, table, cols, rule, family, chunk_rows=CHUNK_ROWS):
    """按规则分批读一张原始表：每批最多 chunk_rows 行（游标 fetchmany，不把整张表读进内存）。
    返回 (列, 批次迭代器)；缺表返回 None。"""
    _guard(family, warmup=rule == "trade_warmup")
    qs = _queries(con, table, cols, rule)
    if qs is None:
        return None
    use, queries = qs

    def gen():
        for sql, params, post in queries:
            cur = con.execute(sql, params)
            names = [d[0] for d in cur.description]
            try:
                while True:
                    rows = cur.fetchmany(chunk_rows)
                    if not rows:
                        break
                    df = pd.DataFrame.from_records(rows, columns=names)
                    yield post(df) if post else df
            finally:
                cur.close()
    return use, gen()


def _select(con, table, cols, rule, family, chunk_rows=CHUNK_ROWS):
    """整表读（只用于小表和测试；内部仍按批取数）。"""
    r = iter_select(con, table, cols, rule, family, chunk_rows)
    if r is None:
        return None
    use, it = r
    parts = list(it)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use)


def apply_drop_rules(table, df):
    """按表登记的剔除规则（DROP_RULES）。返回 (保留的行, 剔除的行数)；没有登记规则的表原样返回。"""
    rule = DROP_RULES.get(table)
    if rule is None or df.empty or rule["column"] not in df.columns:
        return df, 0
    v = df[rule["column"]].astype("string").fillna("").str.strip()
    drop = ((v != "") & (v > rule["above"])).to_numpy(bool)
    n = int(drop.sum())
    return (df.loc[~drop].reset_index(drop=True) if n else df), n


def float_base_pre(con, family, share_float):
    """D-R1b-8：窗口前公告、解禁日在窗口内的限售解禁，各导出公告日之前最近一个（float_share 有值的）交易日的
    daily_basic 行，只有 ts_code、trade_date、float_share 三列有值，trade_date ∈ [FIN_FLOOR, START)。
    PITGrids.float_events 在快照上取到的分母与本机完全相同（它取的就是公告日之前最近的有值行）。"""
    _guard(family)
    if share_float is None or not len(share_float):
        return pd.DataFrame(columns=["ts_code", "trade_date", "float_share"])
    ann = share_float["ann_date"].astype(str).str.strip()
    need = share_float.loc[(ann < START) & (ann > FIN_FLOOR), ["ts_code"]].assign(ann=ann)
    rows = []
    for code, a in need.drop_duplicates().itertuples(index=False):
        r = con.execute("SELECT ts_code, trade_date, float_share FROM daily_basic WHERE ts_code=? "
                        "AND trade_date>=? AND trade_date<? AND float_share IS NOT NULL AND float_share<>'' "
                        "ORDER BY trade_date DESC LIMIT 1", (code, FIN_FLOOR, a)).fetchone()
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows, columns=["ts_code", "trade_date", "float_share"]).drop_duplicates()


def default_loader(con, family):
    """真实数据：research_engine.load_base（带 family 守卫，截到 END；v2 从预热段起点读，经封存段守卫，
    study = family、purpose = WARMUP_PURPOSE）+ engine2.augment_base。"""
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(root, "scripts"))
    from research_engine import load_base
    from vinf.bt.engine2 import augment_base
    return augment_base(load_base(con, start=WARMUP_START, end=END, family=family,
                                  seal_study=family, seal_purpose=WARMUP_PURPOSE), con)


# ---------------- 组装 ----------------

def universe_mask(base):
    """决策窗口 [START, END] 内有过成交的主板股票（含已退市）；预热段的成交不算（与 v1 的股票范围相同）。"""
    board = np.asarray(base["board"])
    t0 = int(np.searchsorted(np.asarray([str(d) for d in base["dates"]], dtype=object), START))
    return (board == 2) & np.asarray(base["traded"], bool)[t0:].any(axis=0)


def rank_only_mask(base):
    """v3：决策窗口内有过成交的创业板、科创板股票（含已退市）——只用于横截面排名，不进交易股票池。"""
    board = np.asarray(base["board"])
    t0 = int(np.searchsorted(np.asarray([str(d) for d in base["dates"]], dtype=object), START))
    return np.isin(board, RANK_ONLY_BOARDS) & np.asarray(base["traded"], bool)[t0:].any(axis=0)


def load_v3_tables(path=None):
    """v3 新增表的清单 → {表: (列, 规则)}。占位（columns 为空或含“待”）返回 (清单, 占位的表)。规则只能是 V3_RULES。"""
    path = path or V3_TABLES_PATH
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    specs, pending = {}, []
    for t, x in raw.items():
        if t.startswith("_"):
            continue
        cols = x.get("columns")
        if not cols or any("待" in str(c) for c in cols):
            pending.append(t)
            continue
        if x.get("rule") not in V3_RULES:
            raise SnapshotError(f"v3 表 {t} 的规则 {x.get('rule')!r} 不在 {V3_RULES} 里")
        if t in TABLE_SPECS or t in FORBIDDEN_TABLES:
            raise SnapshotError(f"v3 表 {t} 与已有表重名或是禁止导出的表")
        bad = sorted(set(cols) & FORBIDDEN_COLUMNS)
        if bad:
            raise SnapshotError(f"v3 表 {t} 含禁止导出的列 {bad}")
        specs[t] = (tuple(cols), x["rule"])
    return specs, pending


def _suffix(codes):
    return np.array([c + (".SH" if c.startswith(("6", "9")) else ".SZ") for c in codes], dtype=object)


def base_meta(base, rank_only=False):
    """base 的检查与小表（dividends、codes、trade_cal）；返回 (小表, 股票范围, 保留的列号)。
    股票范围始终只是可交易的主板股票；rank_only=True（v3）时保留的列另含只用于排名的创业板、科创板股票，
    codes 表多一列 role（main / rank_only）。"""
    dates = [str(d) for d in base["dates"]]
    if dates and dates[-1] > END:
        raise SnapshotError(f"base 的最后一个交易日 {dates[-1]} 晚于封存线 {END}")
    if dates and dates[0] < WARMUP_START:
        raise SnapshotError(f"base 的第一个交易日 {dates[0]} 早于预热段起点 {WARMUP_START}")
    extra = set(base) - set(GRID_FLOAT) - set(GRID_BOOL) - set(GRID_UINT8) - BASE_NOT_EXPORTED \
        - {"dates", "codes", "T", "N", "dividends", "board"}
    if extra:
        raise SnapshotError(f"base 含未登记的键 {sorted(extra)}（新增网格要先登记导出口径）")
    main = universe_mask(base)
    keep = np.flatnonzero(main | rank_only_mask(base)) if rank_only else np.flatnonzero(main)
    codes = np.asarray(base["codes"]).astype(str)[keep]
    suf = _suffix(codes)
    kpos = {int(j): n for n, j in enumerate(keep)}
    div = [(suf[kpos[j]], dates[t], c, bo, co) for j, t, c, bo, co in base["dividends"] if int(j) in kpos]
    frames = {"dividends": pd.DataFrame(div, columns=["ts_code", "ex_date", "cash", "bo", "co"]),
              "codes": pd.DataFrame({"ts_code": suf, "board": np.asarray(base["board"])[keep].astype(int)}),
              "trade_cal": pd.DataFrame({"cal_date": dates})}
    if rank_only:
        frames["codes"]["role"] = np.where(main[keep], "main", "rank_only")
        return frames, [c for c, m in zip(codes, main[keep]) if m], keep
    return frames, [c for c in codes], keep


def base_grid_blocks(base, keep, block_days=BASE_BLOCK_DAYS):
    """base 网格 → 长表（trade_date, ts_code, 各网格列），按 block_days 个交易日一批产出，只保留至少有一个
    非默认值的格。不一次性展开整张长表（控制内存峰值）。"""
    dates = np.asarray([str(d) for d in base["dates"]], dtype=object)
    suf = _suffix(np.asarray(base["codes"]).astype(str)[keep])
    kinds = [(k, float) for k in GRID_FLOAT] + [(k, bool) for k in GRID_BOOL] + [(k, np.uint8) for k in GRID_UINT8]
    for a in range(0, len(dates), block_days):
        b = min(a + block_days, len(dates))
        cols = {k: np.asarray(base[k][a:b], dt)[:, keep] for k, dt in kinds}
        any_val = np.zeros((b - a, len(keep)), bool)
        for v in cols.values():
            any_val |= np.isfinite(v) if v.dtype.kind == "f" else (v != 0)
        tt, jj = np.nonzero(any_val)
        g = pd.DataFrame({"trade_date": dates[a:b][tt], "ts_code": suf[jj]})
        for k, v in cols.items():
            g[k] = v[tt, jj]
        yield g


def base_frames(base):
    """整表版本（小数据和测试用）：小表 + 完整的 base_grids。"""
    frames, universe, keep = base_meta(base)
    parts = list(base_grid_blocks(base, keep))
    frames = {"base_grids": pd.concat(parts, ignore_index=True), **frames}
    return frames, universe


# ---------------- 写出 ----------------

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_parquet(df, path):
    df.to_parquet(path, compression=COMPRESSION, index=False)
    return os.path.getsize(path)


def write_table(df, out_dir, name, max_bytes=MAX_FILE_BYTES):
    """写一张表；超过 max_bytes 就按行等分成多片（name.part000.parquet …）。返回写出的相对路径列表。"""
    rel = f"{name}.parquet"
    path = os.path.join(out_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = _write_parquet(df, path)
    if size <= max_bytes:
        return [rel]
    os.remove(path)
    k = int(np.ceil(size / (max_bytes * 0.85)))
    while True:
        rels = []
        for i, part in enumerate(np.array_split(np.arange(len(df)), k)):
            r = f"{name}.part{i:03d}.parquet"
            s = _write_parquet(df.iloc[part], os.path.join(out_dir, r))
            rels.append((r, s))
        if all(s <= max_bytes for _, s in rels):
            return [r for r, _ in rels]
        for r, _ in rels:
            os.remove(os.path.join(out_dir, r))
        k += 1


class PartWriter:
    """分片写出一张表：攒够 chunk_rows 行就写一个分片（name.partNNN.parquet），单个文件超过 max_bytes 再对半拆；
    整张表只有一个分片时改名为 name.parquet。每个分片写之前过 validate_frame，日期范围记在清单里。"""

    def __init__(self, out_dir, name, universe, *, columns=None, chunk_rows=CHUNK_ROWS, max_bytes=MAX_FILE_BYTES):
        self.out_dir, self.name, self.universe = out_dir, name, universe
        self.columns, self.chunk_rows, self.max_bytes = columns, chunk_rows, max_bytes
        self.buf, self.n_buf, self.files, self.k = [], 0, [], 0

    def add(self, df):
        if df is None or not len(df):
            if self.columns is None and df is not None:
                self.columns = list(df.columns)
            return
        if self.columns is None:
            self.columns = list(df.columns)
        self.buf.append(df)
        self.n_buf += len(df)
        while self.n_buf >= self.chunk_rows:
            self._flush(self.chunk_rows)

    def _flush(self, n):
        df = pd.concat(self.buf, ignore_index=True) if len(self.buf) > 1 else self.buf[0]
        head, rest = df.iloc[:n].reset_index(drop=True), df.iloc[n:].reset_index(drop=True)
        self.buf, self.n_buf = ([rest] if len(rest) else []), len(rest)
        self._write(head)

    def _write(self, df):
        rel = f"{self.name}.part{self.k:03d}.parquet"
        path = os.path.join(self.out_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ranges = validate_frame(self.name, df, self.universe)
        size = _write_parquet(df, path)
        if size > self.max_bytes and len(df) > 1:
            os.remove(path)
            h = len(df) // 2
            self._write(df.iloc[:h].reset_index(drop=True))
            self._write(df.iloc[h:].reset_index(drop=True))
            return
        self.k += 1
        self.files.append({"path": rel, "table": self.name, "rows": int(len(df)), "bytes": size,
                           "sha256": _sha256(path), "date_ranges": ranges})

    def close(self):
        if self.n_buf:
            self._flush(self.n_buf)
        if not self.files:                                   # 空表也写一个文件（保留列）
            self._write(pd.DataFrame(columns=self.columns or []))
        if len(self.files) == 1:
            f = self.files[0]
            rel = f"{self.name}.parquet"
            os.replace(os.path.join(self.out_dir, f["path"]), os.path.join(self.out_dir, rel))
            f["path"] = rel
        return self.files


def _keep_rows(t, df, suf, suf_rank):
    """股票范围过滤：主板股票的行全部保留；v3 只用于排名的股票只在 RANK_ONLY_TABLES 里保留，且只保留登记的列（其余置空）；
    没有 ts_code 的表（index_weight）按 con_code 过滤到全部股票（主板 + 只用于排名的）。"""
    if "ts_code" not in df.columns:
        if "con_code" in df.columns:
            return df[df["con_code"].astype(str).isin(suf | suf_rank)].reset_index(drop=True)
        return df
    code = df["ts_code"].astype(str)
    main = df[code.isin(suf)]
    if not suf_rank or t not in RANK_ONLY_TABLES:
        return main.reset_index(drop=True)
    rk = df[code.isin(suf_rank)].copy()
    for c in rk.columns:
        if c not in RANK_ONLY_TABLES[t]:
            rk[c] = None
    return pd.concat([main, rk], ignore_index=True) if len(rk) else main.reset_index(drop=True)


def _write_raw(con, family, tmp, universe, tables, chunk_rows, max_bytes, rank_only=(), extra_specs=None):
    """原始表逐张、逐批读取 → 股票范围过滤 → 登记的剔除规则 → 封存校验 → 分片写出。
    rank_only（v3）：只用于排名的股票，按 RANK_ONLY_TABLES 只导出 4 张行情表的登记列；extra_specs（v3）：新增的表。
    返回 (清单文件条目, 缺表, 剔除记录)。"""
    files, missing, dropped = [], [], {}
    suf = set(_suffix(universe))
    suf_rank = set(_suffix(list(rank_only))) if len(rank_only) else set()
    allowed = list(universe) + list(rank_only)
    specs = {**TABLE_SPECS, **(extra_specs or {})}
    for t in (tables or specs):
        cols, rule = specs[t]
        r = iter_select(con, t, cols, rule, family, chunk_rows)
        if r is None:
            if t in (extra_specs or {}):                     # v3 新增表的列已由 Zcode 确认存在：缺表说明库不对，不导出
                raise SnapshotError(f"v3 表 {t} 在本机库里不存在（列已确认，缺表不静默跳过）")
            missing.append(t)
            continue
        use, it = r
        w = PartWriter(tmp, f"raw/{t}", allowed, columns=use, chunk_rows=chunk_rows, max_bytes=max_bytes)
        n_drop = n_kept = 0
        for df in it:
            df = _keep_rows(t, df, suf, suf_rank)
            df, n = apply_drop_rules(t, df)
            n_drop += n
            n_kept += len(df)
            w.add(df)
        if t == "daily_basic":                               # D-R1b-8：窗口前公告的解禁所需的 float_share
            sf = _select(con, "share_float", *TABLE_SPECS["share_float"], family, chunk_rows) \
                if "share_float" in (tables or specs) else None
            if sf is not None:
                sf = sf[sf["ts_code"].astype(str).isin(suf)]
                pre = float_base_pre(con, family, sf)
                if len(pre):
                    w.add(pre.reindex(columns=use))           # 其他数值列置空
        files += w.close()
        if t in DROP_RULES:
            d = DROP_RULES[t]
            dropped[t] = {"rule": d["rule"], "condition": d["condition"], "reason": d["reason"], "rows": n_drop,
                          "kept": n_kept}
    return files, missing, dropped


def git_commit():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root, timeout=10)
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=root, timeout=10)
        return c.stdout.strip() or None, bool(d.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def manifest_codes(manifest):
    """清单里允许出现的全部股票：可交易的主板股票 + v3 只用于排名的股票。"""
    return list(manifest.get("universe") or []) + list(manifest.get("rank_only_universe") or [])


def validate_dir(out_dir, manifest):
    """写完以后逐个文件重读复核：sha256、行数、日期上限、禁止字段。"""
    codes = manifest_codes(manifest)
    for f in manifest["files"]:
        p = os.path.join(out_dir, f["path"])
        if _sha256(p) != f["sha256"]:
            raise SnapshotError(f"{f['path']} 的 sha256 与清单不符")
        df = pd.read_parquet(p)
        if len(df) != f["rows"]:
            raise SnapshotError(f"{f['path']} 行数与清单不符")
        validate_frame(f["table"], df, codes)


def export(con, out_dir, *, family=FAMILY, loader=None, pilot=False, max_bytes=MAX_FILE_BYTES,
           pilot_bytes=PILOT_BYTES, tables=None, chunk_rows=CHUNK_ROWS, block_days=BASE_BLOCK_DAYS,
           version=FORMAT_VERSION, v3_tables_path=None, skip_extra_tables=False):
    """导出快照到 out_dir（不能已存在）。先在 out_dir.partial 里写，全部校验通过后改名；任何失败都删掉临时目录。
    内存：原始表按 chunk_rows 行一批读取、分片写出；base_grids 按 block_days 个交易日一批展开，都不整表进内存。
    version=3：另导出只用于横截面排名的创业板、科创板股票（base_grids 与 RANK_ONLY_TABLES），以及 v3 新增的表
    （列名在 snapshot_v3_tables.json，以 Zcode 确认的为准；还是占位时拒绝，除非 skip_extra_tables=True）。"""
    if version not in FORMATS:
        raise ValueError(f"快照格式只能是 {FORMATS}")
    extra_specs, skipped = {}, []
    if version == 3:
        extra_specs, pending = load_v3_tables(v3_tables_path)
        if pending and not skip_extra_tables:
            raise SnapshotError(f"v3 新增表 {pending} 的列名还是占位（以 Zcode 从本机库确认的为准，写进 "
                                f"{os.path.basename(V3_TABLES_PATH)}）；要先只导出行情部分，显式传 skip_extra_tables=True")
        skipped = list(pending)
        if tables is not None:
            extra_specs = {t: v for t, v in extra_specs.items() if t in tables}
    from vinf.timeutil import now_cn                 # 统一的北京时间时钟（禁裸 datetime.now）
    if not family:
        raise ValueError("export 需要显式传 family（S10）")
    if os.path.exists(out_dir):
        raise FileExistsError(f"{out_dir} 已存在：快照目录只写一次，不覆盖")
    commit, dirty = git_commit()
    if not commit or dirty is not False:
        raise SnapshotError("工作区有未提交的改动（或取不到 commit）：先提交再导出，保证快照可由清单里的 commit 复现"
                            "（D-D1-6）")
    tmp = out_dir + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    try:
        _guard(family)
        base = (loader or default_loader)(con, family)
        small, universe, keep = base_meta(base, rank_only=version == 3)
        rank_only = [str(c) for c in np.asarray(base["codes"]).astype(str)[rank_only_mask(base)]] \
            if version == 3 else []
        allowed = list(universe) + rank_only
        os.makedirs(tmp, exist_ok=True)
        files, missing, dropped, fin_early = [], [], {}, {}
        blocks = base_grid_blocks(base, keep, block_days)
        if pilot:                                    # 只要开头约 pilot_bytes 的 base_grids
            first = next(blocks, pd.DataFrame())
            probe = first.head(200_000)
            bpr = _write_parquet(probe, os.path.join(tmp, "_probe.parquet")) / max(len(probe), 1)
            os.remove(os.path.join(tmp, "_probe.parquet"))
            want, got, parts = int(pilot_bytes / max(bpr, 1e-9)), 0, []
            for g in (first, *blocks):
                parts.append(g.head(want - got))
                got += len(parts[-1])
                if got >= want:
                    break
            w = PartWriter(tmp, "base_grids", allowed, chunk_rows=10 ** 12, max_bytes=max_bytes)
            w.add(pd.concat(parts, ignore_index=True))
            files += w.close()
        else:
            w = PartWriter(tmp, "base_grids", allowed, chunk_rows=chunk_rows, max_bytes=max_bytes)
            for g in blocks:
                w.add(g)
            files += w.close()
            for name, df in small.items():
                files += _write_small(tmp, name, df, allowed, max_bytes)
            raw_files, missing, dropped = _write_raw(con, family, tmp, universe, tables, chunk_rows, max_bytes,
                                                     rank_only=rank_only, extra_specs=extra_specs)
            files += raw_files
            fin_early = fin_early_ann_stats(con, family, universe, chunk_rows)
        manifest = {"kind": "V_infinity research snapshot", "format": version, "family": family,
                    "start": START, "end": END, "warmup_start": WARMUP_START, "decision_start": DECISION_START,
                    "fin_floor": FIN_FLOOR, "pilot": bool(pilot), "commit": commit, "dirty": dirty,
                    "created_at": now_cn().strftime("%Y-%m-%d %H:%M:%S"),
                    "n_dates": None if pilot else int(len(small["trade_cal"])) or None,
                    "universe": universe, "missing_tables": missing, "dropped_rows": dropped,
                    "fin_early_ann": fin_early,
                    "chunk_rows": chunk_rows, "max_file_bytes": max_bytes, "files": files}
        if version == 3:
            manifest.update({"rank_only_universe": rank_only, "rank_only_boards": list(RANK_ONLY_BOARDS),
                             "rank_only_tables": {t: list(c) for t, c in RANK_ONLY_TABLES.items()},
                             "v3_tables": {t: {"columns": list(c), "rule": rl} for t, (c, rl) in extra_specs.items()},
                             "v3_tables_skipped": skipped})
        with open(os.path.join(tmp, "MANIFEST.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
        validate_dir(tmp, manifest)
        os.rename(tmp, out_dir)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _write_small(tmp, name, df, universe, max_bytes):
    w = PartWriter(tmp, name, universe, columns=list(df.columns), chunk_rows=10 ** 12, max_bytes=max_bytes)
    w.add(df)
    return w.close()


# ---------------- 财报：ann_date 早于 FIN_FLOOR、实际公告日在窗口内的行（D-D1-10） ----------------

FIN_STAT_TABLES = ("income", "balancesheet", "cashflow")


def fin_early_ann_stats(con, family, universe, chunk_rows=CHUNK_ROWS):
    """三张财报表各自：按导出的取数规则（实际公告日 ∈ [FIN_FLOOR, END]、ann_date ≤ END、f_ann_date ≤ END）、
    在股票范围内，ann_date < FIN_FLOOR 的行数，这些行 f_ann_date 的最小 / 最大值，涉及的 end_date 范围；
    另记 ann_date 晚于 END、实际公告日却在窗口内的行数（这类行本机 PITGrids 会读、快照按封存线不导出）。
    只读 ts_code 和日期列，不读数值；缺表记 None。"""
    _guard(family)
    suf = set(_suffix(universe))
    out = {}
    for t in FIN_STAT_TABLES:
        have = _columns(con, t)
        if not have:
            out[t] = None
            continue
        has_f = "f_ann_date" in have
        ann = "COALESCE(NULLIF(f_ann_date,''), ann_date)" if has_f else "ann_date"
        cols = ["ts_code", "ann_date", "end_date"] + (["f_ann_date"] if has_f else [])
        sel = ", ".join(f"[{c}]" for c in cols)
        st = {"rows_ann_before_floor": 0, "f_ann_date_min": None, "f_ann_date_max": None,
              "end_date_min": None, "end_date_max": None, "rows_ann_after_end_actual_in_window": 0}

        def upd(k, v, fn):
            if v is not None and (st[k] is None or fn(v, st[k]) == v):
                st[k] = v
        queries = [(f"SELECT {sel} FROM [{t}] WHERE {ann}>=? AND {ann}<=? AND ann_date<? "
                    + ("AND (f_ann_date IS NULL OR f_ann_date='' OR f_ann_date<=?)" if has_f else ""),
                    (FIN_FLOOR, END, FIN_FLOOR) + ((END,) if has_f else ()), "early")]
        if has_f:
            queries.append((f"SELECT {sel} FROM [{t}] WHERE {ann}>=? AND {ann}<=? AND ann_date>?",
                            (FIN_FLOOR, END, END), "late"))
        for sql, params, kind in queries:
            cur = con.execute(sql, params)
            names = [d[0] for d in cur.description]
            try:
                while True:
                    rows = cur.fetchmany(chunk_rows)
                    if not rows:
                        break
                    df = pd.DataFrame.from_records(rows, columns=names)
                    df = df[df["ts_code"].astype(str).isin(suf)]
                    if not len(df):
                        continue
                    if kind == "late":
                        st["rows_ann_after_end_actual_in_window"] += len(df)
                        continue
                    st["rows_ann_before_floor"] += len(df)
                    for c, k in (("f_ann_date", "f_ann_date"), ("end_date", "end_date")):
                        if c not in df.columns:
                            continue
                        v = df[c].astype("string").fillna("").str.strip()
                        v = v[v != ""]
                        if len(v):
                            upd(f"{k}_min", str(v.min()), min)
                            upd(f"{k}_max", str(v.max()), max)
            finally:
                cur.close()
        out[t] = st
    return out


# ---------------- 只扫描、不写文件（--check-only） ----------------

def _scan_dates(table, df):
    """每个日期列：合法值的最大值、超过该列上限的行数、非 YYYYMMDD 的行数。"""
    out = {}
    for c in df.columns:
        if not is_date_col(c):
            continue
        v = df[c].astype("string").fillna("").str.strip()
        v = v[v != ""]
        ok = v.str.fullmatch(r"\d{8}").fillna(False).to_numpy(bool)
        good = v[ok]
        lim = date_limit(table, c)
        out[c] = {"kind": date_kind(table, c), "limit": lim, "max": str(good.max()) if len(good) else None,
                  "over": int((good > lim).sum()), "malformed": int((~ok).sum())}
    return out


def _merge_scan(acc, new):
    for c, x in new.items():
        a = acc.setdefault(c, dict(x, over=0, malformed=0, max=None))
        a["over"] += x["over"]
        a["malformed"] += x["malformed"]
        if x["max"] is not None and (a["max"] is None or x["max"] > a["max"]):
            a["max"] = x["max"]


def check_only(con, *, family=FAMILY, loader=None, tables=None, chunk_rows=CHUNK_ROWS, version=FORMAT_VERSION,
               v3_tables_path=None):
    """按导出时同样的读取、股票范围过滤、剔除规则和封存校验，一次性扫描所有表、所有日期列，**不写任何文件**。
    返回报告：每张表各日期列的最大值和越线行数（剔除前 / 剔除后）、会被剔除的行数、validate_frame 会报的错。
    ok = True 表示照现在的规则导出不会被封存校验拦下。"""
    if not family:
        raise ValueError("check_only 需要显式传 family（S10）")
    _guard(family)
    base = (loader or default_loader)(con, family)
    dates = [str(d) for d in base["dates"]]
    rep = {"family": family, "end": END, "period_end": PERIOD_END, "chunk_rows": chunk_rows,
           "base": {"n_dates": len(dates), "date_min": dates[0] if dates else None,
                    "date_max": dates[-1] if dates else None, "error": None},
           "tables": {}, "missing_tables": []}
    if version not in FORMATS:
        raise ValueError(f"快照格式只能是 {FORMATS}")
    try:
        _, universe, _ = base_meta(base, rank_only=version == 3)
    except SnapshotError as e:
        rep["base"]["error"] = str(e)
        universe = [str(c) for c in np.asarray(base["codes"]).astype(str)[universe_mask(base)]]
    rank_only = [str(c) for c in np.asarray(base["codes"]).astype(str)[rank_only_mask(base)]] if version == 3 else []
    rep["base"]["n_codes"] = len(universe)
    rep["format"] = version
    extra = {}
    if version == 3:
        extra, pending = load_v3_tables(v3_tables_path)
        rep["base"]["n_rank_only"] = len(rank_only)
        rep["v3_tables_pending"] = pending
        rep["v3_tables_missing"] = []
    suf = set(_suffix(universe))
    suf_rank = set(_suffix(rank_only)) if rank_only else set()
    allowed = list(universe) + rank_only
    specs = {**TABLE_SPECS, **extra}
    for t in (tables or specs):
        cols, rule = specs[t]
        r = iter_select(con, t, cols, rule, family, chunk_rows)
        if r is None:
            rep["missing_tables"].append(t)
            if t in extra:                                   # 与导出一致：列已确认的 v3 表缺表 → 不能导出
                rep["v3_tables_missing"].append(t)
            continue
        _, it = r
        st = {"rows_read": 0, "rows_in_universe": 0, "dropped": 0, "kept": 0, "drop_rule": None,
              "dates_before_drop": {}, "dates_after_drop": {}, "errors": []}
        if t in DROP_RULES:
            st["drop_rule"] = DROP_RULES[t]["condition"]

        def take(df):
            _merge_scan(st["dates_before_drop"], _scan_dates(t, df))
            df, n = apply_drop_rules(t, df)
            st["dropped"] += n
            st["kept"] += len(df)
            _merge_scan(st["dates_after_drop"], _scan_dates(t, df))
            try:
                validate_frame(f"raw/{t}", df, allowed)
            except SnapshotError as e:
                if str(e) not in st["errors"] and len(st["errors"]) < 5:
                    st["errors"].append(str(e))
        for df in it:
            st["rows_read"] += len(df)
            df = _keep_rows(t, df, suf, suf_rank)
            st["rows_in_universe"] += len(df)
            take(df)
        if t == "daily_basic" and "share_float" in (tables or specs):
            sf = _select(con, "share_float", *TABLE_SPECS["share_float"], family, chunk_rows)
            if sf is not None:
                pre = float_base_pre(con, family, sf[sf["ts_code"].astype(str).isin(suf)])
                if len(pre):
                    take(pre.reindex(columns=list(cols)))
        rep["tables"][t] = st
    rep["fin_early_ann"] = fin_early_ann_stats(con, family, universe, chunk_rows)
    rep["ok"] = rep["base"]["error"] is None and not any(x["errors"] for x in rep["tables"].values()) \
        and not rep.get("v3_tables_missing")
    return rep


def format_check(rep):
    """check_only 报告 → 文本。"""
    L = [f"[check-only] family={rep['family']}；观测日期上限 {rep['end']}，期间标签上限 {rep['period_end']}；"
         f"不写任何文件",
         f"base：{rep['base']['n_dates']} 个交易日 {rep['base']['date_min']}..{rep['base']['date_max']}，"
         f"股票范围 {rep['base'].get('n_codes')} 只" + (f"；错误：{rep['base']['error']}" if rep['base']['error'] else ""),
         "", "| 表 | 日期列 | 类别 | 上限 | 最大值（剔除前） | 越线行（剔除前） | 最大值（剔除后） | 越线行（剔除后） "
             "| 非法格式 | 剔除规则 | 剔除行 | 保留行 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, st in rep["tables"].items():
        cols = st["dates_before_drop"] or {"—": None}
        for c in cols:
            b = st["dates_before_drop"].get(c) or {}
            a = st["dates_after_drop"].get(c) or {}
            L.append(f"| {t} | {c} | {b.get('kind', '—')} | {b.get('limit', '—')} | {b.get('max')} | {b.get('over', 0)} "
                     f"| {a.get('max')} | {a.get('over', 0)} | {b.get('malformed', 0)} | {st['drop_rule'] or '—'} "
                     f"| {st['dropped']} | {st['kept']} |")
    errs = [(t, e) for t, st in rep["tables"].items() for e in st["errors"]]
    L += ["", "validate_frame 会报的错（照现在的规则导出会被拦下）：" if errs else "validate_frame 不会报错。"]
    L += [f"- {t}：{e}" for t, e in errs]
    L += ["", f"财报 ann_date < {FIN_FLOOR}、实际公告日（f_ann_date）在窗口内的行（D-D1-10）：", "",
          "| 表 | 行数 | f_ann_date 最小 | f_ann_date 最大 | end_date 最小 | end_date 最大 | ann_date 越线但实际公告日在窗口内 |",
          "|---|---|---|---|---|---|---|"]
    for t, st in (rep.get("fin_early_ann") or {}).items():
        if st is None:
            L.append(f"| {t} | 缺表 | | | | | |")
            continue
        L.append(f"| {t} | {st['rows_ann_before_floor']} | {st['f_ann_date_min']} | {st['f_ann_date_max']} | "
                 f"{st['end_date_min']} | {st['end_date_max']} | {st['rows_ann_after_end_actual_in_window']} |")
    if rep["missing_tables"]:
        L.append(f"缺表：{rep['missing_tables']}")
    L.append(f"结论：{'可以导出' if rep['ok'] else '不能导出'}")
    return "\n".join(L) + "\n"


def manifest_date_max(manifest):
    """清单里所有文件、所有**观测日期**列的最大值（期间标签另见 manifest_period_max）。"""
    return max((r[1] for f in manifest["files"] for c, r in f["date_ranges"].items()
                if date_kind(f["table"], c) == OBS), default=None)


def manifest_period_max(manifest):
    """清单里所有期间标签列（报告期等）的最大值；上限 PERIOD_END。"""
    return max((r[1] for f in manifest["files"] for c, r in f["date_ranges"].items()
                if date_kind(f["table"], c) == PERIOD), default=None)
