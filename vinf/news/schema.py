# -*- coding: utf-8 -*-
"""news.db 结构（TASK_405N1 S2）。写库授权仅限 D:\\stockdb\\news\\news.db（或测试临时库）。"""
import os
import sqlite3

NEWS_DB_DEFAULT = r"D:\stockdb\news\news.db"

DDL = """
CREATE TABLE IF NOT EXISTS items (
  id               TEXT PRIMARY KEY,   -- sha256(source + ':' + (orig_id 或 url))
  source           TEXT NOT NULL,
  channel          TEXT,
  url              TEXT,
  title            TEXT NOT NULL,
  summary          TEXT,
  content          TEXT DEFAULT '',    -- 仅在条款允许时保存正文，否则留空
  publish_time     TEXT,               -- 原文时间（原样）
  publish_tz       TEXT,               -- 原文时区（如 'UTC'/'America/New_York'/'+08:00'）
  publish_time_bj  TEXT,               -- 统一北京时间 'YYYY-MM-DD HH:MM:SS'（无 tz 后缀，恒 +08:00）
  no_publish_time  INTEGER DEFAULT 0,  -- 1=无发布时间（单独标记；不得用采集时间冒充）
  time_parse_error INTEGER DEFAULT 0,  -- 1=有时间但解析失败/时区未知（原串保留在 publish_time）
  collect_time     TEXT NOT NULL,
  lang             TEXT,
  region           TEXT,               -- A股 / 中国宏观与政策 / 美国 / 全球
  cat_l1           TEXT,               -- 主类别（按优先级；REVIEW_036 三.1）
  cat_l2           TEXT,
  cats_all         TEXT,               -- JSON [["l1","l2"],...] 全部命中类别（多标签）
  entities         TEXT,               -- JSON: {stocks:[{code,name,industry}],industries,commodities,countries}
  importance       INTEGER,            -- 1-3（第一版：来源权重+关键词）
  dup_group        TEXT,               -- 跨来源标题相似归组（同组保留全部条目，不删）
  session          TEXT,               -- 盘前 / 盘中(含午休) / 盘后 / 非交易日
  trade_date       TEXT,               -- 归属交易日 YYYYMMDD：盘后与非交易日 → 下一交易日
  raw              TEXT,               -- 原始 JSON
  run_id           TEXT                -- 关联 runs 表
);
CREATE INDEX IF NOT EXISTS idx_items_pub  ON items(publish_time_bj);
CREATE INDEX IF NOT EXISTS idx_items_td   ON items(trade_date);
CREATE INDEX IF NOT EXISTS idx_items_grp  ON items(dup_group);

CREATE TABLE IF NOT EXISTS runs (
  run_id      TEXT PRIMARY KEY,        -- slot + 起始时刻哈希
  slot        TEXT NOT NULL,           -- 0830 / 1135 / 2100 / 0005 / manual
  started_at  TEXT NOT NULL,
  ended_at    TEXT,
  status      TEXT,                    -- running / ok / timeout（看门狗写 timeout）
  window_from TEXT,                    -- 本次抓取窗口起（= 上次 window_to − 30 分钟重叠）
  window_to   TEXT,
  n_by_source TEXT,                    -- JSON {source: n}
  errors      TEXT,                    -- JSON [{source, error}]
  coverage    TEXT                     -- JSON {source: {coverage, hit_page_limit}}
);
"""


def connect_db(path: str = NEWS_DB_DEFAULT) -> sqlite3.Connection:
    """打开（必要时创建）news.db 并建表。row_factory=Row。存量库自动补列（REVIEW_036 迁移）。
    busy_timeout=5000：看门狗/外部进程写库时最多等 5 秒而非立即 SQLITE_BUSY。"""
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=5000")
    con.executescript(DDL)
    have = {r[1] for r in con.execute("PRAGMA table_info(items)")}
    for col, ddl in (("time_parse_error", "INTEGER DEFAULT 0"),
                     ("cats_all", "TEXT"),
                     ("run_id", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE items ADD COLUMN {col} {ddl}")
    have_runs = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
    if "status" not in have_runs:
        con.execute("ALTER TABLE runs ADD COLUMN status TEXT")
    con.commit()
    return con


def init_db(path: str = NEWS_DB_DEFAULT) -> str:
    """独立建库入口，返回路径。"""
    con = connect_db(path)
    con.close()
    return path
