# -*- coding: utf-8 -*-
"""两维分类（地区 × 事件类型）与实体识别、重要度 v1（TASK_405N1 S3 + REVIEW_036 三）。

REVIEW_036 修正：
- **多标签**：classify_item 返回主类别（优先序首命中）+ cats_all（全部命中）；
- **宽关键词收窄**（三.2）：裸"调查/交易所/人民币/冲突/苹果/ST/库存"等改为带语境的
  窄词或正则（ST 仅当中文紧邻）；
- **英文规则表**（三.3）：SEC/Fed/GDELT/国际英文条目按词边界正则匹配（大小写不敏感）；
- **实体防误判**（三.5）：六位代码前后不得是数字；两字/三字短名需同时出现代码、
  "股份/公司"或行业词才认；**namechange 历史名称参与匹配且 ST/*ST 前缀统一剥除**
  （库里"*ST天箭"、新闻写"天箭科技"→按剥除后与别名表匹配）；
- 股票字典读 **stock_basic_L ∪ _D ∪ _P**（REVIEW_036 四；表缺时回退 stock_basic），
  名称取三表 ∪ namechange 的全部历史名。
"""
import re
import sqlite3
from functools import lru_cache

REGIONS = ["A股", "中国宏观与政策", "美国", "全球"]

# 中文规则：(cat_l1, cat_l2, [词或正则(以 "re:" 开头)])，按序决定主类别
_RULES_CN = [
    ("美国", "美联储", ["美联储", "Fed", "FOMC", "议息", "鲍威尔", "联邦基金利率", "缩表"]),
    ("美国", "宏观数据", ["非农", "美国CPI", "初请失业金", "美国GDP", "PCE", "ADP"]),
    ("美国", "美股与中概", ["美股", "纳斯达克", "纳指", "道指", "标普", "中概股", "纳斯达克金龙", "美股指期货"]),
    ("美国", "公司财报", ["苹果公司", "微软", "英伟达", "特斯拉", "谷歌", "Meta", "亚马逊"]),
    ("美国", "关税制裁", ["对华", "实体清单", "出口管制", "加征关税", "贸易代表", "白宫"]),
    ("公司", "业绩", ["业绩预告", "业绩快报", "季报", "年报", "半年报", "财报", "预增", "预亏", "扭亏", "净利润", "营业收入"]),
    ("公司", "分红送转", ["分红", "派息", "送转", "转增", "除权除息", "股权登记日"]),
    ("公司", "增减持", ["增持", "减持", "举牌"]),
    ("公司", "回购", ["回购", "注销股份"]),
    ("公司", "并购重组", ["并购", "重组", "收购", "借壳", "重大资产重组"]),
    ("公司", "增发配股", ["增发", "配股", "定增", "可转债", "发行股份"]),
    ("公司", "股权激励", ["股权激励", "员工持股", "限制性股票", "期权激励"]),
    ("公司", "诉讼处罚", ["立案调查", "被立案", "证监会调查", "处罚", "警示函", "诉讼", "仲裁", "违规"]),
    ("公司", "ST与退市", ["退市", "re:^\\*?ST(?=[\\u4e00-\\u9fff])", "风险警示", "摘帽"]),
    ("公司", "重大合同", ["中标", "重大合同", "签署合同", "订单"]),
    ("公司", "高管变动", ["辞职", "离任", "聘任", "辞任", "董事长", "总经理"]),
    ("公司", "停复牌", ["停牌", "复牌", "暂停上市"]),
    ("公司", "限售解禁", ["解禁", "限售股上市"]),
    ("行业", "产业政策", ["产业政策", "行业规划", "补贴", "扶持", "征求意见稿", "行动计划"]),
    ("行业", "行业数据", ["销量", "出货量", "产量", "价格指数", "订单量", "乘联会", "库存周期", "钢材社会库存"]),
    ("行业", "技术突破", ["技术突破", "重大技术", "攻克", "量产", "全球首发", "国内首发", "专利", "研发成功"]),
    ("行业", "安全事故", ["事故", "爆炸", "火灾", "召回", "停产整顿"]),
    ("中国宏观政策", "货币政策", ["降准", "降息", "加息", "LPR", "MLF", "逆回购", "存款准备金", "央行", "人民银行", "公开市场操作"]),
    ("中国宏观政策", "财政政策", ["财政", "国债", "专项债", "减税", "退税", "财政部"]),
    ("中国宏观政策", "证券监管", ["IPO", "注册制", "减持新规", "交易规则", "证监会", "上交所", "深交所", "交易所新规", "融券", "转融通"]),
    ("中国宏观政策", "房地产政策", ["房地产", "楼市", "限购", "房贷", "首付", "保障房", "城中村"]),
    ("中国宏观政策", "宏观数据", ["CPI", "PPI", "PMI", "GDP", "社融", "社会融资", "进出口", "贸易顺差", "失业率", "规模以上工业"]),
    ("中国宏观政策", "重要会议", ["中央政治局", "国务院常务会议", "中央经济工作会议", "两会", "全会", "国常会"]),
    ("中国宏观政策", "外贸外交", ["关税", "制裁", "贸易摩擦", "访华", "会晤", "外交部", "商务部"]),
    ("全球风险", "战争与地缘", ["战争", "武装冲突", "军事冲突", "冲突升级", "交火", "导弹", "空袭", "军事", "停火", "地缘", "乌克兰", "中东", "红海"]),
    ("全球风险", "恐袭", ["恐怖袭击", "爆炸袭击", "枪击"]),
    ("全球风险", "疫情", ["疫情", "病毒", "传染病", "世卫", "WHO", "猴痘", "新冠"]),
    ("全球风险", "自然灾害", ["地震", "台风", "洪水", "海啸", "山火", "干旱"]),
    ("全球风险", "能源", ["OPEC", "欧佩克", "原油库存", "汽油库存", "原油", "油价", "石油", "减产", "增产", "天然气", "WTI", "布伦特", "EIA"]),
    ("全球风险", "大宗商品", ["黄金", "金价", "铜价", "铁矿石", "锂价", "大宗商品", "贵金属"]),
    ("全球风险", "汇率", ["人民币汇率", "人民币贬值", "人民币升值", "离岸人民币", "汇率", "美元指数", "日元", "欧元", "离岸"]),
    # --- 补充规则（放在最后：只在所有原规则都不匹配时才生效，降低"其他"） ---
    ("全球风险", "国际宏观", ["IMF", "世界银行", "欧洲央行", "日本央行", "英国央行"]),
    ("全球风险", "全球市场", ["美股", "纳斯达克", "道琼斯", "标普", "港股", "恒生", "日经", "韩股", "欧洲股市", "全球股市"]),
    ("行业", "能源行业", ["煤炭", "电力", "光伏", "风电", "储能", "新能源", "锂电池", "充电桩"]),
    ("行业", "科技行业", ["半导体", "芯片", "人工智能", "大数据", "云计算", "算力"]),
    ("行业", "消费行业", ["白酒", "食品", "饮料", "医药", "医疗", "旅游", "酒店", "餐饮"]),
    ("行业", "地产基建", ["基建", "建材", "工程机械", "水泥"]),
]

# 英文规则（三.3）：词边界、大小写不敏感
_RULES_EN = [
    ("美国", "美联储", [r"\bFederal Reserve\b", r"\bthe Fed\b", r"\bFOMC\b", r"\bPowell\b",
                    r"\brate (?:cut|hike)s?\b", r"\bfederal funds rate\b"]),
    ("美国", "宏观数据", [r"\bnonfarm payrolls?\b", r"\bjobless claims\b", r"\bUS CPI\b",
                     r"\binflation data\b", r"\bUS GDP\b"]),
    ("美国", "美股与中概", [r"\bUS stocks?\b", r"\bNasdaq\b", r"\bS&P 500\b", r"\bDow\b",
                      r"\bChinese ADRs?\b"]),
    ("美国", "公司财报", [r"\bearnings report\b", r"\bquarterly results\b", r"\bApple\b",
                    r"\bNvidia\b", r"\bMicrosoft\b", r"\bTesla\b"]),
    ("美国", "关税制裁", [r"\btariffs?\b", r"\bsanctions?\b", r"\bexport controls?\b",
                    r"\bentity list\b", r"\bWhite House\b"]),
    ("公司", "公告", [r"\bfiles? (?:an )?8-?K\b", r"\bpress release\b"]),
    ("全球风险", "战争与地缘", [r"\bwar\b", r"\bmissile(?:s| strike)?\b", r"\bairstrikes?\b",
                        r"\bconflict\b", r"\bceasefire\b", r"\bUkraine\b", r"\bMiddle East\b"]),
    ("全球风险", "疫情", [r"\bpandemic\b", r"\boutbreak\b", r"\bWHO\b", r"\bmonkeypox\b"]),
    ("全球风险", "自然灾害", [r"\bearthquake\b", r"\bhurricane\b", r"\bflood(?:s|ing)?\b",
                       r"\bwildfires?\b"]),
    ("全球风险", "能源", [r"\bOPEC\+?\b", r"\bcrude oil\b", r"\boil prices?\b", r"\bWTI\b",
                    r"\bBrent\b", r"\bnatural gas\b", r"\bEIA\b", r"\boil inventories\b"]),
    ("全球风险", "大宗商品", [r"\bgold prices?\b", r"\bcopper prices?\b", r"\biron ore\b",
                      r"\bcommodit(?:y|ies)\b"]),
    ("全球风险", "汇率", [r"\byuan\b", r"\bdollar index\b", r"\bcurrency\b"]),
    ("中国宏观政策", "宏观数据", [r"\bChina(?:'s)? (?:CPI|PPI|GDP|PMI|trade (?:data|surplus))\b",
                         r"\bChina (?:economy|stimulus)\b"]),
]

_HIGH_WORDS = ["降准", "降息", "加息", "立案调查", "停牌", "退市", "战争", "宣战",
               "疫情爆发", "地震", "议息", "非农", "重组", "借壳", "爆炸", "制裁",
               "出口管制", "重大合同", "中标"]
_COMMODITIES = ["原油", "WTI", "布伦特", "石油", "天然气", "黄金", "金价", "白银", "铜",
                "铁矿石", "铝", "锌", "镍", "锂", "螺纹钢", "焦煤", "焦炭", "大豆", "玉米", "生猪"]
_COUNTRIES = ["中国", "美国", "俄罗斯", "乌克兰", "日本", "韩国", "欧盟", "德国", "法国",
              "英国", "印度", "越南", "伊朗", "朝鲜", "以色列", "巴勒斯坦", "沙特", "土耳其",
              "澳大利亚", "巴西", "加拿大", "墨西哥"]

_RELAY = "file:D:/stockdb/tushare_relay.db?mode=ro"


def _tables_exist(con, names):
    have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return [n for n in names if n in have]


def _stock_names_from(con):
    """别名→(bare, 当前名)。来源 stock_basic_L∪_D∪_P（REVIEW_036 四）∪ namechange
    全部历史名；ST/*ST 前缀剥除后作为匹配键（"*ST天箭"↔"天箭"；新闻写历史名"天箭科技"
    经 namechange 别名互通），但**返回值始终是该股当前名**。con 可注入测试。"""
    src_tables = _tables_exist(con, ["stock_basic_L", "stock_basic_D", "stock_basic_P"])
    cur_rows = []
    if src_tables:
        for t in src_tables:
            cur_rows += con.execute(f"SELECT ts_code, name FROM [{t}]").fetchall()
    else:
        cur_rows = con.execute("SELECT ts_code, name FROM stock_basic").fetchall()
    hist_rows = con.execute(
        "SELECT DISTINCT ts_code, name FROM namechange WHERE name IS NOT NULL").fetchall()
    cur_name = {}
    for ts, name in cur_rows:
        cur_name.setdefault(str(ts).split(".")[0], str(name or ""))
    m, m_full = {}, {}                                   # m: 剥ST后匹配键; m_full: 带ST原名（无歧义）
    for ts, name in cur_rows + hist_rows:
        bare = str(ts).split(".")[0]
        disp = cur_name.get(bare) or str(name or bare)
        nm = re.sub(r"^(\*?ST\s*)+", "", str(name or "")).strip()
        if len(nm) >= 2:
            m.setdefault(nm, (bare, disp))
        m.setdefault(bare, (bare, disp))
        orig = str(name or "").strip()
        if re.match(r"^\*?ST", orig):
            m_full.setdefault(orig, (bare, disp))
    m["_FULL"] = m_full
    return m


@lru_cache(maxsize=1)
def _stock_names(con_path=_RELAY):
    con = sqlite3.connect(con_path, uri=True)
    m = _stock_names_from(con)
    con.close()
    return m


@lru_cache(maxsize=1)
def _industry_map(con_path=_RELAY):
    con = sqlite3.connect(con_path, uri=True)
    rows = con.execute("SELECT ts_code, l1_name FROM index_member_all").fetchall()
    con.close()
    return {str(ts).split(".")[0]: str(l1) for ts, l1 in rows if l1}


@lru_cache(maxsize=1)
def _sw_l1_names(con_path=_RELAY):
    con = sqlite3.connect(con_path, uri=True)
    names = sorted({str(r[0]) for r in con.execute(
        "SELECT DISTINCT l1_name FROM index_member_all WHERE l1_name IS NOT NULL")})
    con.close()
    return names


def _text(item_like):
    return " ".join(filter(None, [item_like.get("title") or "",
                                  item_like.get("summary") or "",
                                  (item_like.get("channel") or "")]))


def _match_kw(text, kw):
    if kw.startswith("re:"):
        return re.search(kw[3:], text) is not None
    return kw in text


def _all_hits(text):
    """返回 [(l1, l2), ...]——中文规则全命中（保序）+ 英文规则全命中（词边界）。"""
    hits = [(l1, l2) for l1, l2, kws in _RULES_CN if any(_match_kw(text, k) for k in kws)]
    if re.search(r"[A-Za-z]", text):
        for l1, l2, pats in _RULES_EN:
            if any(re.search(p, text, re.IGNORECASE) for p in pats):
                hits.append((l1, l2))
    return hits


def classify_item(item_like, source_region=None):
    """返回 (region, cat_l1, cat_l2)。多标签主类别=命中列表首项（优先序）；
    cats_all 另由 classify_all 提供。无命中→来源 region 或 其他。"""
    region, l1, l2, _ = classify_all(item_like, source_region)
    return region, l1, l2


def classify_all(item_like, source_region=None):
    """→ (region, cat_l1, cat_l2, cats_all[list[(l1,l2)]])（REVIEW_036 三.1 多标签）。"""
    text = _text(item_like)
    hits = _all_hits(text)
    region_by_l1 = {"公司": "A股", "中国宏观政策": "中国宏观与政策", "美国": "美国", "全球风险": "全球"}
    if not hits:
        return (source_region or "全球"), "其他", None, []
    l1, l2 = hits[0]
    region = region_by_l1.get(l1)
    if l1 == "行业":
        ents = extract_entities(item_like)
        region = "A股" if ents["stocks"] or ents["industries"] else "全球"
    return region, l1, l2, hits


_CODE_RE = re.compile(r"(?<![0-9])(\d{6})(?![0-9])")


def extract_entities(item_like):
    """实体识别（REVIEW_036 三.5 防误判）：
    - 六位代码：前后不得是数字；
    - 短名（剥除ST后 ≤3 字）需同时出现代码 / "股份" / "公司" / 申万行业词之一才认；
    - 名称表=三表 ∪ namechange 历史名，ST/*ST 前缀剥除后匹配（"*ST天箭"↔"天箭科技"，
      通过 namechange 别名互通）。"""
    text = _text(item_like)
    codes_in_text = set(_CODE_RE.findall(text))
    smap = _stock_names()
    full_map = smap.get("_FULL", {})
    l1_words = _sw_l1_names()
    has_guard = bool(codes_in_text) or any(w in text for w in ("股份", "公司")) or \
        any(w in text for w in l1_words)
    stocks, seen = [], set()

    def _take(bare, disp):
        if bare not in seen:
            seen.add(bare)
            stocks.append({"code": bare, "name": disp, "industry": _industry_map().get(bare)})

    # 带 ST 前缀的原名精确出现 → 无条件认（"*ST天箭"式写法本身无歧义）
    for key in sorted(full_map, key=len, reverse=True):
        if key in text and len(stocks) < 8:
            _take(*full_map[key])
    for key in sorted(smap, key=len, reverse=True):     # 最长名优先
        if key == "_FULL" or len(stocks) >= 8:
            continue
        if key.isdigit():
            if key in codes_in_text:
                _take(*smap[key])
        elif key in text:
            if len(key) <= 3 and not has_guard:         # 两字/三字简称需语境（三.5）
                continue
            _take(*smap[key])
    return {"stocks": stocks, "industries": [n for n in l1_words if n in text],
            "commodities": [c for c in _COMMODITIES if c in text],
            "countries": [c for c in _COUNTRIES if c in text]}


def importance_v1(item_like, source_weight=2):
    """第一版：max(来源权重, 关键词命中→3)。1-3。"""
    text = _text(item_like)
    if any(w in text for w in _HIGH_WORDS):
        return 3
    return max(1, min(3, int(source_weight)))
