from __future__ import annotations

import html
import re
from typing import List, Optional


STOPWORDS = {
    "the",
    "is",
    "are",
    "a",
    "an",
    "of",
    "to",
    "and",
    "or",
    "in",
    "on",
    "for",
    "with",
    "by",
    "as",
    "from",
    "that",
    "this",
    "it",
    "be",
    "can",
    "will",
    "what",
    "how",
    "why",
    "when",
    "where",
    "which",
    "我",
    "你",
    "他",
    "她",
    "它",
    "的",
    "了",
    "是",
    "在",
    "和",
    "与",
    "或",
    "也",
    "有",
    "吗",
    "呢",
    "啊",
    "吧",
    "一个",
    "一下",
    "什么",
    "怎么",
    "如何",
    "可以",
    "请",
    "介绍",
}


DOMAIN_SYNONYMS = {
    "海南大学": ["海大", "hainanu", "hainan university", "海南大学官网"],
    "学校概况": ["学校简介", "海大简介", "大学介绍", "办学层次", "综合性重点大学", "部省合建", "双一流", "211工程", "985", "一本", "公办", "民办", "重点大学", "全国排名", "档次"],
    "校区": ["校园", "地址", "位置", "哪个城市", "怎么去", "路线", "交通", "导航", "机场", "海口站", "报到地点", "周边", "附近", "周围", "有啥", "有什么", "好玩", "商圈", "公园", "租房", "酒店", "景点", "美食", "海口", "美兰区", "人民大道", "海甸", "儋州", "观澜湖", "城西", "崖州", "保亭", "白沙门"],
    "历史沿革": ["建校", "创办", "合并", "办学历史", "华南热带农业大学", "原海南大学", "热作两院"],
    "数字海大": ["办学数据", "学生规模", "占地面积", "学院数量", "书院", "本科专业", "博士点", "硕士点", "博士后", "ESI", "图书馆"],
    "学科实力": ["优势学科", "王牌专业", "强势专业", "排名", "软科", "校友会", "世界排名", "QS", "THE", "ARWU", "学科评估", "一流本科专业", "ESI", "双一流学科", "作物学"],
    "教学单位": ["学院", "院系", "书院", "本科教学", "计算机科学与技术学院", "网络空间安全学院", "密码学院", "国际商学院"],
    "本科招生": ["招生计划", "录取规则", "报考", "分数线", "历年分数", "多少分", "2025录取分数线", "各专业录取分数线", "河南录取分数线", "山东录取分数线", "广东录取分数线", "四川录取分数线", "海南录取分数线", "录取查询", "录取进程", "录取通知书", "投档", "调档", "志愿", "转专业", "体检限制", "选科", "中外合作办学"],
    "专业": ["专业介绍", "本科专业", "培养方向", "王牌专业", "优势专业", "最好的专业", "人工智能", "计算机", "网络空间安全", "网安", "信息安全", "密码科学与技术", "软件工程", "大数据", "法学", "农学", "海洋", "热带农业", "旅游管理"],
    "学费资助": ["学费", "收费", "住宿费", "奖学金", "助学金", "贷款", "资助", "消费", "生活费", "开销", "花销", "贵不贵"],
    "研究生": ["硕士", "博士", "学位点", "研究生院", "研究生招生", "专业目录", "招生目录", "复试线", "复试名单", "调剂信息", "报录比", "参考书目", "保研", "考研", "博士后", "导师"],
    "科研": ["研究机构", "科研平台", "重点实验室", "工程研究中心", "协同创新中心", "南繁", "热带海洋", "热带生物育种", "国家重点实验室"],
    "师资": ["教师", "老师", "教授", "人才", "院士", "博士学位教师", "高级职称", "国家级人才"],
    "国际合作": ["国际交流", "中外合作", "海外交流", "国际学生", "留学生", "孔子学院", "友好高校", "热带高校联盟"],
    "校园生活": ["食堂", "餐厅", "餐饮", "饭堂", "吃饭", "宿舍", "住宿", "独立卫浴", "独卫", "限电", "选宿舍", "军训", "开学时间", "寒暑假", "生活费", "消费", "开销", "花销", "校医院", "快递", "校园卡", "超市", "后勤", "校园网", "VPN", "邮箱", "校历", "图书馆", "开放时间", "预约座位", "网上服务大厅"],
    "校园文化": ["校训", "校徽", "校歌", "大学精神", "文化", "校风", "海大精神", "视觉形象"],
    "就业": ["就业信息", "就业率", "就业质量", "招聘", "宣讲会", "实习", "升学", "毕业去向", "职业发展", "就业指导", "好找工作", "认可度", "外省认可度", "院校对比", "广西大学", "贵州大学", "云南大学"],
    "学生体验": ["为什么选择", "最大优势", "最大不足", "学习氛围", "老师负责", "竞争激烈", "成长机会", "重新选择", "还会选择", "个人体验", "学生视角"],
}


def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_xml_tags(xml_text: str) -> str:
    xml_text = re.sub(r"<[^>]+>", " ", xml_text)
    return normalize_text(xml_text)


def is_cjk(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def tokenize(text: str, *, keep_stopwords: bool = False) -> List[str]:
    text = normalize_text(text).lower()
    tokens: List[str] = []

    for phrase, synonyms in DOMAIN_SYNONYMS.items():
        if phrase.lower() in text:
            tokens.append(phrase.lower())
        for syn in synonyms:
            if syn.lower() in text:
                tokens.append(syn.lower())

    for m in re.finditer(r"[a-zA-Z][a-zA-Z0-9_\-]{1,}|[0-9]+(?:\.[0-9]+)?", text):
        token = m.group(0).lower()
        if keep_stopwords or token not in STOPWORDS:
            tokens.append(token)

    cjk_chars = [c for c in text if is_cjk(c)]
    for n in (1, 2, 3):
        for i in range(0, max(0, len(cjk_chars) - n + 1)):
            gram = "".join(cjk_chars[i : i + n])
            if keep_stopwords or gram not in STOPWORDS:
                tokens.append(gram)

    return tokens


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    pieces = re.split(r"(?<=[。！？；;])\s*|\n+", text)
    result = [p.strip() for p in pieces if p and p.strip()]
    if len(result) <= 1 and len(text) > 300:
        result = [text[i : i + 180] for i in range(0, len(text), 180)]
    return result


def detect_heading(line: str) -> Optional[str]:
    line = line.strip()
    if not line:
        return None
    patterns = [
        r"^#{1,6}\s+(.+)$",
        r"^第[一二三四五六七八九十0-9]+[章节部分]\s*[:：、.-]?\s*(.+)$",
        r"^[一二三四五六七八九十]+[、.]\s*(.+)$",
        r"^\d+(?:\.\d+){0,4}\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, line)
        if match:
            return match.group(1).strip()[:80]
    if len(line) <= 40 and not re.search(r"[。！？；;]$", line):
        if re.search(r"(概况|简介|历史|校区|招生|专业|学科|科研|师资|文化|生活|服务|就业|来源)", line):
            return line
    return None


def expand_query(query: str) -> str:
    terms = [query]
    lowered = query.lower()
    for key, values in DOMAIN_SYNONYMS.items():
        if key.lower() in lowered or any(value.lower() in lowered for value in values):
            terms.append(key)
            terms.extend(values)
    return " ".join(dict.fromkeys(terms))
