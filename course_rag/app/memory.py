from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from course_rag.core.models import RagAnswer


PROVINCE_ALIASES = {
    "北京": "北京",
    "北京市": "北京",
    "天津": "天津",
    "天津市": "天津",
    "上海": "上海",
    "上海市": "上海",
    "重庆": "重庆",
    "重庆市": "重庆",
    "河北": "河北",
    "河北省": "河北",
    "山西": "山西",
    "山西省": "山西",
    "辽宁": "辽宁",
    "辽宁省": "辽宁",
    "吉林": "吉林",
    "吉林省": "吉林",
    "黑龙江": "黑龙江",
    "黑龙江省": "黑龙江",
    "江苏": "江苏",
    "江苏省": "江苏",
    "浙江": "浙江",
    "浙江省": "浙江",
    "安徽": "安徽",
    "安徽省": "安徽",
    "福建": "福建",
    "福建省": "福建",
    "江西": "江西",
    "江西省": "江西",
    "山东": "山东",
    "山东省": "山东",
    "河南": "河南",
    "河南省": "河南",
    "湖北": "湖北",
    "湖北省": "湖北",
    "湖南": "湖南",
    "湖南省": "湖南",
    "广东": "广东",
    "广东省": "广东",
    "海南": "海南",
    "海南省": "海南",
    "四川": "四川",
    "四川省": "四川",
    "贵州": "贵州",
    "贵州省": "贵州",
    "云南": "云南",
    "云南省": "云南",
    "陕西": "陕西",
    "陕西省": "陕西",
    "甘肃": "甘肃",
    "甘肃省": "甘肃",
    "青海": "青海",
    "青海省": "青海",
    "台湾": "台湾",
    "台湾省": "台湾",
    "内蒙古": "内蒙古",
    "广西": "广西",
    "西藏": "西藏",
    "宁夏": "宁夏",
    "新疆": "新疆",
    "香港": "香港",
    "澳门": "澳门",
}

MAJOR_ALIASES = {
    "计算机": "计算机专业",
    "计算机科学与技术": "计算机科学与技术专业",
    "软件工程": "软件工程专业",
    "人工智能": "人工智能专业",
    "网络空间安全": "网络空间安全专业",
    "网安": "网络空间安全专业",
    "密码": "密码科学与技术专业",
    "密码科学与技术": "密码科学与技术专业",
    "信息安全": "信息安全专业",
    "法学": "法学专业",
    "农学": "农学专业",
    "旅游管理": "旅游管理专业",
    "海洋科学": "海洋科学专业",
    "通信工程": "通信工程专业",
    "电子信息": "电子信息类专业",
}

CAMPUSES = {
    "海甸": "海甸校区",
    "海甸校区": "海甸校区",
    "儋州": "儋州校区",
    "儋州校区": "儋州校区",
    "观澜湖": "观澜湖校区",
    "观澜湖校区": "观澜湖校区",
    "城西": "城西教学点",
    "城西教学点": "城西教学点",
    "崖州": "崖州校区",
    "崖州校区": "崖州校区",
}

SUBJECT_ALIASES = {
    "物理类": "物理类",
    "历史类": "历史类",
    "理科": "理科",
    "文科": "文科",
    "综合改革": "综合改革",
    "普通类": "普通类",
    "艺术类": "艺术类",
    "体育类": "体育类",
    "专业组": "专业组",
}


@dataclass
class MemoryState:
    last_user_question: str = ""
    last_resolved_question: str = ""
    last_intent: str = ""
    topic: str = ""
    identity: str = ""
    province: str = ""
    subject: str = ""
    major: str = ""
    campus: str = ""
    pending_intent: str = ""


class ConversationMemory:
    """Small session memory for resolving short follow-up questions in chat mode."""

    def __init__(self) -> None:
        self.state = MemoryState()

    def clear(self) -> None:
        self.state = MemoryState()

    def observe(self, question: str) -> None:
        self._remember_slots(question)

    def resolve(self, question: str) -> str:
        q = question.strip()
        if not q:
            return q

        province = self._extract_province(q)
        subject = self._extract_alias(q, SUBJECT_ALIASES)
        major = self._extract_alias(q, MAJOR_ALIASES)
        campus = self._extract_alias(q, CAMPUSES)
        compact = self._compact(q)

        if self._is_explicit_life_question(q):
            return self._compose_school_question(q)

        if self._is_score_context() and (province or subject or major) and "海南大学" not in q and "海大" not in q:
            return self._compose_score_question(province=province, subject=subject, major=major)

        if self._is_score_context() and province and self._is_short_followup(q):
            return self._compose_score_question(province=province)

        if self._is_score_context() and major and self._is_short_followup(q):
            return self._compose_score_question(major=major)

        if self._is_score_context() and re.search(r"(物理类|历史类|理科|文科|普通类|本科批|专业组)", q):
            return self._compose_score_question(subject=subject or q)

        if re.fullmatch(r"(分数线|多少分|最低分|录取线|位次|投档线|录取分)", compact):
            return self._compose_score_question()

        if self._is_major_context() and self._is_short_followup(q):
            if re.search(r"(就业|工作|好找工作|认可度|发展)", q) and self.state.major:
                return f"海南大学{self.state.major}就业和发展怎么样"
            if re.search(r"(课程|学什么|培养|难不难|怎么样|好吗|强吗)", q) and self.state.major:
                return f"海南大学{self.state.major}怎么样"
            if major:
                return f"海南大学{major}怎么样"

        if self._is_campus_context() and self._is_short_followup(q):
            if campus and re.search(r"(宿舍|食堂|交通|周边|在哪|位置|环境|生活|怎么样|好吗)?", q):
                return f"海南大学{campus}校园生活、位置和周边怎么样"
            if re.search(r"(宿舍|食堂|交通|周边|附近|环境|生活|机场|火车站)", q):
                target = self.state.campus or "海南大学"
                return f"海南大学{target}{q}"

        if self._is_short_followup(q) and self.state.major:
            if re.search(r"(就业|分数|课程|保研|考研|老师|学院|学费|在哪)", q):
                return f"海南大学{self.state.major}{q}"

        return q

    def remember(self, user_question: str, resolved_question: str, answer: Optional[RagAnswer]) -> None:
        self._remember_slots(user_question)
        self._remember_slots(resolved_question)
        self.state.last_user_question = user_question.strip()
        self.state.last_resolved_question = resolved_question.strip()

        plan = (answer.diagnostics.get("query_plan") if answer else None) or {}
        mode = (answer.diagnostics.get("mode") if answer else None) or ""
        intent = str(plan.get("intent") or self._infer_intent(resolved_question))
        if mode == "clarification_request":
            intent = str(answer.diagnostics.get("intent") or intent)
            self.state.pending_intent = intent
        else:
            self.state.pending_intent = ""
        self.state.last_intent = intent
        self.state.topic = self._topic_from_intent(intent)

    def describe(self) -> str:
        items = []
        if self.state.identity:
            items.append(f"身份={self.state.identity}")
        if self.state.topic:
            items.append(f"话题={self.state.topic}")
        if self.state.province:
            items.append(f"省份={self.state.province}")
        if self.state.subject:
            items.append(f"科类/选科={self.state.subject}")
        if self.state.major:
            items.append(f"专业={self.state.major}")
        if self.state.campus:
            items.append(f"校区={self.state.campus}")
        if self.state.pending_intent:
            items.append(f"等待补充={self.state.pending_intent}")
        if self.state.last_resolved_question:
            items.append(f"上一问={self.state.last_resolved_question}")
        return "；".join(items) if items else "当前还没有可用的上下文记忆。"

    def profile(self) -> dict[str, str]:
        data = {
            "identity": self.state.identity,
            "province": self.state.province,
            "subject": self.state.subject,
            "major": self.state.major,
            "campus": self.state.campus,
            "topic": self.state.topic,
        }
        return {k: v for k, v in data.items() if v}

    def _is_score_context(self) -> bool:
        return (
            self.state.topic == "score"
            or self.state.last_intent == "score_reference"
            or self.state.pending_intent == "score_reference"
        )

    def _is_major_context(self) -> bool:
        return self.state.topic == "major" or self.state.last_intent == "major_advice"

    def _is_campus_context(self) -> bool:
        return self.state.topic in {"campus", "life", "surroundings"} or self.state.last_intent in {
            "campus_location",
            "campus_life",
            "campus_surroundings",
        }

    def _is_short_followup(self, question: str) -> bool:
        q = self._compact(question)
        if len(q) <= 12:
            return True
        return bool(re.search(r"(呢|那|这个|那个|它|再说|继续|还有|另外|上面|刚才|前面)", q))

    def _remember_slots(self, question: str) -> None:
        identity = self._extract_identity(question)
        province = self._extract_province(question)
        subject = self._extract_alias(question, SUBJECT_ALIASES)
        major = self._extract_alias(question, MAJOR_ALIASES)
        campus = self._extract_alias(question, CAMPUSES)
        if identity:
            self.state.identity = identity
        if province:
            self.state.province = province
        if subject:
            self.state.subject = subject
        if major:
            self.state.major = major
        if campus:
            self.state.campus = campus

    def _compose_score_question(self, province: str = "", subject: str = "", major: str = "") -> str:
        province = province or self.state.province
        subject = subject or self.state.subject
        major = major or self.state.major
        parts = ["海南大学"]
        if major:
            parts.append(major)
        if province:
            parts.append(f"在{province}")
        if subject:
            parts.append(subject)
        parts.append("录取分数线")
        return "".join(parts)

    def _compose_school_question(self, question: str) -> str:
        if "海南大学" in question or "海大" in question:
            return question
        return "海南大学" + question

    def _is_explicit_life_question(self, question: str) -> bool:
        return bool(
            re.search(
                r"(宿舍|住宿|寝室|食堂|餐厅|餐饮|饭堂|吃饭|独立卫浴|独卫|限电|空调|选宿舍|校医院|快递|校园卡|超市|校园生活|生活服务|后勤)",
                question,
            )
        )

    def _extract_alias(self, question: str, aliases: dict[str, str]) -> str:
        for raw in sorted(aliases, key=len, reverse=True):
            if raw in question:
                return aliases[raw]
        return ""

    def _extract_province(self, question: str) -> str:
        text = question.replace("海南大学", "海大").replace("海南大學", "海大")
        for raw in sorted(PROVINCE_ALIASES, key=len, reverse=True):
            if raw == "海南" and "海南省" not in text:
                if not re.search(r"(在海南|海南考生|海南录取|海南分数|面向海南|海南批次|海南专业组)", text):
                    continue
            if raw in text:
                return PROVINCE_ALIASES[raw]
        return ""

    def _extract_identity(self, question: str) -> str:
        q = self._compact(question)
        if re.search(r"(高考生|考生|报考|志愿|录取|分数线|多少分|招生计划|本科招生)", q):
            return "高考生"
        if re.search(r"(考研|研究生|硕士|博士|复试|调剂|报录比|参考书|导师)", q):
            return "考研生"
        if re.search(r"(本科生|在校生|大一|大二|大三|大四|绩点|转专业|奖学金|选课|教务|宿舍|校园网)", q):
            return "本科生"
        return ""

    def _compact(self, question: str) -> str:
        return re.sub(r"[\s？?。！，,、：:]+", "", question.strip())

    def _infer_intent(self, question: str) -> str:
        q = self._compact(question)
        if re.search(r"(分数|录取线|投档线|最低分|位次|多少分)", q):
            return "score_reference"
        if re.search(r"(专业|计算机|软件|人工智能|网安|网络空间安全|密码|法学|农学|旅游管理)", q):
            return "major_advice"
        if re.search(r"(校区|在哪|地址|交通|怎么去|海甸|儋州|观澜湖|机场|火车站)", q):
            return "campus_location"
        if re.search(r"(食堂|宿舍|图书馆|校园网|军训|开学|生活|周边|附近)", q):
            return "campus_life"
        return "general"

    def _topic_from_intent(self, intent: str) -> str:
        mapping = {
            "score_reference": "score",
            "admission_plan": "admission",
            "admission_rule": "admission",
            "major_advice": "major",
            "academic_strength": "major",
            "campus_location": "campus",
            "campus_life": "life",
            "campus_surroundings": "surroundings",
            "employment_development": "employment",
            "graduate_education": "graduate",
            "student_policy": "policy",
        }
        return mapping.get(intent, intent or "general")
