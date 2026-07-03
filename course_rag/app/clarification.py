from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from course_rag.core.models import RagAnswer


@dataclass
class ClarificationRequest:
    intent: str
    missing_slots: List[str]
    answer: str

    def to_answer(self, question: str) -> RagAnswer:
        return RagAnswer(
            question=question,
            answer=self.answer,
            citations=[],
            confidence=1.0,
            latency_ms=0.0,
            used_chunks=[],
            diagnostics={
                "mode": "clarification_request",
                "intent": self.intent,
                "missing_slots": self.missing_slots,
            },
        )


class ClarificationAdvisor:
    """Ask a targeted follow-up when a user question is too underspecified."""

    def request(self, question: str, profile: Optional[Dict[str, Any]] = None) -> Optional[ClarificationRequest]:
        profile = profile or {}
        q = self._compact(question)

        if self._is_lookup_question(q):
            return None
        if self._is_score_question(q):
            return self._score_request(question, q, profile)
        if self._is_graduate_line_question(q):
            return self._graduate_request(profile)
        if self._is_route_question(q):
            return self._route_request(q, profile)
        return None

    def _score_request(self, raw_question: str, q: str, profile: Dict[str, Any]) -> Optional[ClarificationRequest]:
        province = self._has_province(q) or bool(profile.get("province"))
        subject = self._has_subject(q) or bool(profile.get("subject"))
        major = self._has_major(q) or bool(profile.get("major"))
        year = bool(re.search(r"20\d{2}", q))

        if province and (subject or major or year):
            return None

        missing: List[str] = []
        if not province:
            missing.append("省份")
        if not subject:
            missing.append("科类/选科")
        if not major:
            missing.append("专业或专业组")

        known = []
        if profile.get("province"):
            known.append(f"省份={profile['province']}")
        if profile.get("subject"):
            known.append(f"科类/选科={profile['subject']}")
        if profile.get("major"):
            known.append(f"专业={profile['major']}")
        known_text = "，我已经记住：" + "、".join(known) if known else ""

        if not province:
            answer = (
                "这个问题需要先确认报考背景。你想查哪个省份？如果方便，也一起告诉我科类/选科、"
                "目标专业或专业组、年份，比如：“湖北省 物理类 网络空间安全 2025”。"
            )
        else:
            answer = (
                f"可以查{known_text}。为了判断得更准，还需要你补充科类/选科或目标专业，"
                "比如：“物理类 网络空间安全”或“历史类 法学”。"
            )
        return ClarificationRequest("score_reference", missing, answer)

    def _graduate_request(self, profile: Dict[str, Any]) -> Optional[ClarificationRequest]:
        if profile.get("major"):
            return None
        return ClarificationRequest(
            "graduate_education",
            ["学院/专业", "年份"],
            "研究生复试线、复试名单、调剂和参考书目都要按学院、专业和年份查。你想看哪个学院或专业？比如：“计算机学院 软件工程 2025复试线”。",
        )

    def _route_request(self, q: str, profile: Dict[str, Any]) -> Optional[ClarificationRequest]:
        if self._has_campus(q) or profile.get("campus"):
            return None
        return ClarificationRequest(
            "campus_location",
            ["校区", "出发地"],
            "去海南大学要先确认校区。你是去海甸校区、儋州校区、观澜湖校区，还是其他教学点？如果要规划路线，也告诉我你的出发地。",
        )

    def _is_score_question(self, q: str) -> bool:
        return bool(re.search(r"(分数线|多少分|最低分|录取分|录取线|投档线|位次|够不够上|能不能上)", q))

    def _is_graduate_line_question(self, q: str) -> bool:
        return bool(re.search(r"(研究生|考研|硕士|博士).*(复试线|复试名单|调剂|报录比|参考书目)", q))

    def _is_route_question(self, q: str) -> bool:
        return bool(re.search(r"(怎么去|如何去|路线|导航|到海南大学|去海南大学|去海大)", q))

    def _is_lookup_question(self, q: str) -> bool:
        return bool(re.search(r"(在哪里查|在哪查|怎么查|查询入口|入口|官网|招生网|网址|链接|网站)", q))

    def _has_province(self, q: str) -> bool:
        text = q.replace("海南大学", "海大")
        provinces = (
            "北京|天津|上海|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|"
            "广东|海南省|四川|贵州|云南|陕西|甘肃|青海|台湾|内蒙古|广西|西藏|宁夏|新疆|香港|澳门"
        )
        return bool(re.search(provinces, text))

    def _has_subject(self, q: str) -> bool:
        return bool(re.search(r"(物理类|历史类|理科|文科|综合改革|普通类|艺术类|体育类|专业组|选科)", q))

    def _has_major(self, q: str) -> bool:
        return bool(
            re.search(
                r"(计算机|软件工程|人工智能|网络空间安全|网安|密码|信息安全|法学|农学|旅游管理|海洋科学|通信工程|电子信息)",
                q,
            )
        )

    def _has_campus(self, q: str) -> bool:
        return bool(re.search(r"(海甸|儋州|观澜湖|城西|崖州|保亭)", q))

    def _compact(self, question: str) -> str:
        return re.sub(r"[\s？?。！，,、：:]+", "", question.strip())
