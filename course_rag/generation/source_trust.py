from __future__ import annotations

import re
from typing import Any, Dict


def classify_source_trust(title: str, section: str, source_uri: str, metadata: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Classify evidence credibility for explainable RAG answers."""

    metadata = metadata or {}
    haystack = " ".join([title, section, source_uri, str(metadata)]).lower()

    official_profile = [
        r"official_profile",
        r"official_2026_profile",
        r"official_services",
        r"official_portal_navigation",
        r"exact_level_rank_identity",
        r"exact_campus_dorm_canteen_life",
        r"exact_major_cyber_cs_ai",
        r"exact_research_competition_graduate",
        r"exact_employment_reputation_development",
        r"exact_official_services_portal",
        r"exact_arrival_transport_campus_map",
        r"exact_library_research_resource",
        r"exact_student_aid_psychology_military",
        r"exact_college_academy_major_selection",
        r"exact_research_platform_subject_strength",
        r"exact_international_exchange_sino_foreign",
        r"exact_employment_ftp_industry_scenario",
        r"exact_dorm_food_life_safety",
        r"residential_colleges_distribution",
        r"residential_college_system",
        r"residential_colleges_official_sites",
        r"residential_colleges_question_bank",
        r"university_features_characteristics",
        r"advantage_disciplines",
        r"digital_facts",
        r"culture_identity",
        r"official_portals",
        r"history_development",
        r"teaching_units",
        r"faculty_and_talent",
        r"research_platforms",
        r"research_competition",
        r"research_platforms_competitions",
        r"library_learning",
        r"student_affairs",
        r"employment_internship",
        r"international_exchange",
        r"hainanu\.edu\.cn",
        r"海南大学官网",
        r"数字海大",
        r"学校简介",
        r"官方入口",
        r"校园服务入口",
        r"服务入口",
        r"图书馆",
        r"本科生院",
        r"学生工作部",
        r"就业资讯网",
        r"是否重点大学",
        r"211",
        r"双一流",
        r"学校层次",
        r"公办还是民办",
    ]
    admission_or_academic_official = [
        r"undergraduate_admission",
        r"admission_rules",
        r"admission_scores",
        r"admission_evaluation",
        r"scores_admission",
        r"admission_channels",
        r"fees_aid",
        r"graduate_admission",
        r"graduate_education",
        r"student_policy",
        r"cyber_ai_cs_major",
        r"本科招生",
        r"招生章程",
        r"招生信息网",
        r"历年分数",
        r"录取分数线",
        r"录取分数",
        r"分数查询",
        r"研究生院",
        r"研究生招生",
        r"本科生院",
        r"教务系统",
        r"undergraduate_application",
        r"admission_rules_cost_transfer",
        r"exact_admission_score_plan",
        r"exact_fee_transfer_policy",
        r"application_decision",
        r"研究生招生流程",
        r"graduate_2026_process",
        r"招生咨询方式",
    ]
    reference_public = [
        r"rank",
        r"ranking",
        r"学科评估",
        r"软科",
        r"校友会",
        r"qs",
        r"the",
        r"arwu",
        r"world",
        r"对比",
        r"认可度",
        r"comparison",
        r"ranking_reputation",
        r"major_selection_persona",
    ]
    inferred_or_experience = [
        r"student_perspective",
        r"application_reasons",
        r"recommendation",
        r"surroundings",
        r"life",
        r"student_life",
        r"practical_student",
        r"campus_transport_surroundings",
        r"new_student_services_daily_life",
        r"follow_up_context",
        r"生活成本",
        r"附近",
        r"租房",
        r"美食",
        r"真实评价",
        r"学生视角",
        r"建议",
    ]

    if _any(official_profile, haystack):
        return _trust("官网信息", "最高可信", 0.96, "学校官网、官方校情或官方公共入口类资料")
    if _any(admission_or_academic_official, haystack):
        return _trust("招生网/研究生院", "高可信", 0.9, "本科招生、研究生院、本科生院或教务政策类资料")
    if _any(reference_public, haystack):
        return _trust("公开排名/第三方平台", "参考可信", 0.72, "排名、学科评估、院校对比或公开参考信息")
    if _any(inferred_or_experience, haystack):
        return _trust("推测性回答", "低可信", 0.48, "生活经验、报考建议、周边信息或推断性资料")
    return _trust("校内整理资料", "参考可信", 0.68, "知识库整理材料，需结合原始官方来源核对")


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _trust(source_type: str, level: str, score: float, reason: str) -> Dict[str, Any]:
    return {
        "trust_type": source_type,
        "trust_level": level,
        "trust_label": f"{source_type}-{level}",
        "trust_score": score,
        "trust_reason": reason,
    }
