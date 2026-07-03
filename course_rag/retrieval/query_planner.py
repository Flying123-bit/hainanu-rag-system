from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from course_rag.core.text import expand_query, normalize_text


@dataclass
class QueryPlan:
    original_query: str
    normalized_query: str
    intent: str
    query_variants: List[str]
    required_terms: List[str] = field(default_factory=list)
    boost_terms: List[str] = field(default_factory=list)
    preferred_sources: List[str] = field(default_factory=list)
    answer_style: str = "grounded_summary"
    confidence: float = 0.0
    rationale: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "query_variants": self.query_variants,
            "required_terms": self.required_terms,
            "boost_terms": self.boost_terms,
            "preferred_sources": self.preferred_sources,
            "answer_style": self.answer_style,
            "confidence": round(self.confidence, 3),
            "rationale": self.rationale,
        }


class QueryPlanner:
    """Transparent rule-based router for the Hainan University assistant."""

    INTENT_RULES: List[Dict[str, Any]] = [
        {
            "intent": "campus_surroundings",
            "pattern": r"(周边|附近|周围|旁边|有啥|有什么|好玩|逛|商圈|公园|白沙门|生活圈|吃喝|买东西|租房|房租|租金|商场|酒店|宾馆|景点|美食)",
            "required": ["海南大学", "周边"],
            "boost": ["海甸校区", "海甸岛", "人民大道58号", "白沙门公园", "生活圈", "租房", "商场", "酒店", "景点", "美食"],
            "sources": ["89_hainanu_exact_arrival_transport_campus_map_faq", "96_hainanu_exact_dorm_food_life_safety_faq", "84_hainanu_exact_campus_dorm_canteen_life_faq", "76_hainanu_campus_transport_surroundings_deep_faq", "69_hainanu_campus_locations_and_life_decision_faq", "77_hainanu_new_student_services_daily_life_faq", "64_hainanu_practical_student_life_scenario_faq", "57_hainanu_transport_surroundings_practical_faq", "43_hainanu_campus_surroundings", "48_hainanu_admission_evaluation_mega_faq", "37_hainanu_transport_and_how_to_get_there", "34_hainanu_campus_transport_and_location_details", "25_hainanu_campuses_locations"],
            "style": "surroundings",
        },
        {
            "intent": "campus_location",
            "pattern": r"(怎么去|如何去|路线|交通|导航|到海南大学|去海南大学|去海大|在哪|哪里|哪个城市|地址|位置|校区|海甸|儋州|观澜湖|城西|崖州|保亭|人民大道|美兰区|机场|高铁|动车|火车站|车站|报到|新生入学|入学须知|报到地点)",
            "required": ["海南大学", "校区"],
            "boost": ["怎么去", "交通", "导航", "报到地点", "海口市", "美兰区", "人民大道58号", "海甸校区", "儋州校区", "观澜湖校区", "崖州校区", "城西教学点"],
            "sources": ["89_hainanu_exact_arrival_transport_campus_map_faq", "84_hainanu_exact_campus_dorm_canteen_life_faq", "76_hainanu_campus_transport_surroundings_deep_faq", "69_hainanu_campus_locations_and_life_decision_faq", "58_hainanu_official_2026_profile_answer_bank", "64_hainanu_practical_student_life_scenario_faq", "57_hainanu_transport_surroundings_practical_faq", "48_hainanu_admission_evaluation_mega_faq", "37_hainanu_transport_and_how_to_get_there", "34_hainanu_campus_transport_and_location_details", "25_hainanu_campuses_locations", "15_hainanu_official_profile_full"],
            "style": "location_paragraph",
        },
        {
            "intent": "official_portal",
            "pattern": r"(官网入口|海南大学官网|学校官网|教务系统|教务处|本科生院|研究生院官网|研究生招生官网|招生信息网官网|本科招生网|网上服务大厅|ehall|校历在哪里|校园地图怎么看|图书馆官网)",
            "required": ["官方入口"],
            "boost": ["官网", "网上服务大厅", "教务系统", "本科生院", "研究生院", "本科招生网", "图书馆", "校历", "校园地图"],
            "sources": ["88_hainanu_exact_official_services_portal_faq", "90_hainanu_exact_library_research_resource_faq", "89_hainanu_exact_arrival_transport_campus_map_faq", "73_hainanu_official_portal_navigation_2026_faq", "68_hainanu_library_learning_research_services_faq", "60_hainanu_official_services_and_student_life_guide", "52_hainanu_official_portals_and_systems", "56_hainanu_new_student_life_services_faq", "61_hainanu_graduate_2026_process_answer_bank", "53_hainanu_graduate_admission_faq"],
            "style": "portal_lookup",
        },
        {
            "intent": "student_policy",
            "pattern": r"(部属高校|归哪个部门管|直属高校|规矩|校规|规定|规则|纪律|学生手册|学生管理|课堂考勤|迟到|早退|请假|旷课|考试纪律|考试作弊|作弊|考场纪律|诚信考试|学术诚信|违纪|处分|申诉|转专业|大一可以转专业|绩点|GPA|奖助学金|奖学金|助学金|资助|勤工助学|学费补助|绿色通道|国家奖学金|保研条件|保研去向|推免条件|交换生|中外合作办学)",
            "required": ["教务政策"],
            "boost": ["学生手册", "校规校纪", "学生管理", "课堂考勤", "请假", "考试纪律", "诚信考试", "考试作弊", "学术诚信", "违纪处分", "申诉", "部省合建", "转专业", "绩点", "奖助学金", "奖学金", "助学金", "资助服务", "国家奖学金", "保研", "推免", "交换生", "中外合作办学"],
            "sources": ["104_hainanu_student_rules_precise_exam_leave_discipline_faq", "103_hainanu_student_rules_and_campus_discipline_faq", "102_hainanu_dormitory_access_curfew_management_faq", "91_hainanu_exact_student_aid_psychology_military_faq", "83_hainanu_exact_fee_transfer_policy_faq", "94_hainanu_exact_international_exchange_sino_foreign_faq", "88_hainanu_exact_official_services_portal_faq", "66_hainanu_student_affairs_aid_psychology_military_faq", "65_hainanu_admission_rules_cost_transfer_deep_faq", "71_hainanu_international_exchange_and_sino_foreign_faq", "60_hainanu_official_services_and_student_life_guide", "55_hainanu_undergraduate_policy_faq", "07_hainanu_admission_rules_2026", "10_hainanu_special_admissions_and_cooperation", "56_hainanu_new_student_life_services_faq"],
            "style": "policy_lookup",
        },
        {
            "intent": "university_recommendation",
            "pattern": r"(推荐.*海南大学|海南大学.*(推荐|值得读|值得上|值得报|建议报|适合我|适合什么样的人|适合哪些人|真实评价|怎么样|好不好|好吗|评价|强吗)|海大.*(推荐|值得读|值得上|值得报|建议报|适合我|适合什么样的人|适合哪些人|真实评价|怎么样|好不好|好吗|评价|强吗)|你觉得海南大学)",
            "required": ["海南大学"],
            "boost": ["双一流", "部省合建", "211工程", "海南自由贸易港", "学科实力", "专业", "科研", "就业", "校区"],
            "sources": ["81_hainanu_exact_level_rank_identity_faq", "93_hainanu_exact_research_platform_subject_strength_faq", "95_hainanu_exact_employment_ftp_industry_scenario_faq", "87_hainanu_exact_employment_reputation_development_faq", "80_hainanu_follow_up_context_answer_bank", "79_hainanu_ranking_reputation_comparison_reasonable_faq", "75_hainanu_advantage_disciplines_subject_clusters_faq", "70_hainanu_major_selection_persona_answer_bank", "58_hainanu_official_2026_profile_answer_bank", "62_hainanu_major_college_direction_map", "48_hainanu_admission_evaluation_mega_faq", "36_hainanu_application_reasons_and_fit", "15_hainanu_official_profile_full", "26_hainanu_academic_strengths_rankings", "22_hainanu_admission_major_landscape", "28_hainanu_employment_and_development", "25_hainanu_campuses_locations"],
            "style": "recommendation",
        },
        {
            "intent": "student_perspective",
            "pattern": r"(为什么.*选择.*海南大学|为什么.*选择.*海大|最大优势|最大不足|学习氛围|老师负责|竞争激烈|参加过哪些科研|参加过哪些竞赛|成长机会|最大改变|重新选择|还会选择|个人体验|读书.*改变|当初选择)",
            "required": ["学生视角"],
            "boost": ["为什么选择", "最大优势", "最大不足", "学习氛围", "老师负责", "竞争激烈", "成长机会", "重新选择"],
            "sources": ["42_hainanu_student_perspective_faq", "36_hainanu_application_reasons_and_fit", "41_hainanu_faq_development_opportunities"],
            "style": "student_perspective",
        },
        {
            "intent": "university_overview",
            "pattern": r"(介绍.*海南大学|海南大学.*(介绍|简介|概况|基本情况|办学层次|什么学校|有什么特点|特点|特色|优势|亮点|辨识度|985|211|双一流|重点大学|一本|公办|民办|档次|全国排名|排名多少)|海大.*(介绍|简介|概况|特点|特色|优势|亮点|985|211|双一流|一本|公办|档次|排名))",
            "required": ["海南大学"],
            "boost": ["综合性重点大学", "双一流", "部省合建", "211工程", "海南自由贸易港", "热带农业", "热带海洋", "数智技术", "书院制", "学生规模", "学院", "本科专业", "科研平台"],
            "sources": ["101_hainanu_university_features_characteristics_faq", "81_hainanu_exact_level_rank_identity_faq", "93_hainanu_exact_research_platform_subject_strength_faq", "75_hainanu_advantage_disciplines_subject_clusters_faq", "79_hainanu_ranking_reputation_comparison_reasonable_faq", "58_hainanu_official_2026_profile_answer_bank", "48_hainanu_admission_evaluation_mega_faq", "44_hainanu_level_rank_public_batch_faq", "15_hainanu_official_profile_full", "13_hainanu_university_overview", "16_hainanu_digital_facts"],
            "style": "overview_paragraph",
        },
        {
            "intent": "academic_strength",
            "pattern": r"(实力|排名|软科|校友会|世界排名|QS|THE|ARWU|学科|学科评估|王牌专业|优势专业|强势专业|双一流学科|一流本科|ESI|专业强|哪个专业好|值得报的专业|最好的专业)",
            "required": ["海南大学", "学科实力"],
            "boost": ["软科", "校友会", "ESI", "国家级一流本科专业", "植物与动物科学", "农业科学", "海洋", "热带农业", "计算机", "信息安全"],
            "sources": ["93_hainanu_exact_research_platform_subject_strength_faq", "81_hainanu_exact_level_rank_identity_faq", "86_hainanu_exact_research_competition_graduate_faq", "75_hainanu_advantage_disciplines_subject_clusters_faq", "79_hainanu_ranking_reputation_comparison_reasonable_faq", "78_hainanu_research_platforms_competitions_2026_faq", "63_hainanu_research_competition_innovation_faq", "62_hainanu_major_college_direction_map", "58_hainanu_official_2026_profile_answer_bank", "54_hainanu_academic_rank_discipline_faq", "48_hainanu_admission_evaluation_mega_faq", "46_hainanu_major_strength_faq", "26_hainanu_academic_strengths_rankings", "16_hainanu_digital_facts", "19_hainanu_research_platforms_and_disciplines", "22_hainanu_admission_major_landscape"],
            "style": "academic_summary",
        },
        {
            "intent": "university_history",
            "pattern": r"(历史|沿革|建校|创办|合并|211|双一流|部省合建|华南热带农业大学|原海南大学|热作两院)",
            "required": ["历史沿革"],
            "boost": ["1958", "1983", "2007", "2008", "2017", "2018", "2022", "华南热带农业大学", "原海南大学"],
            "sources": ["58_hainanu_official_2026_profile_answer_bank", "17_hainanu_history_development", "15_hainanu_official_profile_full"],
            "style": "timeline_summary",
        },
        {
            "intent": "university_numbers",
            "pattern": r"(数字海大|数据|多少人|占地|校园面积|多少亩|建筑面积|学生数|本科生|研究生|博士点|硕士点|博士后|学院数量|书院|本科专业数量|图书|馆藏)",
            "required": ["数字海大"],
            "boost": ["9382亩", "46328人", "35个学院", "16个书院", "78个本科专业", "博士点", "硕士点"],
            "sources": ["97_hainanu_residential_colleges_distribution_faq", "98_hainanu_residential_college_system_double_college_faq", "58_hainanu_official_2026_profile_answer_bank", "48_hainanu_admission_evaluation_mega_faq", "16_hainanu_digital_facts", "15_hainanu_official_profile_full"],
            "style": "data_summary",
        },
        {
            "intent": "teaching_units",
            "pattern": r"(有哪些学院|学院有哪些|教学单位|院系|书院|书院制|双院协同|学生社区|书院分布|书院归属|书院官网|书院入口|计算机学院|网络空间安全学院|密码学院|信息与通信|国际商学院|学院专业)",
            "required": ["教学单位"],
            "boost": ["35个学院", "16个书院", "书院制", "双院协同", "学生社区", "海甸校区", "观澜湖校区", "儋州校区", "崖州校区", "计算机科学与技术学院", "网络空间安全学院", "密码学院", "信息与通信工程学院", "国际商学院"],
            "sources": ["97_hainanu_residential_colleges_distribution_faq", "100_hainanu_residential_colleges_question_bank", "98_hainanu_residential_college_system_double_college_faq", "99_hainanu_residential_colleges_official_sites_services_faq", "92_hainanu_exact_college_academy_major_selection_faq", "62_hainanu_major_college_direction_map", "18_hainanu_teaching_units_and_colleges", "09_hainanu_colleges_majors_admission", "22_hainanu_admission_major_landscape"],
            "style": "unit_overview",
        },
        {
            "intent": "major_advice",
            "pattern": r"(专业|有哪些专业|人工智能|计算机|网络空间|网安|密码|软件|大数据|信息安全|智能科学|电子信息|通信工程|海洋|热带农业|农学|旅游管理|法学|报什么专业|专业介绍|适合.*专业|专业怎么样|最好的专业)",
            "required": ["专业"],
            "boost": ["人工智能", "计算机科学与技术", "信息安全", "密码科学与技术", "网络空间安全", "软件工程", "海洋科学", "热带农林", "农学", "旅游管理", "法学", "海南自由贸易港"],
            "sources": ["92_hainanu_exact_college_academy_major_selection_faq", "85_hainanu_exact_major_cyber_cs_ai_faq", "93_hainanu_exact_research_platform_subject_strength_faq", "74_hainanu_cyber_ai_cs_major_deep_faq", "70_hainanu_major_selection_persona_answer_bank", "75_hainanu_advantage_disciplines_subject_clusters_faq", "72_hainanu_application_decision_tree_faq", "62_hainanu_major_college_direction_map", "63_hainanu_research_competition_innovation_faq", "48_hainanu_admission_evaluation_mega_faq", "46_hainanu_major_strength_faq", "22_hainanu_admission_major_landscape", "09_hainanu_colleges_majors_admission", "26_hainanu_academic_strengths_rankings"],
            "style": "major_guidance",
        },
        {
            "intent": "admission_plan",
            "pattern": r"(招生计划|招多少|招生人数|计划人数|分省|分省分专业|报考计划|招生章程|招生简章|招生信息网|录取查询|录取进程|录取结果|咨询电话|招生电话)",
            "required": ["招生计划"],
            "boost": ["2026年", "分省分专业", "招生信息网", "计划人数", "录取查询", "录取进程", "省级招生考试机构"],
            "sources": ["82_hainanu_exact_admission_score_plan_faq", "72_hainanu_application_decision_tree_faq", "65_hainanu_admission_rules_cost_transfer_deep_faq", "59_hainanu_2026_undergraduate_application_practical_guide", "32_hainanu_admission_scores_and_query_faq", "06_hainanu_2026_undergraduate_admissions", "23_hainanu_undergraduate_admission_channels", "07_hainanu_admission_rules_2026"],
            "style": "policy_lookup",
        },
        {
            "intent": "score_reference",
            "pattern": r"(多少分|分数线|历年分数|录取分|位次|最低分|投档线|几分能上|能不能上|够不够上海南大学|2025录取分数线|各专业录取分数线|河南录取分数线|山东录取分数线|广东录取分数线|四川录取分数线|海南录取分数线)",
            "required": ["历年分数"],
            "boost": ["历年分数", "2025", "河南", "山东", "广东", "四川", "海南", "位次", "招生计划", "省级招生考试机构", "专业组", "批次"],
            "sources": ["82_hainanu_exact_admission_score_plan_faq", "80_hainanu_follow_up_context_answer_bank", "72_hainanu_application_decision_tree_faq", "59_hainanu_2026_undergraduate_application_practical_guide", "48_hainanu_admission_evaluation_mega_faq", "45_hainanu_scores_admission_provinces_faq", "32_hainanu_admission_scores_and_query_faq", "23_hainanu_undergraduate_admission_channels", "06_hainanu_2026_undergraduate_admissions"],
            "style": "score_reference",
        },
        {
            "intent": "admission_rule",
            "pattern": r"(录取|调档|投档|志愿|专业级差|分数优先|体检限制|色盲|色弱|转专业|退档|外语语种|选科|选考科目|物理化学)",
            "required": ["录取规则"],
            "boost": ["调档比例", "分数优先", "遵循志愿", "专业级差", "体检", "转专业", "选考科目"],
            "sources": ["83_hainanu_exact_fee_transfer_policy_faq", "65_hainanu_admission_rules_cost_transfer_deep_faq", "72_hainanu_application_decision_tree_faq", "33_hainanu_subjects_physical_limits_and_transfer", "07_hainanu_admission_rules_2026", "10_hainanu_special_admissions_and_cooperation"],
            "style": "rule_explanation",
        },
        {
            "intent": "fee_aid",
            "pattern": r"(学费|收费|住宿费|奖助学金|资助|奖学金|助学金|勤工助学|学费补助|绿色通道|贷款|补助|中外合作.*多少钱|消费|生活费|花销|开销|贵不贵|一个月多少钱|月消费|生活成本)",
            "required": ["学费", "消费"],
            "boost": ["住宿费", "生活费", "日常消费", "奖助学金", "资助", "资助服务", "奖学金", "助学贷款", "勤工助学", "中外合作办学", "软件工程NIIT"],
            "sources": ["83_hainanu_exact_fee_transfer_policy_faq", "91_hainanu_exact_student_aid_psychology_military_faq", "96_hainanu_exact_dorm_food_life_safety_faq", "65_hainanu_admission_rules_cost_transfer_deep_faq", "66_hainanu_student_affairs_aid_psychology_military_faq", "77_hainanu_new_student_services_daily_life_faq", "59_hainanu_2026_undergraduate_application_practical_guide", "64_hainanu_practical_student_life_scenario_faq", "48_hainanu_admission_evaluation_mega_faq", "31_hainanu_cost_and_consumption", "08_hainanu_fees_aid_2026", "35_hainanu_student_life_faq", "23_hainanu_undergraduate_admission_channels"],
            "style": "fact_list",
        },
        {
            "intent": "campus_life",
            "pattern": r"(食堂|餐厅|餐饮|饭堂|吃饭|宿舍|住宿|宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|请假|宿舍管理|宿管|独立卫浴|独卫|限电|空调|选宿舍|校医院|快递|校园卡|超市|校园生活|生活服务|图书馆|开放时间|预约座位|座位预约|馆藏|校园网|VPN|邮箱|校历|网上服务大厅|后勤|新生报到|入学手续|军训|开学|开学时间|什么时候开学|啥时候开学|几号开学|哪天开学|返校|注册|开学注册|报到时间|录取通知书|寒暑假|寒假|暑假|放假|校园消费|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤|离海|海边|夏天|特别热|台风|旅游氛围|市区|交通方便|生活成本)",
            "required": ["校园生活"],
            "boost": ["食堂", "住宿", "宵禁", "门禁", "晚归", "归寝", "查寝", "外宿", "宿舍管理", "开学", "返校", "注册", "校历", "寒暑假", "军训", "录取通知书", "宿舍分配", "后勤", "图书馆", "预约座位", "网上服务大厅", "校园网", "VPN", "邮箱", "校园卡", "服务", "新生入学", "海边", "台风", "热带气候"],
            "sources": ["107_hainanu_school_calendar_opening_return_registration_faq", "106_hainanu_dorm_power_bathroom_facilities_faq", "102_hainanu_dormitory_access_curfew_management_faq", "96_hainanu_exact_dorm_food_life_safety_faq", "91_hainanu_exact_student_aid_psychology_military_faq", "97_hainanu_residential_colleges_distribution_faq", "98_hainanu_residential_college_system_double_college_faq", "90_hainanu_exact_library_research_resource_faq", "89_hainanu_exact_arrival_transport_campus_map_faq", "84_hainanu_exact_campus_dorm_canteen_life_faq", "77_hainanu_new_student_services_daily_life_faq", "76_hainanu_campus_transport_surroundings_deep_faq", "69_hainanu_campus_locations_and_life_decision_faq", "68_hainanu_library_learning_research_services_faq", "66_hainanu_student_affairs_aid_psychology_military_faq", "64_hainanu_practical_student_life_scenario_faq", "60_hainanu_official_services_and_student_life_guide", "56_hainanu_new_student_life_services_faq", "52_hainanu_official_portals_and_systems", "48_hainanu_admission_evaluation_mega_faq", "40_hainanu_faq_geography_life_climate", "35_hainanu_student_life_faq", "14_hainanu_campus_life_canteen", "24_hainanu_campus_services_and_library", "29_hainanu_student_services_life", "25_hainanu_campuses_locations"],
            "style": "service_lookup",
        },
        {
            "intent": "culture_identity",
            "pattern": r"(校训|校徽|校歌|大学精神|海大精神|校园文化|校风|视觉形象|文化标识)",
            "required": ["校园文化"],
            "boost": ["海纳百川 大道致远", "校训", "校徽", "大学精神", "校园文化"],
            "sources": ["27_hainanu_culture_identity", "15_hainanu_official_profile_full"],
            "style": "culture_summary",
        },
        {
            "intent": "graduate_education",
            "pattern": r"(研究生|硕士|博士|学位点|博士后|研究生院|保研|考研|读研|专硕|学硕|专业目录|招生目录|复试线|复试名单|复试方案|报录比|参考书目|考试大纲|调剂信息|调剂)",
            "required": ["研究生"],
            "boost": ["研究生院", "专业目录", "复试线", "复试名单", "报录比", "参考书目", "调剂", "一级学科博士点", "一级学科硕士点"],
            "sources": ["86_hainanu_exact_research_competition_graduate_faq", "93_hainanu_exact_research_platform_subject_strength_faq", "88_hainanu_exact_official_services_portal_faq", "61_hainanu_graduate_2026_process_answer_bank", "53_hainanu_graduate_admission_faq", "39_hainanu_faq_professional_learning_research", "30_hainanu_graduate_education", "58_hainanu_official_2026_profile_answer_bank", "16_hainanu_digital_facts", "15_hainanu_official_profile_full"],
            "style": "graduate_summary",
        },
        {
            "intent": "mentor_lookup",
            "pattern": r"(导师名单|导师队伍|导师介绍|导师方向|研究方向|研究生导师|硕士导师|博士导师|有哪些导师|哪些导师|导师怎么联系|导师联系方式|导师管理|师资队伍|教师团队|导师)",
            "required": ["导师查询"],
            "boost": ["导师", "导师名单", "导师管理", "师资队伍", "教师团队", "研究方向", "研究生院", "招生目录", "学院官网", "网络空间安全学院", "密码学院"],
            "sources": ["108_hainanu_mentor_faculty_lookup_faq", "61_hainanu_graduate_2026_process_answer_bank", "53_hainanu_graduate_admission_faq", "20_hainanu_faculty_and_talent", "18_hainanu_teaching_units_and_colleges", "92_hainanu_exact_college_academy_major_selection_faq"],
            "style": "mentor_lookup",
        },
        {
            "intent": "employment_development",
            "pattern": r"(就业|就业率|就业质量|招聘|宣讲会|实习|升学|毕业去向|职业发展|就业指导|好找工作|就业怎么样|毕业好找工作|认可度|外省认可度|自贸港|自由贸易港|北上广深|企业合作|华南地区|全国认可|留在海南|出国深造)",
            "required": ["就业"],
            "boost": ["就业率", "就业信息网", "就业指导", "招聘", "宣讲会", "升学", "毕业去向", "海南自由贸易港", "北上广深", "认可度", "国际交流"],
            "sources": ["95_hainanu_exact_employment_ftp_industry_scenario_faq", "87_hainanu_exact_employment_reputation_development_faq", "67_hainanu_employment_internship_career_faq", "79_hainanu_ranking_reputation_comparison_reasonable_faq", "60_hainanu_official_services_and_student_life_guide", "64_hainanu_practical_student_life_scenario_faq", "58_hainanu_official_2026_profile_answer_bank", "48_hainanu_admission_evaluation_mega_faq", "47_hainanu_employment_reputation_comparison_faq", "41_hainanu_faq_development_opportunities", "28_hainanu_employment_and_development", "26_hainanu_academic_strengths_rankings", "22_hainanu_admission_major_landscape"],
            "style": "employment_summary",
        },
        {
            "intent": "college_comparison",
            "pattern": r"(和广西大学哪个好|和贵州大学哪个好|和云南大学哪个好|广西大学.*海南大学|贵州大学.*海南大学|云南大学.*海南大学|海南大学.*广西大学|海南大学.*贵州大学|海南大学.*云南大学)",
            "required": ["院校对比"],
            "boost": ["广西大学", "贵州大学", "云南大学", "211", "双一流", "专业", "城市", "就业区域"],
            "sources": ["49_hainanu_vs_guangxi_university", "50_hainanu_vs_guizhou_university", "51_hainanu_vs_yunnan_university", "48_hainanu_admission_evaluation_mega_faq", "47_hainanu_employment_reputation_comparison_faq", "44_hainanu_level_rank_public_batch_faq", "46_hainanu_major_strength_faq"],
            "style": "college_comparison",
        },
        {
            "intent": "research_innovation",
            "pattern": r"(科研|本科生科研|科研支持|竞赛机会|学科竞赛|研究机构|科研机构|实验室|重点实验室|工程研究中心|协同创新中心|创新中心|南繁|热带海洋|热带生物育种|国家重点实验室)",
            "required": ["科研"],
            "boost": ["全国重点实验室", "省部共建", "国家级平台", "南繁", "热带海洋", "热带生物育种", "科研平台", "本科生科研", "竞赛机会"],
            "sources": ["93_hainanu_exact_research_platform_subject_strength_faq", "86_hainanu_exact_research_competition_graduate_faq", "78_hainanu_research_platforms_competitions_2026_faq", "75_hainanu_advantage_disciplines_subject_clusters_faq", "63_hainanu_research_competition_innovation_faq", "58_hainanu_official_2026_profile_answer_bank", "39_hainanu_faq_professional_learning_research", "19_hainanu_research_platforms_and_disciplines", "26_hainanu_academic_strengths_rankings", "16_hainanu_digital_facts"],
            "style": "research_summary",
        },
        {
            "intent": "faculty_talent",
            "pattern": r"(师资|教师|老师|教授|人才|院士|博士学位教师|高级职称|黄大年|国家级人才)",
            "required": ["师资"],
            "boost": ["专任教师", "国家级人才", "高级职称", "博士学位", "院士", "黄大年式教师团队"],
            "sources": ["58_hainanu_official_2026_profile_answer_bank", "20_hainanu_faculty_and_talent", "16_hainanu_digital_facts"],
            "style": "faculty_summary",
        },
        {
            "intent": "international_cooperation",
            "pattern": r"(国际合作|国际交流|中外合作|海外交流|国际学生|留学生|孔子学院|热带高校联盟|友好高校|国际顾问)",
            "required": ["国际合作"],
            "boost": ["294所", "54个国家和地区", "国际学生", "孔子学院", "中外合作办学", "热带高校联盟"],
            "sources": ["94_hainanu_exact_international_exchange_sino_foreign_faq", "71_hainanu_international_exchange_and_sino_foreign_faq", "58_hainanu_official_2026_profile_answer_bank", "21_hainanu_international_cooperation", "10_hainanu_special_admissions_and_cooperation"],
            "style": "international_summary",
        },
    ]

    def plan(self, question: str) -> QueryPlan:
        normalized = normalize_text(question)
        matched = [rule for rule in self.INTENT_RULES if re.search(rule["pattern"], normalized, re.IGNORECASE)]

        if matched:
            rule = self._select_rule(normalized, matched)
            confidence = min(0.95, 0.68 + 0.08 * len(matched))
            rationale = [f"matched:{rule['intent']}" for rule in matched]
        else:
            rule = {
                "intent": "general_hainanu",
                "required": ["海南大学"],
                "boost": ["海南大学", "学校概况", "校区", "学院", "招生", "专业", "科研", "校园生活"],
                "sources": [],
                "style": "grounded_summary",
            }
            confidence = 0.45
            rationale = ["fallback:general_hainanu"]

        return QueryPlan(
            original_query=question,
            normalized_query=normalized,
            intent=rule["intent"],
            query_variants=self._build_variants(normalized, rule),
            required_terms=list(rule["required"]),
            boost_terms=list(rule["boost"]),
            preferred_sources=list(rule["sources"]),
            answer_style=rule["style"],
            confidence=confidence,
            rationale=rationale,
        )

    def _select_rule(self, normalized: str, matched: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_intent = {rule["intent"]: rule for rule in matched}
        if re.search(r"(导师名单|导师队伍|导师介绍|导师方向|研究方向|研究生导师|硕士导师|博士导师|有哪些导师|哪些导师|导师怎么联系|导师联系方式|导师管理|师资队伍|教师团队|导师)", normalized) and "mentor_lookup" in by_intent:
            return by_intent["mentor_lookup"]
        if re.search(r"(书院|书院制|双院协同|学生社区)", normalized) and "teaching_units" in by_intent:
            return by_intent["teaching_units"]
        if re.search(r"(官网入口|教务系统|研究生院官网|招生信息网官网|本科招生网|网上服务大厅|校历在哪里|校园地图怎么看|图书馆官网)", normalized) and "official_portal" in by_intent:
            return by_intent["official_portal"]
        if re.search(r"(就业信息|就业资讯|招聘|宣讲会|双选会|实习信息|毕业去向|就业率).*(哪里|在哪|入口|官网|怎么查|怎么看|查询)", normalized) and "employment_development" in by_intent:
            return by_intent["employment_development"]
        if re.search(r"(奖助学金|奖学金|助学金|资助|勤工助学|学费补助|绿色通道).*(哪里|在哪|入口|官网|怎么查|怎么看|查询)", normalized) and "student_policy" in by_intent:
            return by_intent["student_policy"]
        if re.search(r"(规矩|校规|规定|规则|纪律|学生手册|学生管理|课堂考勤|迟到|早退|请假|旷课|考试纪律|考试作弊|作弊|考场纪律|诚信考试|学术诚信|违纪|处分|申诉)", normalized) and "student_policy" in by_intent:
            return by_intent["student_policy"]
        if re.search(r"(学费|收费|多少钱|费用|住宿费|生活费|消费|花销|奖学金|助学金|中外合作.*钱|中外合作.*贵)", normalized) and "fee_aid" in by_intent:
            return by_intent["fee_aid"]
        if re.search(r"(部属高校|归哪个部门管|转专业|绩点|GPA|奖助学金|奖学金|助学金|资助|国家奖学金|保研条件|保研去向|交换生|中外合作办学)", normalized, re.IGNORECASE) and "student_policy" in by_intent:
            return by_intent["student_policy"]
        if re.search(r"(广西大学|贵州大学|云南大学|哪个好)", normalized) and "college_comparison" in by_intent:
            return by_intent["college_comparison"]
        if re.search(r"(双一流学科|学科评估|世界排名|软科|校友会)", normalized, re.IGNORECASE) and "academic_strength" in by_intent:
            return by_intent["academic_strength"]
        if re.search(r"(985|211|双一流|一本|公办|民办|档次|全国排名|排名多少|重点大学)", normalized) and "university_overview" in by_intent:
            return by_intent["university_overview"]
        if re.search(r"(特点|特色|优势|亮点|辨识度|有什么特点)", normalized) and "university_overview" in by_intent:
            return by_intent["university_overview"]
        if re.search(r"(录取查询|录取进程|录取结果|查录取)", normalized) and "admission_plan" in by_intent:
            return by_intent["admission_plan"]
        if re.search(r"(宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|宿舍管理|宿管|开学|什么时候开学|啥时候开学|几号开学|哪天开学|返校|注册|寒暑假|寒假|暑假|放假|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤)", normalized) and "campus_life" in by_intent:
            return by_intent["campus_life"]
        if re.search(r"(周边|附近|周围|旁边|有啥|有什么|好玩|逛|商圈|公园|白沙门|生活圈|租房|房租|租金|商场|酒店|宾馆|景点|美食)", normalized) and "campus_surroundings" in by_intent:
            return by_intent["campus_surroundings"]
        if re.search(r"(怎么去|如何去|路线|交通|导航|报到|新生入学|入学须知|哪个校区)", normalized) and "campus_location" in by_intent:
            return by_intent["campus_location"]
        if re.search(r"(多少分|分数线|历年分数|录取分|位次|最低分|投档线|几分能上|河南|山东|广东|四川|海南|2025)", normalized) and "score_reference" in by_intent:
            return by_intent["score_reference"]
        if re.search(r"(色弱|色盲|色觉|体检|选科|选考|转专业)", normalized) and "admission_rule" in by_intent:
            return by_intent["admission_rule"]
        priority = [
            "official_portal",
            "student_policy",
            "college_comparison",
            "campus_surroundings",
            "campus_life",
            "fee_aid",
            "score_reference",
            "admission_rule",
            "admission_plan",
            "teaching_units",
            "campus_location",
            "culture_identity",
            "mentor_lookup",
            "graduate_education",
            "employment_development",
            "academic_strength",
            "major_advice",
            "research_innovation",
            "faculty_talent",
            "international_cooperation",
            "student_perspective",
            "university_history",
            "university_numbers",
            "university_recommendation",
            "university_overview",
        ]
        for intent in priority:
            if intent in by_intent:
                return by_intent[intent]
        return matched[0]

    def _build_variants(self, normalized: str, rule: Dict[str, Any]) -> List[str]:
        variants = [normalized, expand_query(normalized)]
        if rule["boost"]:
            variants.append(" ".join([normalized, *rule["boost"]]))
        if rule["required"]:
            variants.append(" ".join([*rule["required"], normalized]))
        if "海南大学" not in normalized and "海大" not in normalized:
            variants.append("海南大学 " + normalized)

        compact: List[str] = []
        seen = set()
        for item in variants:
            item = normalize_text(item)
            if item and item not in seen:
                compact.append(item)
                seen.add(item)
        return compact[:5]
