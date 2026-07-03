from __future__ import annotations

import re
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from course_rag.core.models import RagAnswer, SearchHit, stable_hash
from course_rag.core.text import expand_query, split_sentences, tokenize
from course_rag.generation.clients import OpenAIChatClient
from course_rag.generation.source_trust import classify_source_trust


class GroundedAnswerGenerator:
    def __init__(self, llm: Optional[OpenAIChatClient] = None) -> None:
        self.llm = llm

    def answer(self, question: str, hits: Sequence[SearchHit]) -> RagAnswer:
        start = time.perf_counter()
        if not hits:
            return RagAnswer(
                question=question,
                answer="我现在没有检索到足够相关的海南大学公开资料，可以换成更具体的问题，比如校区、专业、招生、学费、科研、师资或校园生活。",
                citations=[],
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                used_chunks=[],
                diagnostics={"mode": "empty"},
            )

        unsupported = self._unsupported_precise_answer(question)
        if unsupported:
            return RagAnswer(
                question=question,
                answer=unsupported,
                citations=[],
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                used_chunks=list(hits),
                diagnostics={
                    "mode": "unsupported_precision_guard",
                    "reason": "missing_official_specific_statistic",
                },
            )

        citations = self._build_citations(hits)
        if self.llm:
            try:
                answer_text = self._llm_answer(question, hits)
                mode = "llm"
            except Exception as exc:
                answer_text = self._extractive_answer(question, hits)
                mode = f"extractive_fallback:{exc}"
        else:
            answer_text = self._extractive_answer(question, hits)
            mode = "extractive"

        answer_text = self._ensure_citations(answer_text, citations)
        grounding = self._grounding_score(answer_text, hits)
        retrieval_conf = statistics.mean([min(1.0, max(0.0, h.rerank_score)) for h in hits[: min(3, len(hits))]])
        trust_conf = statistics.mean([c.get("trust_score", 0.68) for c in citations[: min(3, len(citations))]])
        confidence = round(0.5 * retrieval_conf + 0.32 * grounding + 0.18 * trust_conf, 3)
        return RagAnswer(
            question=question,
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            latency_ms=(time.perf_counter() - start) * 1000,
            used_chunks=list(hits),
            diagnostics={
                "mode": mode,
                "grounding_score": round(grounding, 3),
                "retrieval_confidence": round(retrieval_conf, 3),
                "source_trust_confidence": round(trust_conf, 3),
                "source_trust": [
                    {
                        "id": c["id"],
                        "trust_label": c.get("trust_label"),
                        "trust_score": c.get("trust_score"),
                        "trust_reason": c.get("trust_reason"),
                    }
                    for c in citations[:5]
                ],
            },
        )

    def _unsupported_precise_answer(self, question: str) -> Optional[str]:
        q = re.sub(r"\s+", "", question)
        if re.search(r"(男女|男生|女生|性别|女男).*(比例|占比|人数|数量|多少)|在校本科生男女比例|本科生男女比例", q):
            return (
                "当前知识库没有收录海南大学在校本科生男女比例、男生人数或女生人数的官方统计数据，"
                "所以不能用全日制学生总数、本科生人数或个别学院情况来推算。更稳妥的做法是查询海南大学信息公开、"
                "学校统计年鉴、学生工作部、本科生院或学院公开数据；如果你把官方统计表导入知识库，我就可以基于该表回答。"
            )
        if re.search(r"(具体|准确|精确|完整).*(男女比例|就业率|保研率|报录比|食堂名单|宿舍楼名单)", q):
            return (
                "当前知识库没有收录这个问题所需的完整官方统计表或名单，因此我不能编造具体数字。"
                "建议先查学校官网、信息公开、招生网、研究生院、就业信息网、后勤或学院通知；拿到正式资料后可以重新索引进知识库再问。"
            )
        return None

    def _build_citations(self, hits: Sequence[SearchHit]) -> List[Dict[str, Any]]:
        citations: List[Dict[str, Any]] = []
        for i, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            trust = classify_source_trust(chunk.title, chunk.section, chunk.source_uri, chunk.metadata)
            citations.append(
                {
                    "id": f"S{i}",
                    "title": chunk.title,
                    "section": chunk.section,
                    "source_uri": chunk.source_uri,
                    "ordinal": chunk.ordinal,
                    "score": round(hit.rerank_score, 4),
                    "reasons": hit.reasons,
                    "preview": chunk.text[:180].replace("\n", " "),
                    **trust,
                }
            )
        return citations

    def _llm_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        assert self.llm is not None
        context_blocks = []
        for i, hit in enumerate(hits, start=1):
            context_blocks.append(f"[S{i}] title={hit.chunk.title}; section={hit.chunk.section}\n{hit.chunk.text}")
        system = (
            "你是海南大学知识助手。只依据给定资料回答，不能编造没有资料支持的事实。"
            "用中文自然地写成一段话，不要列清单；需要引用证据时使用[S1]、[S2]。"
        )
        user = f"问题：{question}\n\n资料：\n\n" + "\n\n".join(context_blocks)
        return self.llm.complete(system, user)

    def _extractive_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        if self._is_feature_question(question):
            return self._feature_answer(question, hits)
        if self._is_academy_question(question):
            return self._academy_answer(question, hits)
        if self._is_portal_question(question):
            return self._portal_answer(question, hits)
        if self._is_cost_question(question):
            return self._cost_answer(question, hits)
        if self._is_student_policy_question(question):
            return self._student_policy_answer(question, hits)
        if self._is_surroundings_question(question):
            return self._surroundings_answer(question, hits)
        if self._is_score_question(question):
            return self._score_answer(question, hits)
        if self._is_admission_plan_question(question):
            return self._admission_plan_answer(question, hits)
        if self._is_admission_rule_question(question):
            return self._admission_rule_answer(question, hits)
        if self._is_transport_question(question):
            return self._transport_answer(question, hits)
        if self._is_location_question(question):
            return self._location_answer(question, hits)
        if self._is_academic_question(question):
            return self._academic_answer(question, hits)
        if self._is_school_level_question(question):
            return self._school_level_answer(question, hits)
        if self._is_culture_question(question):
            return self._culture_answer(hits)
        if self._is_postgraduate_rate_question(question):
            return self._postgraduate_rate_answer(hits)
        if self._is_student_perspective_question(question):
            return self._student_perspective_answer(question, hits)
        if self._is_mentor_question(question):
            return self._mentor_answer(question, hits)
        if self._is_graduate_question(question):
            return self._graduate_answer(question, hits)
        if self._is_development_question(question):
            return self._development_answer(question, hits)
        if self._is_employment_question(question):
            return self._employment_answer(hits)
        if self._is_college_comparison_question(question):
            return self._college_comparison_answer(question, hits)
        if self._is_research_support_question(question):
            return self._research_support_answer(question, hits)
        if self._is_geo_life_question(question):
            return self._geo_life_answer(question, hits)
        if self._is_campus_life_question(question):
            return self._campus_life_answer(question, hits)
        if self._is_numbers_question(question):
            return self._numbers_answer(question, hits)
        if self._is_university_overview_question(question):
            return self._overview_answer(hits)
        if self._is_major_question(question):
            return self._major_answer(question, hits)
        if self._is_recommendation_question(question):
            return self._recommendation_answer(hits)

        q_tokens = set(tokenize(expand_query(question)))
        intent_terms = self._intent_terms(question)
        scored: List[Tuple[float, str, int]] = []
        for source_idx, hit in enumerate(hits, start=1):
            for sent in split_sentences(hit.chunk.text):
                if not self._is_answer_candidate(question, sent):
                    continue
                sent_tokens = set(tokenize(sent))
                if not sent_tokens:
                    continue
                overlap = len(q_tokens & sent_tokens) / max(1, len(q_tokens))
                density = len(q_tokens & sent_tokens) / max(1, len(sent_tokens))
                phrase_bonus = 0.0
                for token in q_tokens:
                    if len(token) >= 2 and token in sent.lower():
                        phrase_bonus += 0.025
                score = 0.55 * overlap + 0.18 * density + 0.22 * hit.rerank_score + min(0.12, phrase_bonus)
                if intent_terms and any(term in sent for term in intent_terms):
                    score += 0.15
                scored.append((score, sent, source_idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected: List[Tuple[str, int]] = []
        seen = set()
        for _, sent, source_idx in scored:
            norm = stable_hash(re.sub(r"\W+", "", sent.lower()), 16)
            if norm in seen or len(sent) < 12:
                continue
            selected.append((self._clean_sentence(sent), source_idx))
            seen.add(norm)
            if len(selected) >= 3:
                break

        if not selected:
            selected = [(self._clean_sentence(hits[0].chunk.text[:220]), 1)]

        parts = [self._with_citation(sent, source_idx) for sent, source_idx in selected]
        return self._paragraph_answer(self._intent_lead(question), parts)

    def _portal_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        portal = self._source_id_for(hits, ["海南大学官网入口", "网上服务大厅", "教务系统", "研究生院和研究生招生", "图书馆和校园地图"])
        library = self._source_id_for_section(hits, ["海南大学图书馆电子资源怎么用", "海南大学图书馆可以查文献吗", "海南大学有没有文献传递服务", "海南大学图书馆远程访问怎么用"]) or self._source_id_for(hits, ["电子资源导航", "CARSI资源共享", "数字资源", "远程访问", "文献传递", "科研支持"])
        if re.search(r"(官网入口|海南大学官网|学校官网)", question):
            return f"海南大学官网入口是 https://www.hainanu.edu.cn/ ，从官网首页可以进入本科生教育、研究生教育、本科招生、研究生招生、就业信息网、图书馆、校历、VPN平台、邮件系统等常用栏目{self._mark(portal)}。"
        if re.search(r"(教务系统|教务处|成绩|选课|课表)", question):
            return f"海南大学本科教务系统可从本科生院官网进入，本科生院地址是 https://ugs.hainanu.edu.cn/ ，常用教务系统地址是 https://jxgl.hainanu.edu.cn/ 。教务系统通常用于选课、课表、成绩、评教、培养方案和学籍教务事项，开放时间与权限以学校通知为准{self._mark(portal)}。"
        if re.search(r"(研究生院官网|研究生院|研究生招生)", question):
            return f"海南大学研究生院和研究生招生官网是 https://gs.hainanu.edu.cn/ ，研究生招生、硕士生招生、博士生招生、复试录取、调剂公告、拟录取名单等信息都应优先在这个网站和目标学院官网核对{self._mark(portal)}。"
        if re.search(r"(招生信息网|本科招生网|本科招生)", question):
            return f"海南大学本科招生网、招生信息网入口是 https://bkzs.hainanu.edu.cn/ ，可查询招生章程、招生计划、历年分数、录取查询、录取进程、学院专业介绍和咨询方式{self._mark(portal)}。"
        if re.search(r"(图书馆)", question):
            if re.search(r"(电子资源|远程访问|移动图书馆|我的图书馆|馆藏目录|数字资源|文献传递|座位预约|预约座位)", question):
                return f"海南大学图书馆电子资源、馆藏目录、数字资源、远程访问、移动图书馆、我的图书馆、文献传递和座位预约等服务，应从图书馆官网 https://lib.hainanu.edu.cn/ 进入对应栏目；校外访问数据库时还要看图书馆远程访问、CARSI资源共享或VPN说明，具体权限以学校账号和图书馆最新通知为准{self._mark(library or portal)}。"
            return f"海南大学图书馆官网是 https://lib.hainanu.edu.cn/ ，可进入开放时间、馆藏目录、电子资源、远程访问、移动图书馆和我的图书馆等服务{self._mark(library or portal)}。"
        if re.search(r"(校历|寒暑假)", question):
            return f"海南大学校历可以从本科生院官网 https://ugs.hainanu.edu.cn/ 的“校历”入口或学校官网底部“海南大学校历”入口查看；寒暑假、开学注册和考试周安排以当年校历和学校通知为准{self._mark(portal)}。"
        if re.search(r"(校园地图|地图|全景校园)", question):
            return f"海南大学校园地图可以从官网校园风物、校区页面、本科生院“全景校园”入口或地图软件查看；查询时建议输入具体校区名称，例如海南大学海甸校区、儋州校区、观澜湖校区或崖州校区{self._mark(portal)}。"
        return f"这类入口问题建议优先从海南大学官网 https://www.hainanu.edu.cn/ 进入，再按事项选择本科生院、研究生院、本科招生网、图书馆、网上服务大厅或教务系统等官方入口{self._mark(portal)}。"

    def _student_policy_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        policy = self._source_id_for(hits, ["转专业能不能转", "绩点怎么算", "奖学金评定标准", "奖助学金在哪里查", "贫困生资助", "保研条件和保研去向", "是否部属高校"])
        rules = self._source_id_for_section(hits, ["海南大学考试作弊会怎么样", "海南大学考试纪律有什么要求", "海南大学诚信考试有什么要求", "海南大学请假有什么规矩", "海南大学旷课迟到早退会怎么样", "海南大学违纪处分有什么规矩", "海南大学违纪处分怎么申诉", "海南大学学生手册有什么用", "海南大学有哪些规矩", "海南大学校规在哪里看", "海南大学学生手册重要吗", "海南大学课堂和考勤有什么规矩", "海南大学考试有什么规矩", "回答“海南大学有哪些规矩”的标准说法"]) or self._source_id_for(hits, ["校规校纪", "学生手册", "学生管理", "考试纪律", "诚信考试", "考试作弊", "学术诚信", "违纪处分", "请假", "课堂考勤"])
        exam_rules = self._source_id_for_section(hits, ["海南大学考试作弊会怎么样", "海南大学考试纪律有什么要求", "海南大学诚信考试有什么要求", "海南大学考试有什么规矩"]) or rules
        leave_rules = self._source_id_for_section(hits, ["海南大学请假有什么规矩", "海南大学旷课迟到早退会怎么样", "海南大学课堂和考勤有什么规矩"]) or rules
        discipline_rules = self._source_id_for_section(hits, ["海南大学违纪处分怎么申诉", "海南大学违纪处分有什么规矩"]) or rules
        if re.search(r"(考试作弊|作弊|考试纪律|考场纪律|诚信考试|学术诚信)", question):
            return f"海南大学考试作弊或违反考试纪律不能简单用一个固定处分回答。准确说法是：考试纪律和学术诚信属于学校学生管理中的重点事项，学生应遵守考场纪律、证件要求、禁止携带物品和诚信考试要求；严重违反考核纪律或作弊，可能导致课程考核成绩无效，并按学生手册、考试管理规定和学生违纪处分办法视情节处理，具体程序和处分等级以学校正式文件为准{self._mark(exam_rules or policy)}。"
        if re.search(r"(违纪|处分|申诉)", question):
            return f"海南大学违纪处分、申诉、处分解除或处分影响等问题，不能凭经验给固定结论。更稳妥的回答是：要看学生手册、学生管理规定、学生违纪处分办法和正式处理文件；学校通常会结合行为性质、情节、证据、程序和申诉渠道处理，具体结果以学校正式决定和当年制度文本为准{self._mark(discipline_rules or policy)}。"
        if re.search(r"(课堂考勤|考勤|请假|旷课|迟到|早退)", question):
            return f"海南大学课堂考勤、请假、旷课、迟到早退等要求，通常由学校制度、学院/书院通知、课程大纲和任课教师要求共同约束。病假、事假、实习、考试冲突或外出事项应提前按流程申请，具体审批人、材料和时限以学院、书院、辅导员和课程通知为准，不能套用其他学校规则{self._mark(leave_rules or policy)}。"
        if re.search(r"(规矩|校规|规定|规则|纪律|学生手册|学生管理)", question):
            if re.search(r"(哪里|在哪|怎么查|入口|官网|查看)", question):
                return f"海南大学校规校纪类信息应优先从学生工作部官网的“制度建设”“学生事务”“学生社区”等栏目查；本科生学籍、选课、考试和成绩事项看本科生院、教务系统和学院通知；研究生相关事项看研究生院和学院通知；日常管理还要看书院和学院发布的具体通知{self._mark(rules or policy)}。"
            return f"海南大学的“规矩”不是一个单一清单，主要分布在学生手册、学生工作部制度建设、本科生院/研究生院规章、学院和书院通知里。日常最常见的包括课堂考勤和请假、考试纪律和学术诚信、宿舍门禁与晚归外宿管理、奖助学金和评优评奖、违纪处分与申诉、实验室安全、校园网络和活动管理等；具体到某一条，比如宵禁、查寝、请假、考试违纪或奖学金评定，要看对应校区、学院、书院、年级和当年正式通知{self._mark(rules or policy)}。"
        if re.search(r"(部属|归哪个部门|哪个部门管|直属)", question):
            return f"海南大学不是一般意义上的教育部直属高校。更准确的表述是：海南大学是海南省属综合性重点大学，同时是教育部与海南省人民政府“部省合建”高校、海南省人民政府和财政部共建高校{self._mark(policy)}。"
        if re.search(r"(转专业|大一.*转专业|能不能转专业|转专业难)", question):
            return f"海南大学通常有转专业制度，但能不能转、难不难、大一能不能转，要看本科生院和学院当年的转专业通知：申请条件、成绩要求、接收名额、考核方式、不能转入或不能转出的专业范围都会变化{self._mark(policy)}。"
        if re.search(r"(绩点|GPA|gpa)", question, re.IGNORECASE):
            return f"海南大学绩点算法应以本科生院规章制度、教务系统说明或学生手册为准，不能用外校公式推断。学生查询本人绩点、课程成绩和成绩单，应以教务系统和学院教务老师说明为准{self._mark(policy)}。"
        if re.search(r"(奖助学金|奖学金|助学金|资助|勤工助学|学费补助|绿色通道|国家奖学金)", question):
            if re.search(r"(哪里|在哪|怎么查|入口|官网|查询)", question):
                return f"海南大学奖助学金、资助政策、勤工助学和学费补助应优先到学生工作部官网“资助服务”栏目查看，也可以结合学院通知和当年奖助学金评审文件核对；国家奖学金名额、评审条件和公示名单每年都会变化，不能凭经验写固定数{self._mark(policy)}。"
            return f"海南大学奖学金评定标准和国家奖学金名额应看学生工作部、学院通知和当年奖助学金评审文件，通常会综合学习成绩、综合测评、科研竞赛、社会工作、志愿服务和违纪情况等因素，但具体权重和名额以当年公示为准{self._mark(policy)}。"
        if re.search(r"(保研条件|保研去向|推免条件|推免去向|保研)", question):
            return f"海南大学保研条件应查看本科生院、研究生院和学院发布的推荐免试研究生工作通知及实施细则，常见因素包括成绩排名、外语、科研竞赛、学术诚信和处分情况；保研去向要以学院推免结果公示和录取高校公示为准{self._mark(policy)}。"
        if re.search(r"(交换生|海外交流|国际交流)", question):
            return f"海南大学交换生和海外交流项目应看国际合作交流处、学生海外交流栏目和学院通知，项目批次、申请条件、费用、名额和可去学校每年可能变化{self._mark(policy)}。"
        if re.search(r"(中外合作)", question):
            return f"海南大学中外合作办学适合重视国际化课程且能接受较高学费的学生，判断时要看合作院校、培养方案、授位方式、学费、转专业限制、出国要求和就业升学路径{self._mark(policy)}。"
        return f"这类教务和学生政策问题应以海南大学本科生院、学生工作部、学院通知、教务系统和当年正式文件为准，不能用往年经验或其他学校规则直接套用{self._mark(policy)}。"

    def _academy_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        distribution = self._source_id_for_section(
            hits,
            ["海南大学书院在校区的分布", "海甸校区有哪些书院", "观澜湖校区有哪些书院", "儋州校区有哪些书院", "崖州校区有哪些书院", "城西教学点有哪些书院"],
        ) or self._source_id_for(hits, ["椰风书院", "今朝书院", "丹心书院", "崖州书院", "晨曦书院", "校区归属"])
        system = self._source_id_for_section(hits, ["海南大学书院制是什么", "海南大学书院和学院有什么区别", "什么是双院协同"]) or self._source_id_for(hits, ["书院制", "双院协同", "学生社区", "完全学分制"])
        sites = self._source_id_for_section(hits, ["海南大学有哪些书院官网入口", "椰风书院官网能查什么", "今朝书院官网能查什么", "丹心书院官网能查什么"]) or self._source_id_for(hits, ["教学单位", "书院官网", "书院入口"])
        if re.search(r"(分布|校区|在哪|哪里|归属|海甸|观澜湖|儋州|崖州|城西)", question):
            return (
                f"海南大学书院要按校区和书院归属来答，不能只回答学校地址。常见分布是：海甸校区有椰风书院、乘风书院、凤翔书院、子衿书院、青云书院、南海书院、淳明书院、海德书院、天工书院、朴诚书院、中和书院；观澜湖校区对应今朝书院；城西教学点对应晨曦书院；儋州校区对应丹心书院、檀雅书院；崖州校区对应崖州书院{self._mark(distribution)}。"
                f"不过新生具体书院归属、住宿和报到安排仍要以录取通知书、新生入学须知、学院通知和书院官网为准{self._mark(sites or distribution)}。"
            )
        if re.search(r"(有哪些|名单|几个|多少个|入口|官网)", question):
            return (
                f"海南大学官网显示学校有16个书院，教学单位页面列出的书院包括椰风、子衿、青云、南海、淳明、海德、天工、朴诚、乘风、凤翔、今朝、中和、晨曦、檀雅、丹心、崖州等书院{self._mark(sites or distribution)}。"
                "查具体书院通知、迎新手册、导师、活动和联系方式，最稳妥是从海南大学官网“机构设置-教学单位”进入对应书院官网。"
            )
        if re.search(r"(学院.*区别|区别|关系|双院|协同|书院制|学生社区|干什么|作用|负责什么)", question):
            return (
                f"海南大学书院制是学校协同育人体系的一部分。学院更偏专业培养、课程教学、学科平台和专业教师资源；书院更偏学生社区、思想政治教育、学风建设、日常事务、心理健康、奖助勤贷补、生涯规划、就业指导和综合素质发展{self._mark(system)}。"
                f"所谓“双院协同”，就是学院和书院共同育人：学院管专业成长，书院管社区成长和日常支持，两边都要看通知{self._mark(system or sites)}。"
            )
        return (
            f"海南大学书院相关问题应优先从三个角度看：一是16个书院名单和官网入口，二是书院在海甸、观澜湖、城西、儋州、崖州等校区或教学点的归属，三是书院与学院在“双院协同”中的分工{self._mark(distribution or system or sites)}。"
            "如果你问的是个人归属，最好提供专业、年级或录取通知中的校区信息。"
        )

    def _feature_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        level = self._source_id_for(hits, ["双一流", "部省合建", "211工程", "学校层次特色", "国家“双一流”建设高校"])
        region = self._source_id_for(hits, ["海南自由贸易港", "海南有需求", "海大有作为", "区域特色"])
        discipline = self._source_id_for(hits, ["热带农业", "南繁育种", "热带海洋", "作物学", "农业科学", "ESI"])
        education = self._source_id_for(hits, ["完全学分制", "协同创新中心", "书院制", "16个书院", "人才培养特色"])
        campus = self._source_id_for(hits, ["多校区", "海甸校区", "儋州校区", "观澜湖校区", "崖州校区", "校区特色"])
        return (
            f"海南大学的特点主要体现在层次、区位和学科特色都比较鲜明：它是国家“双一流”建设高校、教育部与海南省“部省合建”高校，并有211工程背景{self._mark(level)}。"
            f"学校服务海南自由贸易港，特色方向集中在热带农业、南繁育种、热带海洋、生态环境、数智技术、法学与自贸港制度创新、文化旅游等领域{self._mark(region or discipline)}。"
            f"从培养模式看，海南大学是多校区综合大学，现有海甸、儋州、观澜湖、崖州等校区，并实行“完全学分制、协同创新中心、书院制”协同育人体系，所以它的辨识度可以概括为“双一流/211平台+海南自贸港区位+热带海洋农林特色+书院制成长支持”{self._mark(education or campus)}。"
        )

    def _location_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        campus = self._source_id_for_section(hits, ["所在城市与注册地址", "校区与注册地址", "海甸校区", "儋州校区", "主要办学空间"]) or self._source_id_for(hits, ["人民大道58号", "海甸校区", "儋州校区", "观澜湖校区", "崖州校区", "保亭"])
        profile = self._source_id_for(hits, ["学校定位", "海大简介", "综合性重点大学", "双一流"])
        best = self._source_id_for(hits, ["哪个校区最好", "校区数量和校区定位", "海甸校区", "儋州校区", "观澜湖校区"])
        if re.search(r"(几个校区|有几个校区|多少校区|校区数量)", question):
            return (
                f"海南大学不是单一校区办学，公开资料中常见的主要办学空间包括海甸校区、儋州校区、观澜湖校区，本科招生资料还会涉及城西教学点、崖州校区和保亭热带果蔬科创基地等地点{self._mark(campus or best)}。"
                f"如果你是为了报考或入学确认校区，不能只看学校总称，最好按具体专业、年级和当年录取通知书确认所在校区{self._mark(best or campus)}。"
            )
        if re.search(r"(哪个校区最好|哪个校区好|最好的校区)", question):
            return (
                f"海南大学没有一个对所有人都“最好”的校区。海甸校区在海口市美兰区人民大道58号，城市生活、交通和综合氛围更成熟；儋州校区与热带农业、农林相关场景联系更深；观澜湖校区更适合看重产业场景、实践项目或特定培养安排的人{self._mark(best or campus)}。"
                f"所以判断校区好不好，关键看你的专业、年级、住宿安排、交通需求和未来发展方向，而不是只按校区名排序{self._mark(best or campus)}。"
            )
        return (
            f"海南大学主体位于海南省海口市，法定注册地址是海口市美兰区人民大道58号{self._mark(campus)}。"
            f"学校以海甸、儋州、观澜湖等校区为主要办学空间，本科招生资料还会涉及城西教学点、崖州校区和保亭热带果蔬科创基地等办学地点{self._mark(campus or profile)}。"
            "如果你是为了报考或入学查校区，最好进一步按具体专业和当年录取通知确认，因为不同专业、年级和培养项目所在地点可能不同。"
        )

    def _transport_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        transport = self._source_id_for(hits, ["怎么去海南大学", "先确认校区", "新生报到路线", "回答原则"])
        haidian = self._source_id_for_section(hits, ["海甸校区"]) or self._source_id_for(hits, ["人民大道58号", "美兰区"])
        other = self._source_id_for(hits, ["儋州校区", "观澜湖校区", "城西教学点", "崖州校区", "保亭基地"])
        practical = self._source_id_for(hits, ["到海口美兰机场", "到海口站或火车站", "校园地图"])
        if re.search(r"(美兰机场|机场)", question):
            return f"海南大学到海口美兰机场要先确认校区；如果默认海甸校区，建议在地图中输入“海南大学海甸校区”到“海口美兰国际机场”实时查询，因为打车、公交和路况会变化。儋州、观澜湖、崖州、保亭等校区到机场路线完全不同，不能用一个距离概括{self._mark(practical or transport)}。"
        if re.search(r"(海口站|火车站|高铁|动车|车站)", question):
            return f"海南大学到海口站或其他车站同样要先确认校区。海甸校区可用地图查询公交、打车或网约车路线；如果是新生报到，最终以录取通知书、新生入学须知和学院报到安排为准，导航时不要只搜“海南大学”，应输入具体校区全称{self._mark(practical or transport)}。"
        return (
            f"你要先确认去哪个校区，因为海南大学不是一个单一地址：最常见的海甸校区在海口市美兰区人民大道58号，导航可以搜“海南大学海甸校区”或这个地址{self._mark(haidian or transport)}。"
            f"如果你去的是儋州校区、观澜湖校区、城西教学点、崖州校区或保亭基地，地址完全不同，应该用对应校区全称导航，不能只搜“海南大学”{self._mark(other or transport)}。"
            f"如果你是新生报到，最终以录取通知书、新生入学须知和学院通知里的报到校区、报到点为准；具体公交、打车、机场或车站路线要根据你的出发地用地图规划{self._mark(transport)}。"
        )

    def _surroundings_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        overview = self._source_id_for(hits, ["先确认哪个校区", "回答原则"])
        haidian = self._source_id_for(hits, ["海甸校区周边", "海甸岛", "白沙门公园", "人民大道"])
        life = self._source_id_for(hits, ["海甸校区生活圈", "生活服务", "地图软件"])
        other = self._source_id_for(hits, ["其他校区周边", "儋州校区", "观澜湖校区", "崖州校区"])
        practical = self._source_id_for_section(hits, ["附近租房多少钱", "附近商场", "附近酒店", "附近景点", "附近美食"]) or self._source_id_for(hits, ["附近租房多少钱", "附近商场", "附近酒店", "附近景点", "附近美食"])
        if re.search(r"(租房|房租|租金)", question):
            return f"海南大学附近租房价格是实时市场信息，受校区、距离、房型、装修、合租或整租、季节和平台影响很大，不能写成固定价格。默认海甸校区时，可以重点看海甸岛、人民大道、白沙门和学校南北门周边，并用贝壳、安居客、链家、58同城等平台结合实地看房确认{self._mark(practical or life)}。"
        if re.search(r"(商场|购物|买东西)", question):
            return f"海南大学附近商场要按校区查。默认海甸校区时，建议在地图中搜索“海南大学海甸校区 商场”或“人民大道 商场”，再按距离、营业时间和交通筛选；儋州、观澜湖、崖州、保亭等校区不能套用海甸周边{self._mark(practical or haidian)}。"
        if re.search(r"(酒店|宾馆|住宿推荐)", question):
            return f"海南大学附近酒店不适合固定推荐某一家，因为价格、节假日、评分和空房会变化。更稳妥的做法是用携程、去哪儿、美团、高德或百度地图，以具体校区为定位筛选评分、距离、价格、取消规则和交通便利性{self._mark(practical or life)}。"
        if re.search(r"(景点|好玩|去哪玩)", question):
            return f"如果默认海甸校区，周边可以关注白沙门公园、海甸岛片区、海口骑楼老街、世纪大桥、万绿园等海口城市景点；具体距离、开放状态和路线应以地图导航为准，其他校区要分别查询{self._mark(practical or haidian)}。"
        if re.search(r"(美食|吃什么|吃饭|小吃)", question):
            return f"海南大学海甸校区周边美食应按实时地图和外卖平台查询，重点看距离、评分、营业时间和学生评价。海南本地特色可以关注海南粉、清补凉、椰子鸡、糟粕醋、抱罗粉、文昌鸡等，但具体店铺不宜编造固定名单{self._mark(practical or life)}。"
        return (
            f"海南大学周边要先看你说的是哪个校区，因为海甸、儋州、观澜湖、城西、崖州、保亭周边差异很大{self._mark(overview)}。"
            f"如果默认说海口的海甸校区，它在海口市美兰区人民大道58号、海甸岛区域，周边可以关注人民大道和海甸片区生活服务，北部还有白沙门公园这类休闲地点{self._mark(haidian)}。"
            f"吃饭、超市、快递、打印、理发、公交、共享出行这些具体点位变化很快，最好用“海南大学海甸校区”或对应校区全称在地图里查；如果是儋州、观澜湖、崖州或保亭，就不要套用海甸校区周边{self._mark(life or other)}。"
        )

    def _recommendation_answer(self, hits: Sequence[SearchHit]) -> str:
        fit = self._source_id_for(hits, ["适合关注海南大学的人群", "报考前建议确认", "需要谨慎比较"])
        profile = self._source_id_for(hits, ["双一流", "部省合建", "211工程", "综合性重点大学"])
        strength = self._source_id_for(hits, ["ESI", "一流本科专业", "学科实力", "排名", "科研平台"])
        major = self._source_id_for(hits, ["海洋", "热带农业", "信息技术", "旅游管理", "专业方向", "海南自由贸易港"])
        employment = self._source_id_for(hits, ["就业", "招聘", "升学", "职业发展"])
        return (
            f"我会推荐海南大学，但更适合目标比较明确的人：它适合重视“双一流”建设高校层次、海南自由贸易港区位、综合性大学平台、本硕博培养体系，以及海洋、热带农业、信息技术、网络安全、旅游管理和国际经贸等方向的考生{self._mark(fit or profile)}。"
            f"它的优势不只是学校层次，还包括海南自由贸易港区位、海洋与热带农业特色、较完整的本硕博培养体系，以及信息技术、网络安全、旅游管理、国际经贸等与区域发展贴近的方向{self._mark(strength or major)}。"
            f"如果你关注计算机、人工智能、信息安全、密码、海洋、热带农林、旅游管理或自贸港相关方向，海大值得重点比较；但如果你最看重一线城市实习密度或某个专业的全国顶尖排名，就要把目标专业、校区、招生分数和就业去向一起看{self._mark(employment or major)}。"
        )

    def _school_level_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        level = self._source_id_for(hits, ["全国档次", "学校层次", "学校定位", "综合性重点大学"])
        project = self._source_id_for(hits, ["是985还是211", "海南大学是211吗", "211工程", "2008年"])
        double = self._source_id_for(hits, ["是否双一流", "海南大学是不是双一流大学", "双一流", "2022年"])
        rank = self._source_id_for(hits, ["全国排名", "2026软科", "软科中国大学排名", "第87"])
        batch = self._source_id_for(hits, ["是否一本", "本科批次", "一本"])
        public = self._source_id_for(hits, ["公办还是民办", "公办", "全日制普通高校"])
        if re.search(r"(全国排名|排名多少|软科|校友会)", question):
            return f"海南大学官网2026年4月更新的简介提到，学校在2026软科中国大学排名中位列全国第87名。校友会、QS、THE、US News等其他榜单口径不同，应按对应榜单单独查询；排名只适合作综合参考，具体报考仍要看专业、分数位次和城市偏好{self._mark(rank or level)}。"
        if re.search(r"(985|211)", question):
            return f"海南大学不是985高校；它在2008年进入国家“211工程”重点建设高校行列，因此通常可以说海南大学具有211工程建设高校背景。学校同时也是国家“双一流”建设高校、海南省属综合性重点大学和教育部与海南省“部省合建”高校{self._mark(project or level)}。"
        if re.search(r"(双一流)", question):
            return f"海南大学是国家“双一流”建设高校，2017年入选国家世界一流学科建设高校，2022年入选第二轮国家“双一流”建设高校；这也是评价它学校层次时最重要的标签之一{self._mark(double or level)}。"
        if re.search(r"(公办|民办)", question):
            return f"海南大学是公办大学，不是民办高校；招生章程和官网资料均把它定位为公办全日制普通高校、海南省属综合性重点大学{self._mark(public or level)}。"
        if re.search(r"(一本)", question):
            return f"海南大学是否叫“一本”要看具体省份和年份，因为一本是招生批次概念，很多省份已经合并本科批次；更准确的说法是，海南大学是有211背景的国家“双一流”公办高校，报考时应以所在省当年批次和专业组为准{self._mark(batch or level)}。"
        return (
            f"海南大学不是985高校；它在2008年进入国家“211工程”重点建设高校行列，所以通常可以说海南大学具有211工程建设高校背景{self._mark(project or level)}。"
            f"它也是国家“双一流”建设高校，2017年入选国家世界一流学科建设高校，2022年入选第二轮国家“双一流”建设高校；办学定位上是海南省属综合性重点大学、教育部与海南省“部省合建”高校{self._mark(double or level)}。"
            f"如果问全国档次，可以把它理解为有211背景和双一流平台、区位特色很明显的公办重点大学；官网简介提到学校在2026软科中国大学排名中位列全国第87名{self._mark(rank or public)}。"
            f"“一本”属于招生批次说法，高考改革后各省批次名称不同，是否叫一本要看具体省份、年份和招生批次，不能把它当成全国统一标签{self._mark(batch or public)}。"
        )

    def _overview_answer(self, hits: Sequence[SearchHit]) -> str:
        profile = self._source_id_for(hits, ["学校定位", "双一流", "部省合建", "211工程"])
        numbers = self._source_id_for(hits, ["46328", "35个学院", "16个书院", "78个本科专业", "9382亩"])
        feature = self._source_id_for(hits, ["海南自由贸易港", "海洋", "热带农业", "国际化", "研究型"])
        return (
            f"海南大学是海南省属综合性重点大学，也是国家“双一流”建设高校、教育部与海南省“部省合建”高校，办学历史可追溯到1958年创建的原华南热带农业大学和1983年组建的原海南大学{self._mark(profile)}。"
            f"从规模看，官网2026年4月更新的简介显示，学校总占地面积约9382亩，有35个学院、16个书院、78个本科专业，全日制学生46328人{self._mark(numbers or profile)}。"
            f"学校特色和海南自由贸易港、海洋、热带农业、旅游管理、信息技术、国际合作等方向联系紧密，所以它不是单一学科型大学，而是一所带有明显区域战略特色的综合性大学{self._mark(feature or profile)}。"
        )

    def _numbers_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        area = self._source_id_for(hits, ["9382亩", "173万平方米", "校园面积", "总占地面积"])
        education = self._source_id_for(hits, ["35个学院", "16个书院", "78个本科专业", "10个学科门类"])
        students = self._source_id_for(hits, ["46328人", "34203人", "9652人", "2473人"])
        if re.search(r"(学生|本科生|硕士|博士|全日制|多少人|人数|学生数)", question) and not re.search(r"(面积|占地|多少亩|学院|书院|专业|图书馆|馆藏)", question):
            return f"海南大学官网2026年4月更新的简介显示，学校全日制学生46328人，其中本科生34203人、硕士研究生9652人、博士研究生2473人{self._mark(students or education)}。如果你问的是男女比例、某学院人数或某专业人数，当前知识库没有收录对应官方统计表，不能从总人数直接推算。"
        if re.search(r"(学院|书院|专业)", question) and not re.search(r"(面积|学生|多少人|人数|学生数)", question):
            return f"海南大学官网2026年4月更新的简介显示，学校有35个学院、16个书院、78个本科专业，学科覆盖哲学、经济学、法学、文学、理学、工学、农学、医学、管理学、艺术学等门类{self._mark(education or area)}。"
        if re.search(r"(面积|占地|多少亩|建筑面积)", question) and not re.search(r"(学生|多少人|学院|书院|专业)", question):
            return f"海南大学官网2026年4月更新的简介显示，学校总占地面积约9382亩、校舍建筑面积约173万平方米；这个面积是全校多个办学空间的合计，不等于单个校区面积{self._mark(area)}。"
        return (
            f"海南大学官网2026年4月更新的简介显示，学校总占地面积约9382亩、校舍建筑面积约173万平方米；这个面积是全校多个办学空间的合计，不等于单个校区面积{self._mark(area)}。"
            f"办学规模方面，学校有35个学院、16个书院、78个本科专业，学科覆盖哲学、经济学、法学、文学、理学、工学、农学、医学、管理学、艺术学等门类{self._mark(education or area)}。"
            f"学生规模方面，学校全日制学生46328人，其中本科生34203人、硕士研究生9652人、博士研究生2473人{self._mark(students or education)}。"
        )

    def _academic_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        ranking = self._source_id_for(hits, ["软科", "排名", "第87"])
        esi = self._source_id_for(hits, ["ESI", "全球前1%", "全球前1‰"])
        majors = self._source_id_for(hits, ["一流本科专业", "专业方向", "计算机", "海洋", "热带农业"])
        first_class = self._source_id_for_section(hits, ["双一流学科"]) or self._source_id_for(hits, ["双一流学科", "作物学", "世界一流学科建设"])
        evaluation = self._source_id_for_section(hits, ["学科评估结果"]) or self._source_id_for(hits, ["学科评估结果", "教育部", "中国学位与研究生教育信息网"])
        world = self._source_id_for_section(hits, ["世界排名"]) or self._source_id_for(hits, ["世界排名", "QS", "THE", "U.S. News", "ARWU"])
        if re.search(r"(双一流学科|一流学科)", question):
            return f"海南大学的双一流学科核心可以看作物学。官网2026年4月更新的简介显示，作物学连续两轮入选世界一流学科建设名单，这也和海南大学热带农业、南繁和作物科学基础联系很紧{self._mark(first_class or esi)}。"
        if re.search(r"(学科评估|评估结果)", question):
            return f"海南大学学科评估结果应以教育部、中国学位与研究生教育信息网、学校发展规划与学科建设部门、研究生院或学院官网正式信息为准。若资料库没有收录某一轮完整名单，就不能编造具体等级，应到官方评估结果和学校公告核对{self._mark(evaluation or ranking)}。"
        if re.search(r"(世界排名|QS|THE|U\\.S\\.|ARWU)", question, re.IGNORECASE):
            return f"海南大学世界排名需要看QS、THE、U.S. News、ARWU等第三方榜单，不同榜单口径差异很大；当前知识库没有收录一个统一的官方世界排名，所以不能编固定数字，建议到具体榜单官网或学校相关公告核对{self._mark(world or ranking)}。"
        if re.search(r"(软科|校友会|排名)", question):
            return f"海南大学官网2026年4月更新的简介提到，学校在2026软科中国大学排名中位列全国第87名。校友会、QS、THE、U.S. News、ARWU等榜单口径不同，应按对应榜单单独查询；排名适合作为综合参考，报考仍要看专业和分数位次{self._mark(ranking)}。"
        return (
            f"海南大学的综合层次可以先看几个硬指标：官网简介提到学校在2026软科中国大学排名中位列全国第87名{self._mark(ranking)}；"
            f"学科方面，学校有11个学科进入ESI全球前1%，其中植物与动物科学、农业科学进入ESI全球前1‰{self._mark(esi)}。"
            f"本科专业建设上，学校有国家级一流本科专业建设点45个、省级一流本科专业建设点17个，优势方向更集中在热带农业、海洋、生命健康、信息技术、旅游管理、法学与自贸港相关交叉领域{self._mark(majors or esi)}。"
        )

    def _major_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        major = self._source_id_for(hits, ["专业方向", "人工智能", "计算机", "信息安全", "密码", "海洋", "热带农林"])
        strength = self._source_id_for(hits, ["优势专业", "王牌专业", "ESI", "一流本科专业", "植物与动物科学", "农业科学"])
        law = self._source_id_for(hits, ["法学专业", "涉外法治", "海南自由贸易港"])
        computer = self._source_id_for(hits, ["计算机专业", "人工智能", "数据科学", "软件工程", "信息技术"])
        security = self._source_id_for(hits, ["网络空间安全专业", "密码科学与技术", "信息安全", "密码学院"])
        agriculture = self._source_id_for(hits, ["农学专业", "热带农业", "植物与动物科学", "农业科学"])
        tourism = self._source_id_for(hits, ["旅游管理专业", "国际旅游消费中心", "旅游管理"])
        admission = self._source_id_for(hits, ["招生信息网", "学院专业介绍", "招生章程"])
        if re.search(r"(法学)", question):
            return (
                f"海南大学法学专业适合关注海南自由贸易港、涉外法治、区域治理和公共政策方向的学生，它的优势不只是传统法学课程，还在于海南自贸港建设带来的制度创新和涉外场景{self._mark(law or major)}。"
                f"但法学到底适不适合你，还要看法学院培养方案、师资方向、法考准备、实习基地、升学就业和你自己的职业目标，不能只用学校整体排名判断{self._mark(admission or law)}。"
            )
        if re.search(r"(网络空间|网安|密码|信息安全)", question):
            return (
                f"海南大学网络空间安全、信息安全和密码科学与技术方向，和网络强国、数据安全、数字治理以及海南自由贸易港数字化场景联系较紧，学校也设置了网络空间安全学院、密码学院等相关教学单位{self._mark(security or major)}。"
                f"这类专业更看数学基础、编程能力、系统安全实践、竞赛和项目经历；填报时还要核对当年招生计划、所在校区、选科要求和分数位次{self._mark(admission or security)}。"
            )
        if re.search(r"(计算机|人工智能|软件|大数据|电子信息|通信)", question):
            return (
                f"海南大学计算机相关方向可以重点看计算机科学与技术、人工智能、软件工程、数据科学与大数据技术、电子信息和通信工程等，优势在于能和自贸港数字化、网络安全、智慧旅游、海洋信息等应用场景结合{self._mark(computer or major)}。"
                f"如果目标是互联网大厂或一线城市就业，学校平台只是起点，更关键的是算法、工程项目、实习、竞赛和作品集；报考时应同时比较专业组分数和学院培养方案{self._mark(admission or computer)}。"
            )
        if re.search(r"(农学|热带农业|农林|植物|动物)", question):
            return (
                f"农学和热带农业是海南大学很有辨识度的方向之一，学校办学源头与热带农业联系很深，官网简介也提到植物与动物科学、农业科学进入ESI全球前1‰{self._mark(agriculture or strength)}。"
                f"如果你对热带作物、南繁、农业科技、食品、生态和生命科学感兴趣，海南大学的区域资源比较匹配；但具体专业还要看学院、导师、实验平台和就业升学路径{self._mark(admission or agriculture)}。"
            )
        if re.search(r"(旅游管理|旅游)", question):
            return (
                f"海南大学旅游管理方向和海南国际旅游消费中心、自贸港服务业、会展、酒店、文旅和国际化场景联系密切，区位优势比很多内陆学校更明显{self._mark(tourism or major)}。"
                f"但旅游管理的就业差异很大，建议同时看语言能力、实习资源、行业方向、是否读研和目标城市，不能只凭“海南旅游强”这一点判断{self._mark(admission or tourism)}。"
            )
        if re.search(r"(王牌|优势|最好的|最好|哪个专业好)", question):
            return (
                f"海南大学没有一个对所有人都最好的专业，更适合按方向判断：热带农业、海洋、生命健康、生态环境、信息技术、网络空间安全、密码科学、旅游管理、国际经贸和法学等方向更能体现学校平台和海南区位特色{self._mark(strength or major)}。"
                f"真正选择时应把兴趣、分数位次、专业组、校区、培养方案、升学就业和城市偏好一起看，而不是只追一个“王牌专业”标签{self._mark(admission or strength)}。"
            )
        return (
            f"选海南大学专业时，可以按“兴趣方向加区域优势”来判断：信息技术类可以关注人工智能、计算机科学与技术、信息安全、密码科学与技术、软件工程、数据科学与大数据技术、电子信息和通信工程等方向；"
            f"海南特色方向可以重点看海洋科学、热带农林、食品科学、旅游管理、国际经贸、法学和公共管理等{self._mark(major)}。"
            f"真正填报时不要只看专业名字，还要查当年招生计划、学院专业介绍、校区安排、学费和体检限制，再和自己的分数位次一起比较{self._mark(admission or major)}。"
        )

    def _admission_plan_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        plan = self._source_id_for(hits, ["招生计划查询", "官方招生入口", "分省分专业招生计划", "本科招生网", "招生信息网"])
        rule = self._source_id_for(hits, ["官方招生入口", "省级招生考试机构", "当年招生章程", "招生计划页面"])
        query = self._source_id_for(hits, ["录取进程与录取查询", "录取查询", "录取进程", "官方招生入口"])
        contact = self._source_id_for(hits, ["咨询渠道", "招生电话", "bkzs@hainanu.edu.cn"])
        if re.search(r"(录取查询|录取进程|录取结果|查录取|录取在哪)", question):
            return (
                f"海南大学录取查询应优先看海南大学招生信息网的“录取进程”和“录取查询”入口，同时也要关注所在省级招生考试机构公布的信息{self._mark(query or plan)}。"
                f"如果只是想咨询招生问题，可以使用招生信息网公布的本科招生咨询电话和招生邮箱；但最终录取状态仍以官方系统和省级招生考试机构为准{self._mark(contact or query)}。"
            )
        return (
            f"海南大学本科招生计划应优先在海南大学本科招生网的招生计划页面查询，也要看所在省级招生考试机构公布的分省分专业计划{self._mark(plan)}。"
            f"招生人数、专业名称、办学地点、选考科目和批次安排每年都可能调整，所以具体填报时要以当年招生章程、招生计划页面和本省官方公布信息为准{self._mark(rule or plan)}。"
        )

    def _admission_rule_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        physical = self._source_id_for_section(hits, ["体检限制", "计算机相关色觉限制"]) or self._source_id_for(hits, ["体检限制", "计算机相关色觉限制", "色弱", "色盲"])
        subject = self._source_id_for_section(hits, ["选考科目"]) or self._source_id_for(hits, ["选考科目", "物理", "化学"])
        transfer = self._source_id_for_section(hits, ["转专业", "转专业与不能转专业情况"]) or self._source_id_for(hits, ["转专业", "不能转专业"])
        rule = self._source_id_for(hits, ["录取规则", "调档比例", "分数优先", "专业级差"])
        if re.search(r"(色弱|色盲|色觉|体检)", question):
            return (
                f"这个要谨慎：海南大学体检受限专业表和招生章程都对部分专业有色觉限制，轻度色觉异常或色盲会影响化学类、生物类、农学、海洋、食品、药学等不少专业的录取{self._mark(physical)}。"
                f"如果你问的是计算机科学与技术，招生章程还特别说明，不能准确在显示器上识别红、黄、绿、蓝、紫各种颜色中任何一种颜色的数码、字母的考生，不能录取到计算机科学与技术专业{self._mark(physical)}。"
            )
        if re.search(r"(选科|选考|物理|化学)", question):
            return (
                f"海南大学不同专业选考科目不一样，部分理工农医类专业要求物理、化学两门均须选考，人工智能、计算机科学与技术、通信工程、电子信息工程、海洋科学等方向也常见物理化学要求{self._mark(subject)}。"
                "真正填报时要以报考年份和所在省份公布的选考科目要求为准。"
            )
        if re.search(r"(转专业|换专业)", question):
            return (
                f"海南大学原则上提供转专业机会，符合条件的学生可按学校规定申请；但智能科学与技术（中外合作办学）、会展经济与管理（中外合作办学）、软件工程（NIIT）等专业不得转专业或转专业范围受限{self._mark(transfer)}。"
                "所以如果你入学前就想以后转专业，最好先避开限制较强的招生类别，并阅读当年转专业规定。"
            )
        return (
            f"海南大学录取规则要看当年招生章程，常见要点包括调档比例、分数优先、遵循志愿、专业级差、体检限制、外语语种和转专业限制等{self._mark(rule or physical)}。"
            "涉及能否录取到某个专业时，最好把分数位次、选科、体检情况和专业限制一起核对。"
        )

    def _cost_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        fixed = self._source_id_for(hits, ["固定收费", "学费", "4100", "4600", "住宿费"])
        coop = self._source_id_for(hits, ["中外合作办学收费", "50000", "73000", "80000", "85000", "软件工程"])
        life = self._source_id_for(hits, ["日常消费", "生活费", "校区", "个人习惯", "食堂"])
        if re.search(r"(中外合作)", question):
            return (
                f"海南大学2026年本科招生章程列出的中外合作办学学费分专业不同：会展经济与管理（中外合作办学）为50000元/生/学年；人文地理与城乡规划、行政管理、酒店管理等中外合作办学专业为73000元/生/学年；电子商务（中外合作办学）为80000元/生/学年；智能科学与技术（中外合作办学）为85000元/生/学年{self._mark(coop or fixed)}。"
                f"报考前还要一起看合作院校、授位方式、语言要求、是否必须出国、转专业限制和家庭预算，最终收费以当年招生章程和录取通知为准{self._mark(coop or fixed)}。"
            )
        return (
            f"海南大学的“消费”要分开看：固定支出里，普通本科专业学费多见4100元或4600元/生/学年，四人间住宿费1450元/生/学年、六人间住宿费1050元/生/学年{self._mark(fixed)}。"
            f"如果是软件工程（NIIT）或中外合作办学，费用会明显高很多，例如软件工程（NIIT）为13600元/生/学年，中外合作办学专业可到50000至85000元/生/学年{self._mark(coop or fixed)}。"
            f"日常生活费没有统一官方数字，主要受校区、食堂或外卖比例、交通、购物和个人习惯影响；所以问“消费怎么样”，准确说法是固定收费比较清楚，个人月花销要按所在校区和生活方式估算{self._mark(life or fixed)}。"
        )

    def _score_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        score = self._source_id_for(hits, ["历年分数", "多少分", "位次", "录取分数"])
        plan = self._source_id_for(hits, ["招生计划", "分省分专业", "专业组", "批次"])
        if "2025" in question:
            return (
                f"海南大学2025录取分数线应以海南大学招生信息网“历年分数”页面和各省教育考试院公布数据为准，不能把某个省份或某个专业的分数当成全国统一线{self._mark(score)}。"
                f"查询时至少要确定省份、科类或选科、批次、专业组和专业；如果你只问“2025分数线”，系统只能给查询方法，不能负责任地编一个统一分数{self._mark(plan or score)}。"
            )
        province = next(
            (
                p
                for p in [
                    "北京",
                    "天津",
                    "上海",
                    "重庆",
                    "河北",
                    "山西",
                    "辽宁",
                    "吉林",
                    "黑龙江",
                    "江苏",
                    "浙江",
                    "安徽",
                    "福建",
                    "江西",
                    "山东",
                    "河南",
                    "湖北",
                    "湖南",
                    "广东",
                    "四川",
                    "贵州",
                    "云南",
                    "陕西",
                    "甘肃",
                    "青海",
                    "内蒙古",
                    "广西",
                    "西藏",
                    "宁夏",
                    "新疆",
                ]
                if p in question
            ),
            "",
        )
        if not province and re.search(r"(在海南|海南录取|海南省|海南考生|海南本省)", question):
            province = "海南"
        if province:
            subject = next((s for s in ["物理类", "历史类", "理科", "文科", "综合改革", "普通类"] if s in question), "")
            major = next(
                (
                    m
                    for m in ["网络空间安全", "计算机", "软件工程", "人工智能", "密码", "信息安全", "法学", "农学", "旅游管理"]
                    if m in question
                ),
                "",
            )
            target = "、".join([item for item in [province, subject, major] if item])
            target_text = f"你现在问的是{target}这一类录取情况，" if target else ""
            extra = (
                "还要区分物理类、历史类、专业组和选考科目"
                if province == "广东"
                else "还要区分专业或专业组、选考科目和位次"
                if province in {"山东", "海南", "浙江", "上海", "北京", "天津"}
                else "还要区分科类或选科、批次、专业和位次"
            )
            return (
                f"{target_text}海南大学在{province}的录取分数线不能只给一个总分，因为不同年份、科类或选科、专业组、专业和招生计划都会变化；应在海南大学招生信息网“历年分数”入口选择{province}、年份、科类或专业组后查询{self._mark(score)}。"
                f"{province}考生{extra}，填报时建议用位次和近几年分数一起看，再结合当年分省分专业招生计划判断冲稳保{self._mark(plan or score)}。"
            )
        if re.search(r"(各专业|专业录取)", question):
            return (
                f"海南大学各专业录取分数线必须按省份和年份查询，因为同一个专业在不同省份、不同专业组甚至不同选科要求下分数都可能不同{self._mark(score)}。"
                f"更稳妥的做法是在招生信息网“历年分数”中选择省份、年份、科类或专业组，再看目标专业的最低分和位次，同时对照当年招生计划{self._mark(plan or score)}。"
            )
        return (
            f"问“多少分能上海南大学”不能只看一个分数，应该先到海南大学招生信息网的“历年分数”入口查本省、对应科类或专业组的往年录取情况{self._mark(score)}。"
            f"历年分数只能参考，真正填报还要结合当年分省分专业招生计划、批次、选考科目、位次变化和目标专业热度判断{self._mark(plan or score)}。"
            "如果还没确定报考背景，可以先补充省份、科类或选科、目标专业、分数和位次。"
        )

    def _culture_answer(self, hits: Sequence[SearchHit]) -> str:
        culture = self._source_id_for(hits, ["校训", "海纳百川", "大道致远", "大学精神", "校徽"])
        return (
            f"海南大学的校训是“海纳百川，大道致远”，这八个字把学校面向海洋、开放包容和追求长远发展的气质概括得比较集中{self._mark(culture)}。"
            f"校园文化资料还把校徽、视觉形象、大学精神等作为学校识别体系的一部分，理解海大时可以把它和海南自由贸易港、热带海岛区位、多校区办学以及综合性大学定位放在一起看{self._mark(culture)}。"
        )

    def _mentor_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        mentor = self._source_id_for(hits, ["导师查询", "导师名单", "导师管理", "导师介绍", "研究方向", "师资队伍", "教师团队"])
        grad = self._source_id_for(hits, ["研究生院", "研究生招生", "招生目录", "学院官网", "目标学院"])
        cyber = self._source_id_for(hits, ["网络空间安全学院", "密码学院", "网络空间安全", "密码科学与技术"])
        mark = self._mark(mentor or cyber or grad)
        if re.search(r"(怎么联系|联系方式|联系导师|导师邮箱|导师电话)", question):
            return (
                f"导师联系方式不能用非官方信息随便回答。比较稳妥的路径是：先看海南大学研究生院官网的导师管理、研究生招生目录和学院联系方式，再进入目标学院官网的“师资队伍”“导师介绍”“研究方向”或招生通知核对{mark}。"
                f"如果页面没有公开邮箱或电话，就应通过学院研究生招生联系人咨询，不建议把第三方页面、旧年份截图或同名教师信息当成准确信息{self._mark(grad or mentor)}。"
            )
        if re.search(r"(网络空间安全|网安|密码|密码学院|网络空间安全学院|信息安全)", question):
            return (
                f"当前知识库没有收录海南大学网络空间安全学院（密码学院）完整、实时的官方导师姓名清单，所以不能直接列出导师名字，避免把过期网页或同名教师当成正式导师名单{mark}。"
                f"准确查询时应以学院官网“师资队伍/导师介绍/研究方向”、海南大学研究生院“导师管理”和当年研究生招生目录为准；导师招生资格、方向、名额和联系方式会随年份变化{self._mark(cyber or mentor or grad)}。"
            )
        if re.search(r"(有哪些导师|哪些导师|导师名单|导师队伍|导师介绍|研究生导师|硕士导师|博士导师)", question):
            return (
                f"海南大学导师不是一个全校统一的短名单，而是按学院、学科、硕士/博士层次、研究方向和招生年度划分。当前知识库只收录了学校师资规模、研究生院入口和导师查询路径，没有完整官方导师姓名库，因此不能直接编导师名单{mark}。"
                f"你需要先确定学院或专业，再到研究生院导师管理、当年招生目录和对应学院官网的师资队伍/导师介绍栏目核对；如果把目标学院官方导师页面导入知识库，系统就可以进一步按方向筛选导师{self._mark(mentor or grad)}。"
            )
        return (
            f"导师类问题应先区分“任课教师”“本科生导师/书院导师”和“研究生导师”。研究生导师尤其要看学院、专业、招生年度和研究方向，不能只凭学校整体师资规模回答{mark}。"
            f"如果你要查具体导师，请补充学院或专业，例如网络空间安全、密码科学与技术、计算机、法学等；系统会优先走研究生院导师管理、招生目录和学院官网师资队伍资料{self._mark(mentor or grad)}。"
        )

    def _graduate_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        degree = self._source_id_for(hits, ["一级学科博士点", "专业博士学位点", "一级学科硕士点", "专业硕士学位点", "博士后科研流动站"])
        scale = self._source_id_for(hits, ["硕士研究生", "博士研究生", "研究生规模"])
        grad = self._source_id_for_section(hits, ["研究生院官网", "研究生招生专业目录", "研究生复试线和复试方案", "考研报录比和参考书目", "复试名单、拟录取名单和调剂信息"]) or self._source_id_for(hits, ["研究生院官网", "研究生招生专业目录", "研究生复试线", "复试名单", "调剂信息", "考研报录比", "考研参考书目"])
        if re.search(r"(好考|难考|难度|考研难|研究生难)", question):
            return (
                f"海南大学研究生好不好考不能一概而论，要看学院、专业、年份、招生人数、报考人数、复试线、复试比例、调剂情况和导师方向；热门专业和优势方向通常竞争会更明显{self._mark(grad or degree)}。"
                f"比较稳妥的判断方法是先到研究生院和目标学院官网查当年招生目录、复试线、复试名单、拟录取名单、调剂公告和考试大纲，再结合自己的初试成绩、专业基础和复试准备情况判断{self._mark(grad or degree)}。"
            )
        if re.search(r"(专业目录|招生目录|研究生招生专业目录)", question):
            return f"海南大学研究生招生专业目录应在研究生院官网 https://gs.hainanu.edu.cn/ 的“研究生招生”栏目查看，重点看“硕士生招生”和“博士生招生”子栏目；专业目录每年可能更新，还要结合招生简章、学院通知和研招网核对{self._mark(grad)}。"
        if re.search(r"(复试线|复试分数线|复试方案)", question):
            return f"海南大学研究生复试线和复试录取工作方案一般在研究生院官网“硕士生招生”栏目以及相关学院官网发布，不同学院、专业、专项计划和年份差异很大，不能把某一年某专业分数当成长期标准{self._mark(grad)}。"
        if re.search(r"(报录比)", question):
            return f"海南大学考研报录比不一定每年以统一表格集中发布；如果研究生院或学院没有公开完整报录比，就不能编造固定数字，应优先看研究生院、学院公告，必要时咨询目标学院研究生招生联系人{self._mark(grad)}。"
        if re.search(r"(参考书|考试大纲|初试科目|复试科目)", question):
            return f"海南大学考研参考书目、考试大纲、初试科目和复试科目应查看当年招生专业目录、考试大纲、学院招生通知或学院联系方式；不同专业变化很大，不能用往年或其他学院资料代替{self._mark(grad)}。"
        if re.search(r"(复试名单|拟录取名单|录取名单)", question):
            return f"海南大学研究生复试名单、拟录取名单和录取公示应优先看研究生院官网“硕士生招生”栏目和目标学院官网，名单属于年度公告，发布时间会随当年招生进度变化{self._mark(grad)}。"
        if re.search(r"(调剂)", question):
            return f"海南大学研究生调剂信息应看研究生院官网“硕士生招生”栏目、目标学院官网和中国研究生招生信息网调剂系统；调剂专业、名额、条件和复试安排每年变化，必须以当年公告为准{self._mark(grad)}。"
        if re.search(r"(硕士点|博士点|学位点)", question):
            return (
                f"海南大学官网2026年4月更新的简介显示，学校有37个一级学科硕士学位授权点、28个硕士专业学位授权点、16个一级学科博士学位授权点、2个专业博士学位点和10个博士后科研流动站{self._mark(degree or grad)}。"
                f"具体到某个学科或专业学位类别，应查研究生院学科介绍、专业学位类别领域和当年招生目录{self._mark(grad or degree)}。"
            )
        return (
            f"海南大学已经形成比较完整的研究生培养体系，官网2026年4月简介显示，学校有一级学科博士点16个、专业博士学位点2个、博士后科研流动站10个，一级学科硕士点37个、专业硕士学位点28个{self._mark(degree)}。"
            f"学生规模方面，学校全日制学生中硕士研究生9652人、博士研究生2473人，说明研究生教育已经是学校办学的重要组成部分{self._mark(scale or degree)}。"
            "如果你关心具体专业能不能读研、导师方向或复试要求，仍然要以研究生院和对应学院当年招生目录为准。"
        )

    def _postgraduate_rate_answer(self, hits: Sequence[SearchHit]) -> str:
        rate = self._source_id_for(hits, ["保研率", "推免", "不能编造统一比例", "推免公示"])
        degree = self._source_id_for(hits, ["研究生培养体系", "硕士研究生", "博士研究生"])
        return (
            f"海南大学保研率不能随便给一个固定数字，因为整体保研率和各学院、各专业推免比例都会随年份变化，准确数据应看本科生院、研究生院、学院推免公示和当年推荐免试研究生工作通知{self._mark(rate)}。"
            f"可以确定的是，海南大学有本科、硕士、博士和博士后较完整的人才培养体系，具备继续深造的基础平台；但如果你关心某个专业的保研难度，必须看该学院近年的具体公示{self._mark(degree or rate)}。"
        )

    def _student_perspective_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        choose = self._source_id_for(hits, ["为什么选择海南大学", "适合关注海南大学的人群"])
        advantage = self._source_id_for(hits, ["最大优势", "双一流平台", "海南自由贸易港"])
        weakness = self._source_id_for(hits, ["最大不足", "需要谨慎比较"])
        atmosphere = self._source_id_for(hits, ["学习氛围", "老师是否负责", "同学竞争激烈"])
        opportunity = self._source_id_for(hits, ["成长机会", "科研或竞赛经历"])
        again = self._source_id_for(hits, ["如果重新选择一次", "重新选择"])
        if re.search(r"(为什么.*选择|当初选择)", question):
            return (
                f"如果用学生视角回答，可以说：我选择海南大学，主要是看重它的“双一流”建设高校平台、211工程建设背景、海南自由贸易港区位，以及海洋、热带农业、信息技术、网络安全、旅游管理、国际经贸等特色方向{self._mark(choose or advantage)}。"
                "如果我的目标专业正好和这些方向有关，海大会比单纯看排名更有吸引力。"
            )
        if re.search(r"(最大优势|优势是什么)", question):
            return f"可以说海南大学最大的优势是“双一流平台加海南自由贸易港区位”：它既有综合性大学和本硕博培养体系，也有海洋、热带农业、信息技术、旅游管理、国际经贸等区域特色场景{self._mark(advantage or choose)}。"
        if re.search(r"(最大不足|不足是什么|缺点)", question):
            return f"比较客观的说法是：海南大学和部分内地老牌强校相比，某些专业的全国顶尖影响力、一线城市实习密度和跨区域行业资源需要具体比较；同时多校区办学也会带来校区、交通和生活体验差异{self._mark(weakness)}。"
        if re.search(r"(学习氛围|老师负责|竞争激烈)", question):
            return f"学习氛围不能代表全校一刀切。更稳妥的回答是：不同学院、专业和班级差异很大，热门专业、考研保研、竞赛和奖学金会有竞争；如果主动参与课程、实验室、竞赛和科研训练，成长空间会更明显{self._mark(atmosphere)}。"
        if re.search(r"(科研|竞赛|成长机会|改变)", question):
            return f"不能编造个人经历，但可以说海南大学提供的成长机会主要来自课程学习、专业实践、科研平台、学科竞赛、社团活动、国际交流、海南自由贸易港场景、实习就业和研究生深造等方面，关键还在于学生是否主动争取{self._mark(opportunity)}。"
        if re.search(r"(重新选择|还会选择)", question):
            return f"如果重新选择一次，可以这样平衡表达：如果目标仍然是双一流平台、海南自由贸易港区位、信息技术或区域特色方向，我仍会认真考虑海南大学；如果目标变成一线城市实习密度或某个专业全国顶尖平台，就会把它和其他高校重新比较{self._mark(again or weakness)}。"
        return (
            f"这类问题适合用学生视角回答，但不能编造真实经历。可以围绕学校层次、专业匹配、海南自由贸易港区位、学习氛围、科研竞赛机会和个人主动性来组织表达{self._mark(choose or opportunity)}。"
        )

    def _employment_answer(self, hits: Sequence[SearchHit]) -> str:
        employment = self._source_id_for(hits, ["就业信息网", "就业指导", "招聘", "宣讲会", "毕业去向"])
        feature = self._source_id_for(hits, ["海南自由贸易港", "信息技术", "海洋", "热带农业", "旅游管理"])
        reputation = self._source_id_for(hits, ["全国认可度", "外省认可度", "华南区域", "双一流和211背景"])
        return (
            f"海南大学就业不能只看一个“就业率”数字，因为就业率和毕业去向每年都会变，而且不同专业、学历层次和城市选择差异很大；准确数据应看学校就业信息网、学院通知和当年就业质量报告{self._mark(employment)}。"
            f"从平台识别度看，海南大学有双一流和211工程建设背景，在海南省和华南区域认可度较明显，在外省也有一定识别度；但真正好不好找工作，更看专业能力、实习项目、证书、竞赛和岗位匹配{self._mark(reputation or feature)}。"
            f"如果目标方向和海南自由贸易港、海洋、热带农业、旅游管理、信息技术、网络安全、国际经贸等场景贴近，海大的区位特色会更容易转化成实践机会{self._mark(feature)}。"
        )

    def _college_comparison_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        compare = self._source_id_for(hits, ["院校对比", "广西大学", "贵州大学", "云南大学"])
        level = self._source_id_for(hits, ["双一流", "211", "学校层次", "全国档次"])
        major = self._source_id_for(hits, ["优势专业", "专业", "海南自由贸易港", "海洋", "热带农业"])
        if "广西大学" in question:
            guangxi = self._source_id_for(hits, ["和广西大学哪个好", "广西大学"])
            return (
                f"海南大学和广西大学都有211与双一流背景，不能简单说谁绝对更好；广西大学位于南宁，区域资源和工科、农学、区域经济等方向联系更紧，海南大学位于海南，特色更集中在海南自由贸易港、海洋、热带农业、旅游管理、国际经贸、法学和信息技术等方向{self._mark(guangxi or compare or level)}。"
                f"如果你想去华南或海南发展、关注海洋热带农业、自贸港、旅游管理、法学、计算机和网安，可以重点比较海南大学；如果目标专业和广西大学强势方向或南宁城市资源更匹配，就应结合专业排名、分数位次和就业区域再选{self._mark(major or guangxi or compare)}。"
            )
        if "贵州大学" in question:
            guizhou = self._source_id_for(hits, ["和贵州大学哪个好", "贵州大学"])
            return (
                f"海南大学和贵州大学都有211与双一流背景，选择重点应放在专业和城市上；贵州大学位于贵阳，区域特色常和大数据、山地农业、材料、矿业、生态等方向有关，海南大学则更突出自贸港、海洋、热带农业、旅游管理、国际经贸、信息技术和网络安全{self._mark(guizhou or compare or level)}。"
                f"所以如果你看重海南区位和自贸港应用场景，海南大学更值得重点考虑；如果你目标专业更贴近贵州大学优势方向或想在西南发展，就要把贵州大学放在更靠前的位置比较{self._mark(major or guizhou or compare)}。"
            )
        if "云南大学" in question:
            yunnan = self._source_id_for(hits, ["和云南大学哪个好", "云南大学"])
            return (
                f"海南大学和云南大学都有211与双一流背景，但特色不同；云南大学位于昆明，生态学、民族学、边疆区域研究、生物多样性等方向更有辨识度，海南大学则更突出海南自由贸易港、海洋、热带农业、旅游管理、国际经贸、法学和信息技术场景{self._mark(yunnan or compare or level)}。"
                f"如果你选的是生态、生物多样性、民族学等方向，应认真比较云南大学；如果关注海洋、热带农业、自贸港、旅游管理、法学、计算机或网安，海南大学的区位和应用场景更贴近{self._mark(major or yunnan or compare)}。"
            )
        return (
            f"这类院校对比不能只看学校名气，海南大学的核心标签是双一流、211工程建设背景、海南省属综合性重点大学和海南自由贸易港区位{self._mark(level or compare)}。"
            f"更合理的比较顺序是：先看目标专业，再看城市和就业区域，然后比较分数位次、培养方案、校区、升学就业和个人偏好{self._mark(major or compare)}。"
        )

    def _development_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        free_port = self._source_id_for_section(hits, ["海南自由贸易港影响"]) or self._source_id_for(hits, ["海南自由贸易港影响", "海南自由贸易港"])
        tier1 = self._source_id_for(hits, ["去北上广深就业", "北上广深"])
        reputation = self._source_id_for(hits, ["华南和全国认可度", "全国认可度", "华南"])
        international = self._source_id_for(hits, ["国际交流和出国深造", "国际合作", "出国深造"])
        enterprise = self._source_id_for(hits, ["企业合作", "产学研"])
        stay = self._source_id_for(hits, ["留在海南发展", "毕业生就业去向"])
        if re.search(r"(自贸港|自由贸易港)", question):
            return f"海南自由贸易港建设对海南大学学生的影响，主要体现在区域发展场景更多：国际经贸、法学、公共管理、旅游管理、信息技术、网络安全、数据治理、海洋资源、热带农业等方向更容易和海南本地政策与产业结合；但它不是自动就业优势，仍要靠专业能力和实习经历转化{self._mark(free_port)}。"
        if re.search(r"(北上广深|一线城市)", question):
            return f"海南大学学生去北上广深就业不能简单说有绝对优势或劣势。学校双一流和211背景有一定识别度，但一线城市更看专业能力、项目经历、实习经历、学历层次和岗位匹配，计算机、网络安全、法学、国际经贸等方向尤其要提前准备实习和作品{self._mark(tier1)}。"
        if re.search(r"(认可度|华南|全国)", question):
            return f"海南大学作为国家“双一流”建设高校和有211工程建设背景的高校，在全国有一定识别度；在海南省和华南区域，它的区位和自由贸易港背景更突出。但认可度会因行业、城市、专业和个人能力不同而变化，不能等同于所有专业都强{self._mark(reputation)}。"
        if re.search(r"(国际交流|出国|留学|海外)", question):
            return f"海南大学有国际合作基础，官网2026年4月更新的简介显示，学校与54个国家和地区的294所境外高校及科研机构建立合作关系，每年招收国际学生1000余人，并建有3所孔子学院；具体交换、出国深造和中外合作项目要看当年国际交流和学院通知{self._mark(international)}。"
        if re.search(r"(企业合作|校企|实习)", question):
            return f"海南大学企业合作机会通常和学院、专业及区域产业有关，海南自由贸易港、海洋、热带农业、旅游管理、信息技术、网络安全、生命健康等方向更容易形成校地校企和产学研合作场景，具体项目要看学院通知、就业信息网和企业宣讲{self._mark(enterprise)}。"
        if re.search(r"(留在海南|留海南)", question):
            return f"毕业后是否留在海南，取决于专业、就业机会、家庭因素、城市偏好和个人职业规划。海南自由贸易港建设会吸引部分学生留在海南发展，也会有人选择北上广深、华南其他城市、读研深造或回生源地{self._mark(stay)}。"
        return f"海南大学的发展机会主要和双一流平台、海南自由贸易港、海洋与热带农业、信息技术、网络安全、旅游管理、国际经贸等方向有关；但机会能否变成个人优势，还取决于专业选择、实习科研经历和求职准备{self._mark(free_port or reputation)}。"

    def _research_support_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        platform = self._source_id_for(hits, ["科研平台", "代表性平台", "国家级科研平台"])
        undergrad = self._source_id_for(hits, ["本科生科研和竞赛机会", "本科生科研", "竞赛机会"])
        teacher = self._source_id_for(hits, ["老师科研水平", "师资规模", "国家级人才"])
        if re.search(r"(老师|教师|科研水平)", question):
            return f"海南大学老师科研水平可以从师资和平台看：官网2026年4月更新的简介显示学校有教职工3327人、高级职称教师1993人、博士学位教师2555人、国家级人才93人，并拥有院士、国家级教学名师、杰青、长江学者等人才；但具体到某门课或某位导师，还要看学院和课题组{self._mark(teacher)}。"
        if re.search(r"(本科生科研|科研支持|竞赛|学科竞赛)", question):
            return f"海南大学具备本科生科研和竞赛的基础条件，但机会多少会因学院、专业、年级和老师团队不同而变化。比较可靠的做法是关注学院通知、实验室招新、大学生创新创业训练计划、学科竞赛报名和导师课题组信息{self._mark(undergrad or platform)}。"
        return f"海南大学科研基础比较明显，学校建有国家级和省部级科研平台，方向覆盖海洋、热带农业、生命健康、生态环境、材料化工、信息技术、网络安全等；学生能否参与科研，主要取决于学院资源和个人主动性{self._mark(platform)}。"

    def _geo_life_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        sea = self._source_id_for(hits, ["离海近不近", "海甸校区"])
        beach = self._source_id_for(hits, ["会不会天天去海边"])
        climate = self._source_id_for(hits, ["夏天与台风", "热带气候", "台风"])
        tourism = self._source_id_for(hits, ["旅游氛围会不会影响学习"])
        traffic = self._source_id_for(hits, ["周边交通与市区距离", "交通查询"])
        cost = self._source_id_for(hits, ["生活成本", "固定支出"])
        if re.search(r"(离海|海边)", question):
            if re.search(r"(夏天|热|台风|天气)", question):
                return (
                    f"海南大学海甸校区在海口海甸岛区域，整体上比较容易接触海口滨海环境；但不同校区位置不同，不能用海甸校区代表所有校区{self._mark(sea)}。"
                    f"气候方面，海南属于热带气候环境，夏季炎热、湿度较高是需要适应的特点，也可能遇到台风和暴雨天气，遇到极端天气要以学校通知和气象预警为准{self._mark(climate or sea)}。"
                )
            return f"海南大学海甸校区在海口海甸岛区域，整体上比较容易接触海口滨海环境；但海南大学有多个校区，儋州、观澜湖、崖州、保亭等地点不能用同一个“离海距离”概括{self._mark(sea)}。"
        if re.search(r"(天天去海边|经常去海边)", question):
            return f"在海南上大学不等于天天去海边，学生日常仍以课程、实验、作业、考试、科研、竞赛和社团活动为主；去不去海边更多取决于校区、课余时间、交通方式和个人习惯{self._mark(beach)}。"
        if re.search(r"(夏天|热|台风|天气)", question):
            return f"海南大学所在的海南属于热带气候环境，夏季炎热、湿度较高是需要适应的生活特点；海南也可能受台风和暴雨影响，遇到极端天气时应以学校通知、气象预警和安全管理要求为准{self._mark(climate)}。"
        if re.search(r"(旅游氛围|影响学习)", question):
            return f"海南有旅游城市和海岛生活氛围，但大学学习是否受影响主要取决于个人自律、专业要求、课程压力、学院管理和同伴环境。海南的环境适合生活体验，但不会让专业学习自动变轻松{self._mark(tourism)}。"
        if re.search(r"(交通方便|市区|远不远|周边交通)", question):
            return f"海甸校区位于海口市美兰区人民大道58号，接近海口城市生活区；但不同校区交通差异较大，儋州、观澜湖、崖州、保亭等地点要按具体地址导航，不能只用一个“海南大学”地址判断{self._mark(traffic)}。"
        if re.search(r"(生活成本|消费|生活费)", question):
            return f"海南大学生活成本要分固定支出和日常支出：普通专业学费和住宿费比较清楚，中外合作办学和软件工程（NIIT）费用更高；日常生活费受校区、饮食、交通和个人消费习惯影响，没有统一官方数字{self._mark(cost)}。"
        return f"海南大学生活体验和校区、气候、交通、专业安排都有关。海甸校区在海口，其他校区分布在儋州、观澜湖、崖州、保亭等地点，所以回答生活问题时最好先确认具体校区{self._mark(sea or traffic)}。"

    def _campus_life_answer(self, question: str, hits: Sequence[SearchHit]) -> str:
        service = self._source_id_for(hits, ["网上服务大厅", "校园网", "VPN", "邮箱", "校历", "图书馆", "后勤"])
        dining = self._source_id_for_section(hits, ["海南大学食堂怎么样"]) or self._source_id_for(hits, ["食堂", "餐饮", "后勤", "校区"])
        dorm = self._source_id_for_section(hits, ["海南大学宿舍会不会断电，有没有独立卫浴", "海南大学宿舍有独立卫浴吗", "海南大学宿舍会限电吗", "海南大学宿舍晚上会断电吗", "宿舍独立卫浴、空调和限电", "宿舍条件", "海南大学宿舍条件怎么样", "海南大学宿舍有空调吗", "海南大学宿舍是几人间"]) or self._source_id_for(hits, ["独立卫浴", "独卫", "宿舍条件", "四人间学生公寓1450", "六人间学生公寓1050", "住宿费标准"])
        dorm_management = self._source_id_for_section(hits, ["海南大学有宵禁吗", "海南大学宿舍几点关门", "海南大学晚上能不能晚归", "海南大学可以夜不归宿吗", "海南大学查寝吗", "海南大学会熄灯吗"]) or self._source_id_for(hits, ["宵禁", "门禁", "晚归", "归寝", "查寝", "外宿", "宿舍管理", "学生手册"])
        new_student = self._source_id_for_section(hits, ["军训多久", "新生开学时间和录取通知书", "新生宿舍怎么分配", "宿舍独立卫浴、空调和限电"]) or self._source_id_for(hits, ["军训多久", "新生开学时间", "录取通知书", "新生宿舍怎么分配", "宿舍独立卫浴、空调和限电"])
        library = self._source_id_for_section(hits, ["海南大学图书馆电子资源怎么用", "图书馆开放时间", "图书馆预约座位"]) or self._source_id_for(hits, ["图书馆开放时间", "图书馆预约座位", "电子资源导航", "CARSI资源共享", "远程访问", "移动图书馆"])
        network = self._source_id_for_section(hits, ["校园网和收费"]) or self._source_id_for(hits, ["校园网和收费", "校园网", "VPN", "信息化服务中心"])
        calendar = self._source_id_for_section(hits, ["海南大学啥时候开学", "海南大学什么时候开学", "海南大学校历在哪里看", "海南大学新生什么时候报到", "海南大学在校生什么时候返校", "海南大学寒暑假什么时候放", "回答开学时间问题的标准说法"]) or self._source_id_for(hits, ["开学", "返校", "注册", "校历", "寒暑假", "新生入学须知", "录取通知书"])
        routine = self._source_id_for_section(hits, ["海南大学有校园跑吗", "海南大学需要晨跑吗", "海南大学有早自习吗", "海南大学大一要早自习吗", "海南大学有晚自习吗", "海南大学会点名吗", "海南大学活动打卡多吗", "回答校园跑和早自习问题的标准说法"]) or self._source_id_for(hits, ["校园跑", "晨跑", "体育打卡", "阳光体育", "早自习", "早读", "晚自习", "活动打卡", "第二课堂", "班会考勤"])
        if re.search(r"(开学|什么时候开学|啥时候开学|几号开学|哪天开学|返校|开学注册|注册|报到时间|寒暑假|寒假|暑假|放假)", question):
            if re.search(r"(寒暑假|寒假|暑假|放假)", question):
                return f"海南大学寒假、暑假和放假时间应以当年校历和学校通知为准，不能凭往年经验给固定日期。你可以从海南大学官网、本科生院官网的“校历”入口，或学院通知、教务系统查看；如果涉及研究生，还应同步看研究生院和学院通知{self._mark(calendar or service)}。"
            if re.search(r"(返校|开学注册|注册)", question):
                return f"海南大学在校生返校和开学注册时间，应以当年校历、本科生院或研究生院通知、教务系统和学院通知为准。不同年级、校区、考试周、实习实践或研究生安排可能不同，所以不能把新生报到时间当成所有学生的返校时间{self._mark(calendar or service)}。"
            if re.search(r"(新生|报到|报到时间)", question):
                return f"海南大学新生报到和开学时间，应以录取通知书、新生入学须知、本科招生网、学院迎新通知和辅导员官方消息为准；报到校区、宿舍安排、军训安排也可能随专业、学院和校区变化，不能只给一个全校固定日期{self._mark(calendar or new_student or service)}。"
            return (
                f"海南大学什么时候开学要先分清你问的是新生报到还是在校生返校注册。"
                f"如果是新生，应看录取通知书、新生入学须知、本科招生网和学院迎新通知；如果是在校生，应看当年校历、本科生院或研究生院通知、教务系统和学院通知。"
                f"当前知识库不能直接确认某一年某一类学生的具体开学日期，所以不应编造固定日期{self._mark(calendar or new_student or service)}。"
            )
        if re.search(r"(独立卫浴|独卫|限电|断电|空调|几人间|宿舍.*条件|住宿.*条件)", question):
            facility = self._source_id_for_section(hits, ["海南大学宿舍会不会断电，有没有独立卫浴", "海南大学宿舍有独立卫浴吗", "海南大学宿舍会限电吗", "海南大学宿舍晚上会断电吗", "宿舍独立卫浴、空调和限电", "宿舍条件"]) or dorm or new_student or dorm_management or service
            return (
                f"海南大学宿舍会不会断电、有没有独立卫浴，不能用一个全校统一答案概括，因为不同校区、学院、年级、宿舍楼和当年住宿资源会有差异。"
                f"当前比较稳定的公开信息是住宿费标准：2026年本科招生章程列出四人间学生公寓1450元/生/学年、六人间学生公寓1050元/生/学年；"
                f"至于是否独卫、是否空调、是否限电或夜间断电，应以新生入学须知、后勤住宿通知、学院通知和实际分配宿舍楼公告为准{self._mark(facility)}。"
            )
        if re.search(r"(校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤|点名)", question):
            if re.search(r"(校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育)", question):
                return f"目前知识库没有检索到海南大学面向所有校区、所有学院和所有年级统一公开的“校园跑/晨跑”固定制度，所以不能编具体次数、里程、时间段或打卡平台。更稳妥的说法是：体育课、体质健康测试、阳光体育、学院或书院活动可能涉及跑步、运动打卡或体育锻炼，是否强制以及是否影响成绩，要以当年体育课教师、体育学院、学院、书院和辅导员通知为准{self._mark(routine or service)}。"
            if re.search(r"(早自习|早读|晚自习)", question):
                return f"海南大学是否早自习或晚自习不能用一个全校统一答案概括。当前知识库没有检索到覆盖所有本科生的统一早自习制度；这类安排通常和学院、书院、专业年级、班级学风建设、考研或英语学习要求有关，可能只在部分班级或阶段执行，应以辅导员、学院、书院和班级通知为准{self._mark(routine or service)}。"
            return f"海南大学课堂点名、活动打卡、讲座签到、第二课堂、班会考勤等日常要求会随课程、学院、书院、年级和活动类型变化。系统不能编造全校统一频率或次数；更可靠的做法是看课程大纲、任课教师要求、学生手册、学院/书院通知和辅导员消息{self._mark(routine or service)}。"
        if re.search(r"(宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|夜不归宿|宿舍几点关|几点关门|宿舍管理|宿管)", question):
            if re.search(r"(查寝|晚点名|归寝)", question):
                return f"海南大学是否查寝、是否晚点名或如何做归寝登记，不能用一个全校统一答案概括。公开资料里没有检索到适用于所有校区和所有书院的固定查寝频率；这类安排通常会随校区、书院、学院、年级、宿舍楼和阶段性安全管理要求变化，应以书院/学院通知、辅导员要求、宿舍楼公告和宿管实际安排为准{self._mark(dorm_management or dorm)}。"
            if re.search(r"(晚归|外宿|夜不归宿|请假)", question):
                return f"海南大学晚归、外宿或夜不归宿不能理解成可以随意处理。具体是否需要登记、请假或报备，要看学生手册、书院/学院通知、辅导员要求和宿舍管理规定；如果确实需要晚归或外宿，稳妥做法是提前向辅导员或书院说明并按流程报备{self._mark(dorm_management or dorm)}。"
            if re.search(r"(几点|时间|关门|熄灯)", question):
                return f"海南大学宿舍门禁、关门或熄灯时间不能用一个全校统一时间回答。公开资料里没有检索到适用于所有校区和所有宿舍楼的统一时间；具体安排会随校区、书院、楼栋、节假日和后勤管理要求变化，应以新生入学须知、学生手册、书院/学院通知、宿舍楼公告和宿管要求为准{self._mark(dorm_management or dorm)}。"
            return f"目前知识库没有检索到海南大学官方公开发布的全校统一“宵禁时间”。更准确的说法是：海南大学不同校区、书院、学院、年级和宿舍楼可能有不同的门禁、晚归登记、归寝检查、外宿请假和安全管理要求，不能直接说全校绝对有或绝对没有宵禁；如果你想确认个人情况，应看新生入学须知、学生手册、书院/学院通知、宿舍楼公告，或者问辅导员和宿管{self._mark(dorm_management or dorm)}。"
        if re.search(r"(军训)", question):
            return f"海南大学军训多久要以当年新生入学须知、学生工作部、学院通知和军训工作安排为准；不同年份、校区、天气和教学安排都可能调整，不能把往年经验当成固定答案{self._mark(new_student)}。"
        if re.search(r"(开学时间|报到时间|录取通知书|通知书什么时候发)", question):
            return f"海南大学新生开学时间、报到时间和录取通知书发放时间，应看本科招生网、录取查询系统、新生入学须知和学院通知；通知书会随录取批次、地区邮寄和招生进度变化，不能给一个固定日期{self._mark(new_student)}。"
        if re.search(r"(宿舍.*分配|可以选宿舍|选宿舍|独立卫浴|独卫|限电|空调|几人间)", question):
            return f"海南大学宿舍分配和条件要按校区、学院、专业、年级、楼栋和当年住宿资源看。2026年本科招生章程公布的住宿费标准是四人间学生公寓1450元/生/学年、六人间学生公寓1050元/生/学年；至于是否能选宿舍、是否有独立卫浴、空调、限电或具体几人间，应以新生入学须知、住宿通知和后勤安排为准{self._mark(dorm or new_student or service)}。"
        if re.search(r"(校园网|网费|上网|VPN|邮箱)", question, re.IGNORECASE):
            return f"海南大学校园网、VPN和邮箱等服务应查看信息化服务中心、网上服务大厅、校园网服务页面或新生入学须知；是否收费、套餐怎么办理、账号如何认证会随政策和服务商变化，以最新说明为准{self._mark(network or service)}。"
        if re.search(r"(图书馆.*开放时间|开放时间)", question):
            return f"海南大学图书馆开放时间应以图书馆官网为准。当前知识库记录：海甸校区图书馆部分书库开放时间为周一至周日7:40-22:30，儋州馆自修室为7:00-22:30，观澜湖馆为8:00-22:30；节假日和特殊区域开放时间要看图书馆通知{self._mark(library or service)}。"
        if re.search(r"(预约座位|座位预约|我的图书馆|移动图书馆)", question):
            return f"海南大学图书馆座位预约、我的图书馆、移动图书馆、自助服务和远程访问等入口应从图书馆官网进入；是否需要预约、预约规则、开放区域和假期规则会变化，以图书馆官网和公众号通知为准{self._mark(library or service)}。"
        has_dining = bool(re.search(r"(食堂|餐厅|餐饮|饭堂|吃饭)", question))
        has_dorm = bool(re.search(r"(宿舍|住宿)", question))
        if has_dining and has_dorm:
            return (
                f"海南大学宿舍和食堂都要按具体校区、学院、年级和学期安排来看，公开资料没有给出各校区宿舍条件和食堂窗口的完整、稳定名单，所以不直接编具体宿舍楼或食堂名称{self._mark(dining or service)}。"
                f"更可靠的查询顺序是：先确认专业所在校区，再看录取通知、新生入学须知、学院通知、后勤服务、校园卡平台和现场公告；因为住宿安排、食堂窗口和营业时间都会随校区与学期变化{self._mark(service or dining)}。"
            )
        if has_dining:
            return (
                f"关于海南大学食堂，我现在掌握的公开资料没有给出各校区食堂和窗口的完整、稳定名单，所以不直接编食堂名称{self._mark(dining)}。"
                "更可靠的做法是按你所在校区查看后勤服务、校园卡平台、校内通知或现场公告，因为食堂窗口、营业时间和假期安排会随校区与学期变化。"
            )
        if has_dorm:
            return (
                f"海南大学住宿情况要按校区、学院、年级和当年安排来看，不能把某一种宿舍条件当成所有学生都一样。2026年本科招生章程公布的住宿费标准是四人间学生公寓1450元/生/学年、六人间学生公寓1050元/生/学年，崖州校区住宿费参照三亚崖州湾科技城管理局有关标准执行{self._mark(dorm or service or dining)}。"
                "具体楼栋、空调、独卫、限电和分配方式，应看录取通知、新生入学须知、学院通知和后勤住宿安排。"
            )
        return (
            f"海南大学校园生活服务可以重点从学校官网公共服务入口、图书馆、网上服务大厅、校园网、VPN、邮箱、校历、校园卡和后勤通知等渠道查{self._mark(service)}。"
            "食堂、宿舍、快递、校医院等信息会受校区和学期影响，最好按海甸、儋州、观澜湖、崖州等具体地点查询最新通知。"
        )

    def _source_id_for_section(self, hits: Sequence[SearchHit], sections: Sequence[str]) -> str:
        for i, hit in enumerate(hits, start=1):
            if any(section in hit.chunk.section for section in sections):
                return f"S{i}"
        return ""

    def _source_id_for(self, hits: Sequence[SearchHit], patterns: Sequence[str]) -> str:
        for i, hit in enumerate(hits, start=1):
            haystack = " ".join([hit.chunk.title, hit.chunk.section, hit.chunk.source_uri, hit.chunk.text])
            if "信息来源" in hit.chunk.section:
                continue
            if any(re.search(pattern, haystack, re.IGNORECASE) for pattern in patterns):
                return f"S{i}"
        return ""

    def _mark(self, source_id: str) -> str:
        return f" [{source_id}]" if source_id else ""

    def _with_citation(self, sent: str, source_idx: int) -> str:
        sent = sent.strip()
        if re.search(r"\[S\d+\]$", sent):
            return sent
        return f"{sent} [S{source_idx}]"

    def _is_answer_candidate(self, question: str, sent: str) -> bool:
        clean = sent.strip()
        if not clean or len(clean) < 12:
            return False
        if clean.startswith("#") or re.match(r"^[-*]\s*#{1,6}\s+", clean):
            return False
        if re.search(r"https?://", clean, re.IGNORECASE):
            return False
        if re.search(r"[:：]\s*$", clean):
            return False
        low_value = [
            r"^信息来源",
            r"本文档根据",
            r"用于.*回答",
            r"示例问题",
            r"问题清单",
            r"可以问",
            r"本知识库",
            r"课程PPT",
            r"实验说明",
            r"论文阅读",
            r"RAG",
            r"混合检索",
            r"动态更新",
            r"系统设计",
            r"工程流程",
            r"程序",
            r"代码",
        ]
        if any(re.search(pattern, clean, re.IGNORECASE) for pattern in low_value):
            return False
        return self._matches_intent_scope(question, clean)

    def _matches_intent_scope(self, question: str, sent: str) -> bool:
        checks = [
            (self._is_academy_question, r"(书院|书院制|双院协同|学生社区|椰风|乘风|凤翔|子衿|青云|南海|淳明|海德|天工|朴诚|中和|今朝|晨曦|丹心|檀雅|崖州)"),
            (self._is_location_question, r"(地址|位置|校区|海口|美兰|人民大道|海甸|儋州|观澜湖|城西|崖州|保亭)"),
            (self._is_campus_life_question, r"(食堂|餐饮|宿舍|住宿|宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|宿舍管理|宿管|开学|返校|注册|报到|寒暑假|寒假|暑假|放假|校历|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤|图书馆|网上服务大厅|校园网|VPN|邮箱|后勤|校园卡|校医院|服务)"),
            (self._is_culture_question, r"(校训|校徽|校歌|大学精神|校园文化|海纳百川|大道致远)"),
            (self._is_graduate_question, r"(研究生|硕士|博士|学位点|博士后|导师|研究生院)"),
            (self._is_employment_question, r"(就业|招聘|宣讲会|实习|升学|毕业去向|职业发展|就业信息网)"),
            (self._is_academic_question, r"(排名|软科|校友会|学科|ESI|一流本科|王牌|优势|强势|实力)"),
        ]
        for detector, pattern in checks:
            if detector(question):
                return bool(re.search(pattern, sent, re.IGNORECASE))
        return True

    def _clean_sentence(self, sent: str) -> str:
        clean = sent.strip()
        clean = re.sub(r"^[-*]\s+", "", clean)
        clean = re.sub(r"^\d+[.)、]\s+", "", clean)
        return re.sub(r"\s+", " ", clean).strip()

    def _is_location_question(self, question: str) -> bool:
        if re.search(r"(书院|书院制|双院协同|学生社区)", question):
            return False
        if re.search(r"(在哪里查|哪里查|在哪查|怎么查|怎么看|查询|入口|官网|系统|奖助学金|奖学金|助学金|资助|勤工助学|绿色通道|就业信息|就业资讯|招聘|宣讲会|双选会|实习信息|毕业去向|就业率)", question):
            return False
        if re.search(r"(招生计划|招生信息|招生章程|录取|学费|消费|生活费|就业|专业|研究生|校训|排名|食堂|宿舍)", question) and not re.search(
            r"(校区|地址|位置|哪个城市|人民大道|海甸|儋州|观澜湖|城西|崖州|保亭)",
            question,
        ):
            return False
        return bool(re.search(r"(在哪|哪里|哪个城市|地址|位置|校区|海甸|儋州|观澜湖|城西|崖州|保亭|人民大道|美兰区)", question))

    def _is_portal_question(self, question: str) -> bool:
        return bool(re.search(r"(官网入口|官网|教务系统|教务处|本科生院|研究生院官网|研究生招生官网|招生信息网官网|本科招生网|网上服务大厅|ehall|校历在哪里|校园地图怎么看|图书馆官网|电子资源|远程访问|移动图书馆|我的图书馆|馆藏目录|数字资源|文献传递)", question, re.IGNORECASE))

    def _is_student_policy_question(self, question: str) -> bool:
        return bool(re.search(r"(部属高校|归哪个部门管|直属高校|规矩|校规|规定|规则|纪律|学生手册|学生管理|课堂考勤|考勤|迟到|早退|请假|旷课|考试纪律|考试作弊|作弊|考场纪律|诚信考试|学术诚信|违纪|处分|申诉|转专业|大一可以转专业|绩点|GPA|奖助学金|奖学金|助学金|资助|勤工助学|学费补助|绿色通道|国家奖学金|保研条件|保研去向|推免条件|交换生|中外合作办学)", question, re.IGNORECASE))

    def _is_academy_question(self, question: str) -> bool:
        return bool(re.search(r"(书院|书院制|双院协同|学生社区|椰风书院|乘风书院|凤翔书院|子衿书院|青云书院|南海书院|淳明书院|海德书院|天工书院|朴诚书院|中和书院|今朝书院|晨曦书院|丹心书院|檀雅书院|崖州书院)", question))

    def _is_transport_question(self, question: str) -> bool:
        return bool(re.search(r"(怎么去|如何去|路线|交通|导航|到海南大学|去海南大学|去海大|机场|高铁|动车|火车站|车站|报到|新生入学|入学须知|报到地点)", question))

    def _is_surroundings_question(self, question: str) -> bool:
        if re.search(r"(书院|学院|双院协同|学生社区|特点|特色|优势|亮点|辨识度)", question):
            return False
        return bool(re.search(r"(周边|附近|周围|旁边|有啥|有什么|好玩|逛|商圈|公园|白沙门|生活圈|吃喝|买东西|租房|房租|租金|商场|酒店|宾馆|景点|美食)", question))

    def _is_admission_plan_question(self, question: str) -> bool:
        return bool(re.search(r"(招生计划|招多少|招生人数|计划人数|分省|分省分专业|报考计划|招生章程|招生简章|招生信息网|录取查询|录取进程|录取结果|咨询电话|招生电话)", question))

    def _is_admission_rule_question(self, question: str) -> bool:
        return bool(re.search(r"(录取规则|调档|投档|志愿|专业级差|分数优先|体检限制|色盲|色弱|色觉|转专业|退档|外语语种|选科|选考科目|物理化学)", question))

    def _is_cost_question(self, question: str) -> bool:
        if re.search(r"(校园网|VPN|邮箱|上网|网费)", question, re.IGNORECASE):
            return False
        return bool(re.search(r"(学费|收费|住宿费|多少钱|消费|生活费|花销|开销|生活成本|贵不贵|一个月多少钱|月消费|学费.*怎么样|收费.*怎么样)", question))

    def _is_score_question(self, question: str) -> bool:
        return bool(re.search(r"(多少分|分数线|历年分数|录取分|位次|最低分|投档线|几分能上|能不能上|够不够上海南大学|2025.*(分数|录取)|各专业录取|河南录取|山东录取|广东录取|四川录取|海南录取)", question))

    def _is_recommendation_question(self, question: str) -> bool:
        return bool(re.search(r"(推荐.*海南大学|海南大学.*(推荐|值得读|值得上|值得报|建议报|适合我|适合什么样的人|适合哪些人|怎么样|好不好|好吗|评价|真实评价|强吗)|海大.*(推荐|值得读|值得上|值得报|建议报|适合我|适合什么样的人|适合哪些人|怎么样|好不好|好吗|评价|真实评价|强吗)|你觉得海南大学)", question))

    def _is_feature_question(self, question: str) -> bool:
        return bool(re.search(r"(海南大学|海大).*(特点|特色|优势|亮点|辨识度|有什么特别|有什么不一样|有什么不同)", question))

    def _is_school_level_question(self, question: str) -> bool:
        return bool(re.search(r"(985|211|双一流|什么层次|全国排名|排名多少|什么档次|档次|重点大学|一本|公办|民办|部省合建|海南省.*地位|省内.*地位|是不是.*重点大学)", question))

    def _is_university_overview_question(self, question: str) -> bool:
        if re.search(r"(招生|录取|学费|就业|宿舍|食堂|校训|排名|专业|研究生|在哪|校区)", question):
            return False
        return bool(re.search(r"(介绍.*海南大学|海南大学.*(介绍|简介|概况|基本情况|办学层次|什么学校)|海大.*(介绍|简介|概况))", question))

    def _is_numbers_question(self, question: str) -> bool:
        return bool(re.search(r"(校园面积|占地|多少亩|建筑面积|多少学生|多少人|学生数|有多少专业|本科专业数量|几个学院|学院数量|书院|图书馆|馆藏)", question))

    def _is_academic_question(self, question: str) -> bool:
        return bool(re.search(r"(实力|排名|软科|校友会|世界排名|QS|THE|ARWU|学科|学科评估|王牌专业|优势专业|强势专业|双一流学科|一流本科|ESI|专业强|哪个专业好|最好的专业)", question, re.IGNORECASE))

    def _is_major_question(self, question: str) -> bool:
        return bool(re.search(r"(专业|有哪些专业|人工智能|计算机|网络空间|网安|密码|软件|大数据|信息安全|智能科学|电子信息|通信工程|海洋|热带农业|农学|旅游管理|法学|报什么专业|专业介绍|专业怎么样|最好的专业)", question))

    def _is_culture_question(self, question: str) -> bool:
        return bool(re.search(r"(校训|校徽|校歌|大学精神|海大精神|校园文化|校风|视觉形象)", question))

    def _is_mentor_question(self, question: str) -> bool:
        return bool(re.search(r"(导师名单|导师队伍|导师介绍|导师方向|研究方向|研究生导师|硕士导师|博士导师|有哪些导师|哪些导师|导师怎么联系|导师联系方式|导师管理|联系导师|导师邮箱|导师电话|师资队伍|教师团队|导师)", question))

    def _is_graduate_question(self, question: str) -> bool:
        return bool(re.search(r"(研究生|硕士|博士|学位点|博士后|研究生院|保研|考研|读研|专硕|学硕|专业目录|招生目录|复试线|复试名单|复试方案|报录比|参考书目|考试大纲|调剂信息|调剂)", question))

    def _is_postgraduate_rate_question(self, question: str) -> bool:
        return bool(re.search(r"(保研率|推免率|保研.*怎么样|推免.*怎么样|保研名额|推免名额)", question))

    def _is_student_perspective_question(self, question: str) -> bool:
        return bool(re.search(r"(为什么.*选择.*海南大学|为什么.*选择.*海大|最大优势|最大不足|学习氛围|老师负责|竞争激烈|参加过哪些科研|参加过哪些竞赛|成长机会|最大改变|重新选择|还会选择|个人体验|读书.*改变|当初选择)", question))

    def _is_employment_question(self, question: str) -> bool:
        return bool(re.search(r"(就业|就业率|就业质量|招聘|宣讲会|实习|升学|毕业去向|职业发展|就业指导|好找工作|毕业好找工作)", question))

    def _is_development_question(self, question: str) -> bool:
        return bool(re.search(r"(自贸港|自由贸易港|北上广深|一线城市|企业合作|校企|认可度|外省认可度|华南地区|全国认可|留在海南|留海南|国际交流|出国|海外|留学)", question))

    def _is_college_comparison_question(self, question: str) -> bool:
        return bool(re.search(r"(和广西大学哪个好|和贵州大学哪个好|和云南大学哪个好|广西大学.*海南大学|贵州大学.*海南大学|云南大学.*海南大学|海南大学.*广西大学|海南大学.*贵州大学|海南大学.*云南大学)", question))

    def _is_research_support_question(self, question: str) -> bool:
        return bool(re.search(r"(本科生科研|科研支持|竞赛机会|学科竞赛|老师.*科研|教师.*科研|科研水平)", question))

    def _is_geo_life_question(self, question: str) -> bool:
        return bool(re.search(r"(离海|海边|天天去海边|夏天|特别热|台风|旅游氛围|影响学习|交通方便|市区|远不远|周边交通|生活成本)", question))

    def _is_campus_life_question(self, question: str) -> bool:
        return bool(re.search(r"(食堂|餐厅|餐饮|饭堂|吃饭|宿舍|住宿|宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|夜不归宿|宿舍管理|宿管|独立卫浴|独卫|限电|空调|选宿舍|校医院|快递|校园卡|超市|校园生活|生活服务|图书馆|开放时间|预约座位|座位预约|馆藏|校园网|VPN|邮箱|校历|网上服务大厅|后勤|新生报到|入学手续|军训|开学|开学时间|什么时候开学|啥时候开学|几号开学|哪天开学|返校|注册|开学注册|报到时间|录取通知书|寒暑假|寒假|暑假|放假|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤|点名)", question, re.IGNORECASE))

    def _intent_terms(self, question: str) -> List[str]:
        groups = [
            (r"(招生|录取|投档|志愿)", ["招生", "录取", "投档", "志愿", "招生信息网"]),
            (r"(学费|收费|住宿费|奖学金|资助)", ["学费", "住宿费", "资助", "奖学金"]),
            (r"(科研|实验室|研究机构)", ["科研", "实验室", "研究机构", "重点实验室"]),
            (r"(师资|教师|教授|人才)", ["师资", "教师", "人才", "教授"]),
            (r"(国际|留学|中外合作)", ["国际合作", "国际学生", "中外合作"]),
            (r"(历史|建校|合并)", ["历史", "建校", "合并", "华南热带农业大学"]),
        ]
        terms: List[str] = []
        for pattern, values in groups:
            if re.search(pattern, question, re.IGNORECASE):
                terms.extend(values)
        return list(dict.fromkeys(terms))

    def _intent_lead(self, question: str) -> str:
        if re.search(r"(招生|录取|投档|志愿)", question):
            return "海南大学本科招生相关信息可以这样看："
        if re.search(r"(学费|收费|住宿费|奖学金|资助)", question):
            return "海南大学收费和资助信息可以概括为："
        if re.search(r"(科研|实验室|研究机构)", question):
            return "海南大学科研平台和学科建设可以概括为："
        if re.search(r"(师资|教师|教授|人才)", question):
            return "海南大学师资队伍可以概括为："
        if re.search(r"(国际|留学|中外合作)", question):
            return "海南大学国际合作情况可以概括为："
        if re.search(r"(历史|建校|合并)", question):
            return "海南大学发展脉络可以概括为："
        return "可以这样回答："

    def _paragraph_answer(self, lead: str, parts: Sequence[str]) -> str:
        cleaned = [re.sub(r"\s+", " ", part.strip()) for part in parts if part.strip()]
        if not cleaned:
            return lead
        if not lead:
            return " ".join(cleaned)
        return lead.rstrip("：: ") + "：" + " ".join(cleaned)

    def _grounding_score(self, answer: str, hits: Sequence[SearchHit]) -> float:
        source_tokens = set()
        for hit in hits:
            source_tokens.update(tokenize(hit.chunk.text))
        claims = [sentence for sentence in split_sentences(answer) if len(sentence) > 10]
        if not claims:
            return 0.0
        scores = []
        for claim in claims:
            toks = set(tokenize(claim))
            if toks:
                scores.append(len(toks & source_tokens) / max(1, len(toks)))
        citation_bonus = 0.12 if re.search(r"\[S\d+\]", answer) else 0.0
        return min(1.0, (statistics.mean(scores) if scores else 0.0) + citation_bonus)

    def _ensure_citations(self, answer: str, citations: Sequence[Dict[str, Any]]) -> str:
        if re.search(r"\[S\d+\]", answer) or not citations:
            return answer
        return answer.rstrip() + " [S1]"
