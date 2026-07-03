from __future__ import annotations


import math
import re
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

from course_rag.core.models import Chunk, SearchHit
from course_rag.core.ranking import BM25Index, HashingEmbeddingModel, VectorIndex, dot, reciprocal_rank_fusion
from course_rag.core.text import expand_query, normalize_text, tokenize
from course_rag.retrieval.query_planner import QueryPlan, QueryPlanner
from course_rag.storage.sqlite_kb import SQLiteKnowledgeBase

# ---------------------------------------------------------------------------
# Hybrid retrieval and reranking
# ---------------------------------------------------------------------------


class HybridRetriever:
    def __init__(
        self,
        kb: SQLiteKnowledgeBase,
        embedder: Optional[HashingEmbeddingModel] = None,
        bm25_weight: float = 0.48,
        vector_weight: float = 0.42,
        freshness_weight: float = 0.10,
    ) -> None:
        self.kb = kb
        self.embedder = embedder or HashingEmbeddingModel()
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.freshness_weight = freshness_weight
        self._chunks: List[Chunk] = []
        self._chunk_by_id: Dict[str, Chunk] = {}
        self._bm25: Optional[BM25Index] = None
        self._vector: Optional[VectorIndex] = None
        self.planner = QueryPlanner()
        self.refresh()

    def refresh(self) -> None:
        self._chunks = self.kb.load_chunks()
        self._chunk_by_id = {c.chunk_id: c for c in self._chunks}
        self._bm25 = BM25Index(self._chunks)
        self._vector = VectorIndex(self._chunks, self.embedder)

    def search(
        self,
        query: str,
        top_k: int = 8,
        candidate_k: int = 40,
        filters: Optional[Dict[str, Any]] = None,
        plan: Optional[QueryPlan] = None,
    ) -> List[SearchHit]:
        if not self._chunks:
            return []
        assert self._bm25 is not None and self._vector is not None
        plan = plan or self.planner.plan(query)
        bm25_scores, vector_scores, fusion, retrieval_reasons = self._multi_query_scores(plan, candidate_k)

        candidate_ids = set(bm25_scores) | set(vector_scores) | set(fusion)
        hits: List[SearchHit] = []
        for cid in candidate_ids:
            chunk = self._chunk_by_id.get(cid)
            if not chunk or not self._matches_filter(chunk, filters):
                continue
            freshness = self._freshness_score(chunk)
            hit = SearchHit(
                chunk=chunk,
                bm25_score=bm25_scores.get(cid, 0.0),
                vector_score=vector_scores.get(cid, 0.0),
                fusion_score=fusion.get(cid, 0.0) + self.freshness_weight * freshness,
            )
            hit.reasons = retrieval_reasons.get(cid, [])
            hit.rerank_score = self._cross_score(query, hit, plan)
            hits.append(hit)

        hits.sort(key=lambda h: h.rerank_score, reverse=True)
        diversified = self._mmr(query, hits, top_k=top_k)
        return diversified

    def _multi_query_scores(
        self,
        plan: QueryPlan,
        candidate_k: int,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, List[str]]]:
        assert self._bm25 is not None and self._vector is not None
        bm25_scores: Dict[str, float] = {}
        vector_scores: Dict[str, float] = {}
        fusion_scores: Dict[str, float] = {}
        reasons: Dict[str, List[str]] = {}

        variants = plan.query_variants or [plan.original_query]
        for idx, variant in enumerate(variants):
            weight = max(0.52, 1.0 - idx * 0.12)
            bm25 = self._bm25.search(variant, candidate_k)
            vector = self._vector.search(variant, candidate_k)
            bm25_ranked = list(bm25.keys())
            vector_ranked = list(vector.keys())
            fusion = reciprocal_rank_fusion(
                [bm25_ranked, vector_ranked],
                weights=[self.bm25_weight * weight, self.vector_weight * weight],
            )

            for cid, score in bm25.items():
                bm25_scores[cid] = max(bm25_scores.get(cid, 0.0), score * weight)
                reasons.setdefault(cid, []).append("keyword" if idx == 0 else "keyword-expanded")
            for cid, score in vector.items():
                vector_scores[cid] = max(vector_scores.get(cid, 0.0), score * weight)
                reasons.setdefault(cid, []).append("semantic" if idx == 0 else "semantic-expanded")
            for cid, score in fusion.items():
                fusion_scores[cid] = fusion_scores.get(cid, 0.0) + score
                reasons.setdefault(cid, []).append("rrf-fusion")

        for cid, items in reasons.items():
            reasons[cid] = list(dict.fromkeys(items))
        return bm25_scores, vector_scores, fusion_scores, reasons

    def _matches_filter(self, chunk: Chunk, filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        title = filters.get("title")
        if title and title.lower() not in chunk.title.lower():
            return False
        section = filters.get("section")
        if section and section.lower() not in chunk.section.lower():
            return False
        extension = filters.get("extension")
        if extension and chunk.metadata.get("extension") != extension:
            return False
        return True

    def _freshness_score(self, chunk: Chunk) -> float:
        mtime = chunk.metadata.get("mtime")
        if not mtime:
            return 0.5
        age_days = max(0.0, (time.time() - float(mtime)) / 86400.0)
        return 1.0 / (1.0 + age_days / 180.0)

    def _cross_score(self, query: str, hit: SearchHit, plan: QueryPlan) -> float:
        q_tokens = set(tokenize(expand_query(query)))
        c_tokens = set(hit.chunk.tokens or tokenize(hit.chunk.text))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        phrase_bonus = 0.0
        q_norm = normalize_text(query).lower()
        text_norm = normalize_text(hit.chunk.text).lower()
        for term in re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9_\-]{3,}", q_norm):
            if term in text_norm:
                phrase_bonus += 0.04
        title_bonus = 0.08 if any(t in hit.chunk.title.lower() for t in q_tokens if len(t) >= 2) else 0.0
        section_bonus = 0.06 if any(t in hit.chunk.section.lower() for t in q_tokens if len(t) >= 2) else 0.0
        source_quality = 0.03 if hit.chunk.metadata.get("extension") in {".docx", ".pdf", ".md"} else 0.0
        length_penalty = -0.04 if len(hit.chunk.text) < 80 else 0.0
        intent_bonus = self._intent_bonus(hit.chunk, plan)
        score = (
            0.36 * self._safe_norm(hit.bm25_score)
            + 0.28 * max(0.0, hit.vector_score)
            + 0.18 * hit.fusion_score
            + 0.18 * overlap
            + min(0.16, phrase_bonus)
            + title_bonus
            + section_bonus
            + source_quality
            + intent_bonus
            + length_penalty
        )
        reasons = list(hit.reasons)
        if overlap > 0.25:
            reasons.append("term-overlap")
        if title_bonus or section_bonus:
            reasons.append("title-section")
        if intent_bonus >= 0.08:
            reasons.append("intent-authority")
        elif intent_bonus > 0:
            reasons.append("intent-soft-boost")
        hit.reasons = reasons
        return score

    def _intent_bonus(self, chunk: Chunk, plan: QueryPlan) -> float:
        haystack = normalize_text(" ".join([chunk.title, chunk.section, chunk.source_uri, chunk.text])).lower()
        bonus = 0.0
        for idx, source_hint in enumerate(plan.preferred_sources):
            if source_hint.lower() in haystack:
                bonus += max(0.10, 0.18 - idx * 0.012)
                break
        for term in plan.required_terms:
            if term and term.lower() in haystack:
                bonus += 0.04
                break
        matched_boosts = 0
        for term in plan.boost_terms:
            if term and term.lower() in haystack:
                matched_boosts += 1
        bonus += min(0.12, matched_boosts * 0.025)
        if plan.intent.startswith("admission") and re.search(r"(招生|录取|投档|计划)", haystack):
            bonus += 0.04
        if plan.intent == "score_reference" and re.search(r"(历年分数|分数线|多少分|位次|录取分|招生计划|2025|河南|山东|广东|四川|海南|专业组)", haystack):
            bonus += 0.07
        if plan.intent == "official_portal" and re.search(r"(官网|入口|网上服务大厅|教务系统|本科生院|研究生院|本科招生网|图书馆|校历|校园地图)", haystack):
            bonus += 0.16
        if plan.intent == "student_policy" and re.search(r"(部省合建|转专业|绩点|奖学金|国家奖学金|保研|推免|交换生|中外合作办学)", haystack, re.IGNORECASE):
            bonus += 0.14
        if plan.intent == "fee_aid" and re.search(r"(学费|住宿费|消费|生活费|收费|中外合作|软件工程)", haystack):
            bonus += 0.05
        if plan.intent == "campus_location" and re.search(r"(校区|地址|海口|美兰|人民大道|海甸|儋州|观澜湖|崖州|城西|保亭)", haystack):
            bonus += 0.04
        if plan.intent == "campus_location" and re.search(r"(怎么去|路线|交通|导航|报到|报到地点|新生入学须知|机场|车站)", haystack):
            bonus += 0.14
        if plan.intent == "campus_surroundings" and re.search(r"(周边|附近|海甸岛|白沙门公园|人民大道|生活圈|商圈|公园|租房|商场|酒店|景点|美食)", haystack):
            bonus += 0.16
        if plan.intent == "academic_strength" and re.search(r"(排名|软科|校友会|世界排名|学科评估|ESI|一流本科|双一流学科|作物学|学科|优势|王牌)", haystack, re.IGNORECASE):
            bonus += 0.06
        if plan.intent == "major_advice" and re.search(r"(专业|计算机|网络空间安全|网安|密码|信息安全|法学|农学|旅游管理|王牌|优势)", haystack, re.IGNORECASE):
            bonus += 0.06
        if plan.intent == "culture_identity" and re.search(r"(校训|校徽|校歌|大学精神|校园文化|海纳百川|大道致远)", haystack):
            bonus += 0.04
        if plan.intent == "graduate_education" and re.search(r"(研究生|硕士|博士|学位点|博士后|导师|研究生院|专业目录|复试|调剂|报录比|参考书目)", haystack):
            bonus += 0.08
        if plan.intent == "mentor_lookup" and re.search(r"(导师|导师名单|导师队伍|导师介绍|导师管理|师资队伍|教师团队|研究方向|网络空间安全学院|密码学院|研究生院|招生目录|学院官网)", haystack):
            bonus += 0.16
        if plan.intent == "employment_development" and re.search(r"(就业|就业率|招聘|宣讲会|实习|升学|毕业去向|职业发展|就业信息网|认可度|外省|华南|全国)", haystack):
            bonus += 0.06
        if plan.intent == "college_comparison" and re.search(r"(院校对比|广西大学|贵州大学|云南大学|哪个好|211|双一流|专业|城市|就业区域)", haystack):
            bonus += 0.14
        if plan.intent == "campus_life" and re.search(r"(食堂|餐饮|宿舍|住宿|宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|宿舍管理|宿管|独立卫浴|限电|军训|录取通知书|图书馆|开放时间|预约座位|网上服务大厅|校园网|VPN|邮箱|校历|寒暑假|后勤|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂)", haystack, re.IGNORECASE):
            bonus += 0.06
        if plan.intent == "campus_life" and re.search(r"(宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|夜不归宿|宿舍管理|宿管|校园跑|晨跑|早操|跑操|体育打卡|运动打卡|阳光体育|早自习|早读|晚自习|活动打卡|讲座签到|第二课堂|班会考勤)", plan.original_query) and re.search(r"(宵禁|门禁|晚归|归寝|查寝|晚点名|熄灯|断电|外宿|学生手册|宿舍楼公告|辅导员|宿管|校园跑|晨跑|体育打卡|早自习|晚自习|活动打卡|第二课堂|课程教师|体育学院)", haystack):
            bonus += 0.14
        if plan.intent == "university_history" and re.search(r"(历史|沿革|建校|创办|合并|211|双一流|部省合建)", haystack):
            bonus += 0.04
        if plan.intent == "university_numbers" and re.search(r"(数字海大|占地|学生|本科专业|博士点|硕士点|博士后|ESI|一流本科)", haystack, re.IGNORECASE):
            bonus += 0.04
        if plan.intent == "teaching_units" and re.search(r"(教学单位|学院|书院|院系)", haystack):
            bonus += 0.04
        if plan.intent == "teaching_units" and re.search(r"(书院|书院制|双院协同|学生社区)", plan.original_query) and re.search(r"(书院|书院制|双院协同|学生社区|椰风|今朝|丹心|崖州)", haystack):
            bonus += 0.12
        if plan.intent == "research_innovation" and re.search(r"(科研|研究机构|实验室|工程研究中心|协同创新中心|重点实验室)", haystack):
            bonus += 0.04
        if plan.intent == "faculty_talent" and re.search(r"(师资|教师|人才|教授|高级职称|博士学位)", haystack):
            bonus += 0.04
        if plan.intent == "international_cooperation" and re.search(r"(国际合作|国际交流|中外合作|国际学生|孔子学院|友好高校)", haystack):
            bonus += 0.04
        if plan.intent == "admission_rule" and re.search(r"(选科|选考)", plan.original_query) and re.search(r"(选考科目|物理、化学|物理化学)", haystack):
            bonus += 0.14
        if plan.intent == "admission_rule" and re.search(r"(色弱|色盲|色觉|体检)", plan.original_query) and re.search(r"(体检限制|色觉|色弱|色盲|计算机相关色觉限制)", haystack):
            bonus += 0.14
        if plan.intent == "admission_rule" and re.search(r"(转专业|换专业)", plan.original_query) and re.search(r"(转专业|不能转专业)", haystack):
            bonus += 0.12
        return min(0.34, bonus)

    def _safe_norm(self, x: float) -> float:
        return x / (x + 3.0) if x > 0 else 0.0

    def _mmr(self, query: str, hits: List[SearchHit], top_k: int, lambda_: float = 0.72) -> List[SearchHit]:
        if len(hits) <= top_k:
            return hits
        selected: List[SearchHit] = []
        remaining = hits[:]
        qv = self.embedder.embed(query)
        while remaining and len(selected) < top_k:
            best_idx = 0
            best_score = -1e9
            for i, hit in enumerate(remaining):
                relevance = lambda_ * hit.rerank_score
                redundancy = 0.0
                for chosen in selected:
                    redundancy = max(redundancy, dot(hit.chunk.embedding, chosen.chunk.embedding))
                novelty = (1 - lambda_) * (1 - redundancy)
                query_alignment = 0.04 * max(0.0, dot(qv, hit.chunk.embedding))
                score = relevance + novelty + query_alignment
                if score > best_score:
                    best_idx = i
                    best_score = score
            item = remaining.pop(best_idx)
            item.novelty_score = best_score
            selected.append(item)
        return selected
