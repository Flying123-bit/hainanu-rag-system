from __future__ import annotations


import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from course_rag.app.clarification import ClarificationAdvisor
from course_rag.core.models import RagAnswer
from course_rag.core.ranking import HashingEmbeddingModel
from course_rag.core.text import normalize_text
from course_rag.generation.answer import GroundedAnswerGenerator
from course_rag.generation.clients import build_chat_client
from course_rag.generation.confidence import calibrate_confidence
from course_rag.generation.guardrails import AnswerAuditor
from course_rag.retrieval.hybrid import HybridRetriever
from course_rag.retrieval.query_planner import QueryPlanner
from course_rag.storage.sqlite_kb import IndexingPipeline, SQLiteKnowledgeBase

class CourseRAGSystem:
    def __init__(self, kb_path: Path, llm_mode: str = "offline") -> None:
        self.kb = SQLiteKnowledgeBase(kb_path)
        self.embedder = HashingEmbeddingModel()
        self.pipeline = IndexingPipeline(self.kb, embedder=self.embedder)
        self.retriever = HybridRetriever(self.kb, embedder=self.embedder)
        self.planner = QueryPlanner()
        self.clarifier = ClarificationAdvisor()
        self.auditor = AnswerAuditor()
        self.llm_mode = llm_mode
        self.generator = GroundedAnswerGenerator(llm=None)
        self._generator_ready = llm_mode == "offline"

    def close(self) -> None:
        self.kb.close()

    def index(self, paths: Sequence[Path], delete_missing: bool = False) -> Dict[str, Any]:
        result = self.pipeline.index_paths(paths, delete_missing=delete_missing)
        self.retriever.refresh()
        result["stats"] = self.kb.stats()
        return result

    def ask(
        self,
        question: str,
        top_k: int = 6,
        filters: Optional[Dict[str, Any]] = None,
        profile: Optional[Dict[str, Any]] = None,
        allow_clarification: bool = True,
    ) -> RagAnswer:
        direct = self._direct_system_answer(question)
        if direct:
            return direct
        out_of_scope = self._out_of_scope_answer(question)
        if out_of_scope:
            return out_of_scope
        if allow_clarification:
            clarification = self.clarifier.request(question, profile=profile)
            if clarification:
                return clarification.to_answer(question)
        self.retriever.refresh()
        plan = self.planner.plan(question)
        hits = self.retriever.search(question, top_k=top_k, filters=filters, plan=plan)
        if hits and hits[0].rerank_score < 0.22:
            return RagAnswer(
                question=question,
                answer=(
                    "我这里只回答海南大学相关内容。可以改问海南大学的校情、学院、招生、科研、师资、"
                    "国际合作或校园服务。"
                ),
                citations=[],
                confidence=0.0,
                latency_ms=0.0,
                used_chunks=hits,
                diagnostics={
                    "mode": "low_relevance_guard",
                    "top_rerank_score": round(hits[0].rerank_score, 4),
                    "query_plan": plan.to_dict(),
                    "retrieval_trace": self._retrieval_trace(hits),
                },
            )
        self._ensure_generator()
        ans = self.generator.answer(question, hits)
        audit = self.auditor.audit(question, ans.answer, ans.citations, ans.used_chunks)
        calibration = calibrate_confidence(ans.confidence, ans.answer, ans.citations, ans.diagnostics, audit)
        ans.confidence = calibration["confidence"]
        ans.diagnostics["query_plan"] = plan.to_dict()
        ans.diagnostics["retrieval_trace"] = self._retrieval_trace(hits)
        ans.diagnostics["answer_audit"] = audit
        ans.diagnostics["confidence_calibration"] = calibration["signals"]
        return ans

    def _out_of_scope_answer(self, question: str) -> Optional[RagAnswer]:
        q = normalize_text(question)
        has_hainanu = bool(re.search(r"(海南大学|海大|hainanu|hainan university)", q, re.IGNORECASE))
        technical = bool(
            re.search(
                r"(RAG|检索增强|混合检索|BM25|向量|重排序|系统设计|工程流程|程序|代码|架构|证据审计|动态更新)",
                q,
                re.IGNORECASE,
            )
        )
        if has_hainanu or not technical:
            return None
        return RagAnswer(
            question=question,
            answer="我这里只回答海南大学相关内容。可以改问海南大学的校情、学院、招生、科研、师资、国际合作或校园服务。",
            citations=[],
            confidence=0.0,
            latency_ms=0.0,
            used_chunks=[],
            diagnostics={"mode": "out_of_scope"},
        )

    def _ensure_generator(self) -> None:
        if self._generator_ready:
            return
        self.generator = GroundedAnswerGenerator(llm=build_chat_client(self.llm_mode))
        self._generator_ready = True

    def _retrieval_trace(self, hits: Sequence[Any]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for i, hit in enumerate(hits, start=1):
            rows.append(
                {
                    "rank": i,
                    "title": hit.chunk.title,
                    "section": hit.chunk.section,
                    "source_uri": hit.chunk.source_uri,
                    "bm25": round(hit.bm25_score, 4),
                    "vector": round(hit.vector_score, 4),
                    "fusion": round(hit.fusion_score, 4),
                    "rerank": round(hit.rerank_score, 4),
                    "novelty": round(hit.novelty_score, 4),
                    "reasons": hit.reasons,
                    "preview": hit.chunk.text[:120].replace("\n", " "),
                }
            )
        return rows

    def _direct_system_answer(self, question: str) -> Optional[RagAnswer]:
        q = normalize_text(question).lower()
        if not q:
            return None
        has_hainanu_topic = bool(
            re.search(
                r"(海南大学|海大|hainanu|图书馆|本科生院|研究生院|招生|教务|就业|宿舍|食堂|校区|专业|学院|分数线|复试)",
                q,
                re.IGNORECASE,
            )
        )
        identity_patterns = [
            "你是谁",
            "你是什么",
            "介绍一下你",
            "self introduction",
            "who are you",
        ]
        greeting_patterns = ["你好", "hello", "hi", "在吗"]
        ability_patterns = ["你能做什么", "怎么用", "如何使用", "help", "帮助"]

        answer: Optional[str] = None
        if any(p in q for p in identity_patterns):
            answer = (
                "我是海南大学知识助手，只回答海南大学相关内容，例如学校概况、学院专业、招生政策、"
                "科研平台、师资队伍、国际合作和校园服务。"
            )
        elif any(p in q for p in greeting_patterns):
            answer = "你好，我已经准备好了。你可以直接问海南大学相关问题。"
        elif any(p in q for p in ability_patterns) and not has_hainanu_topic:
            answer = (
                "你可以问我海南大学的学校概况、历史沿革、学院专业、招生计划、录取规则、学费资助、"
                "科研平台、师资队伍、国际合作和校园服务。"
            )

        if answer is None:
            return None
        return RagAnswer(
            question=question,
            answer=answer,
            citations=[],
            confidence=1.0,
            latency_ms=0.0,
            used_chunks=[],
            diagnostics={"mode": "direct_system_answer"},
        )
