from __future__ import annotations


import re
import statistics
from typing import Any, Dict, List, Sequence

from course_rag.app.system import CourseRAGSystem
from course_rag.core.models import EvaluationCase

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class RagEvaluator:
    def __init__(self, rag: CourseRAGSystem) -> None:
        self.rag = rag

    def evaluate(self, cases: Sequence[EvaluationCase], top_k: int = 6) -> Dict[str, Any]:
        rows = []
        for case in cases:
            ans = self.rag.ask(case.question, top_k=top_k)
            answer_text = ans.answer.lower()
            keyword_hits = [
                kw for kw in case.expected_keywords if kw.lower() in answer_text
            ]
            keyword_recall = len(keyword_hits) / max(1, len(case.expected_keywords))
            source_hit = True
            if case.gold_source_hint:
                source_hit = any(
                    case.gold_source_hint.lower() in c["source_uri"].lower()
                    or case.gold_source_hint.lower() in c["title"].lower()
                    for c in ans.citations
                )
            citation_rate = 1.0 if ans.citations and re.search(r"\[S\d+\]", ans.answer) else 0.0
            audit = ans.diagnostics.get("answer_audit", {})
            rows.append(
                {
                    "question": case.question,
                    "keyword_recall": round(keyword_recall, 3),
                    "source_hit": source_hit,
                    "citation_rate": citation_rate,
                    "confidence": ans.confidence,
                    "audit_verdict": audit.get("verdict", "unknown"),
                    "support_score": audit.get("support_score", 0.0),
                    "citation_coverage": audit.get("citation_coverage", 0.0),
                    "latency_ms": round(ans.latency_ms, 1),
                    "keyword_hits": keyword_hits,
                }
            )
        summary = {
            "cases": len(rows),
            "avg_keyword_recall": round(statistics.mean(r["keyword_recall"] for r in rows), 3)
            if rows
            else 0.0,
            "source_hit_rate": round(statistics.mean(1.0 if r["source_hit"] else 0.0 for r in rows), 3)
            if rows
            else 0.0,
            "citation_rate": round(statistics.mean(r["citation_rate"] for r in rows), 3)
            if rows
            else 0.0,
            "avg_confidence": round(statistics.mean(r["confidence"] for r in rows), 3)
            if rows
            else 0.0,
            "avg_support_score": round(statistics.mean(r["support_score"] for r in rows), 3)
            if rows
            else 0.0,
            "audit_pass_rate": round(statistics.mean(1.0 if r["audit_verdict"] == "pass" else 0.0 for r in rows), 3)
            if rows
            else 0.0,
            "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows), 1)
            if rows
            else 0.0,
        }
        return {"summary": summary, "rows": rows}
