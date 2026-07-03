from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Sequence

from course_rag.core.models import SearchHit
from course_rag.core.text import split_sentences, tokenize


class AnswerAuditor:
    """Evidence audit for grounded RAG answers.

    It does not try to prove truth. It checks whether the answer is traceable to
    retrieved chunks, whether citation ids are valid, and whether the result
    should be treated as a confident answer or a warning.
    """

    def audit(
        self,
        question: str,
        answer: str,
        citations: Sequence[Dict[str, Any]],
        hits: Sequence[SearchHit],
    ) -> Dict[str, Any]:
        valid_ids = {c["id"] for c in citations}
        cited_ids = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
        invalid_ids = [sid for sid in cited_ids if sid not in valid_ids]

        source_tokens = set()
        for hit in hits:
            source_tokens.update(tokenize(hit.chunk.text))

        claim_scores: List[float] = []
        weak_claims: List[str] = []
        for sentence in split_sentences(answer):
            if len(sentence) < 12 or sentence.startswith("Sources:"):
                continue
            if sentence.startswith("综合来看"):
                continue
            toks = set(tokenize(sentence))
            if not toks:
                continue
            support = len(toks & source_tokens) / max(1, len(toks))
            claim_scores.append(support)
            if support < 0.28 and not re.search(r"\[S\d+\]", sentence):
                weak_claims.append(sentence[:120])

        cited_source_count = len(cited_ids)
        source_diversity = len({h.chunk.source_uri for h in hits[: min(5, len(hits))]})
        citation_coverage = min(1.0, cited_source_count / max(1, len(citations[:5])))
        support_score = statistics.mean(claim_scores) if claim_scores else 0.0

        risk_flags = []
        if not cited_ids:
            risk_flags.append("no_inline_citation")
        if invalid_ids:
            risk_flags.append("invalid_citation_id")
        if support_score < 0.36:
            risk_flags.append("low_evidence_overlap")
        if source_diversity <= 1 and len(hits) >= 3:
            risk_flags.append("single_source_dependency")
        if weak_claims:
            risk_flags.append("uncited_or_weak_claim")

        verdict = "pass"
        if risk_flags:
            verdict = "warn"
        if "no_inline_citation" in risk_flags or "invalid_citation_id" in risk_flags:
            verdict = "fail"

        return {
            "verdict": verdict,
            "support_score": round(support_score, 3),
            "citation_coverage": round(citation_coverage, 3),
            "cited_source_count": cited_source_count,
            "retrieved_source_diversity": source_diversity,
            "invalid_citation_ids": invalid_ids,
            "weak_claims": weak_claims[:3],
            "risk_flags": risk_flags,
            "question_terms": tokenize(question)[:16],
        }
