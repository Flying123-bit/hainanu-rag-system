from __future__ import annotations

import re
from typing import Any, Dict, Sequence


def calibrate_confidence(
    base_confidence: float,
    answer: str,
    citations: Sequence[Dict[str, Any]],
    diagnostics: Dict[str, Any],
    audit: Dict[str, Any],
) -> Dict[str, Any]:
    """Calibrate answer confidence with retrieval, grounding, trust and audit signals."""

    if not citations:
        return {
            "confidence": round(max(0.0, min(1.0, base_confidence)), 3),
            "signals": {
                "base_confidence": round(base_confidence, 3),
                "calibration_reason": "no_citations",
            },
        }

    trust_scores = [float(c.get("trust_score", 0.68)) for c in citations[:3]]
    top_trust = max(trust_scores) if trust_scores else 0.68
    avg_trust = sum(trust_scores) / max(1, len(trust_scores))

    retrieval_conf = float(diagnostics.get("retrieval_confidence", 0.0))
    grounding = float(diagnostics.get("grounding_score", 0.0))
    support = float(audit.get("support_score", 0.0))
    coverage = float(audit.get("citation_coverage", 0.0))
    diversity = min(1.0, float(audit.get("retrieved_source_diversity", 0)) / 3.0)

    official_count = sum(
        1
        for c in citations[:3]
        if re.search(r"(官网信息|招生网/研究生院)", str(c.get("trust_label", "")))
    )
    cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
    cited_trust_scores = [
        float(c.get("trust_score", 0.68))
        for c in citations
        if c.get("id") in cited_ids
    ]
    cited_top_trust = max(cited_trust_scores) if cited_trust_scores else top_trust
    official_bonus = min(0.08, official_count * 0.035)
    citation_bonus = 0.04 if len(re.findall(r"\[S\d+\]", answer)) >= 1 else -0.08
    audit_bonus = 0.05 if audit.get("verdict") == "pass" else -0.04

    unstable_penalty = 0.0
    if any(re.search(r"(推测性回答|低可信)", str(c.get("trust_label", ""))) for c in citations[:3]):
        unstable_penalty -= 0.06
    if audit.get("risk_flags"):
        unstable_penalty -= min(0.08, 0.025 * len(audit.get("risk_flags", [])))

    calibrated = (
        0.18 * base_confidence
        + 0.22 * retrieval_conf
        + 0.2 * grounding
        + 0.18 * support
        + 0.12 * avg_trust
        + 0.06 * coverage
        + 0.04 * diversity
        + official_bonus
        + citation_bonus
        + audit_bonus
        + unstable_penalty
    )

    if top_trust >= 0.9 and support >= 0.42 and coverage >= 0.2:
        calibrated = max(calibrated, 0.72)
    if top_trust >= 0.96 and support >= 0.5 and retrieval_conf >= 0.45:
        calibrated = max(calibrated, 0.82)
    if retrieval_conf < 0.3 or support < 0.28:
        calibrated = min(calibrated, 0.62)
    if cited_top_trust <= 0.5:
        calibrated = min(calibrated, 0.72)
    elif top_trust <= 0.68 and avg_trust <= 0.58:
        calibrated = min(calibrated, 0.78)
    if audit.get("verdict") == "fail":
        calibrated = min(calibrated, 0.48)

    calibrated = max(0.0, min(0.97, calibrated))
    return {
        "confidence": round(calibrated, 3),
        "signals": {
            "base_confidence": round(base_confidence, 3),
            "retrieval_confidence": round(retrieval_conf, 3),
            "grounding_score": round(grounding, 3),
            "support_score": round(support, 3),
            "citation_coverage": round(coverage, 3),
            "source_diversity": round(diversity, 3),
            "avg_source_trust": round(avg_trust, 3),
            "top_source_trust": round(top_trust, 3),
            "cited_top_source_trust": round(cited_top_trust, 3),
            "official_bonus": round(official_bonus, 3),
            "citation_bonus": round(citation_bonus, 3),
            "audit_bonus": round(audit_bonus, 3),
            "unstable_penalty": round(unstable_penalty, 3),
        },
    }
