from __future__ import annotations


import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:length]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Document:
    doc_id: str
    source_uri: str
    title: str
    text: str
    content_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=utc_now)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_uri: str
    title: str
    section: str
    text: str
    ordinal: int
    content_hash: str
    tokens: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: Chunk
    bm25_score: float = 0.0
    vector_score: float = 0.0
    fusion_score: float = 0.0
    rerank_score: float = 0.0
    novelty_score: float = 0.0
    reasons: List[str] = field(default_factory=list)


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    latency_ms: float
    used_chunks: List[SearchHit]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationCase:
    question: str
    expected_keywords: List[str]
    gold_source_hint: Optional[str] = None
