from __future__ import annotations


import hashlib
import math
import re
import statistics
import struct
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from course_rag.core.models import Chunk
from course_rag.core.text import expand_query, tokenize

# ---------------------------------------------------------------------------
# Embedding and ranking primitives
# ---------------------------------------------------------------------------


class HashingEmbeddingModel:
    """Deterministic local embedding model.

    It is not a neural model, but it behaves like a dense retriever:
    text is projected into a fixed-size signed vector with mixed word and
    character n-gram features. This keeps the project runnable offline.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> List[float]:
        tokens = tokenize(text, keep_stopwords=False)
        features: Counter[str] = Counter()
        for token in tokens:
            features[token] += 1.0
            if len(token) >= 4 and re.match(r"^[a-z0-9_\-]+$", token):
                for i in range(0, len(token) - 2):
                    features[f"sub:{token[i:i+3]}"] += 0.35
        vec = [0.0] * self.dimensions
        for feat, count in features.items():
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log1p(count))
        return l2_normalize(vec)


def l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(data: bytes) -> List[float]:
    if not data:
        return []
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data))


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks = list(chunks)
        self.doc_len: Dict[str, int] = {}
        self.term_freqs: Dict[str, Counter[str]] = {}
        self.doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            toks = chunk.tokens or tokenize(chunk.text)
            tf = Counter(toks)
            self.term_freqs[chunk.chunk_id] = tf
            self.doc_len[chunk.chunk_id] = max(1, sum(tf.values()))
            self.doc_freq.update(tf.keys())
        self.avgdl = statistics.mean(self.doc_len.values()) if self.doc_len else 1.0
        self.n_docs = max(1, len(self.chunks))

    def search(self, query: str, top_k: int = 20) -> Dict[str, float]:
        q_tokens = tokenize(expand_query(query))
        scores: Dict[str, float] = defaultdict(float)
        for term in q_tokens:
            df = self.doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for chunk in self.chunks:
                tf = self.term_freqs[chunk.chunk_id].get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_len[chunk.chunk_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[chunk.chunk_id] += idf * (tf * (self.k1 + 1) / denom)
        return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k])


class VectorIndex:
    def __init__(self, chunks: Sequence[Chunk], embedder: HashingEmbeddingModel) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder

    def search(self, query: str, top_k: int = 20) -> Dict[str, float]:
        qv = self.embedder.embed(expand_query(query))
        scores: List[Tuple[str, float]] = []
        for chunk in self.chunks:
            if not chunk.embedding:
                continue
            scores.append((chunk.chunk_id, dot(qv, chunk.embedding)))
        scores.sort(key=lambda kv: kv[1], reverse=True)
        return dict(scores[:top_k])


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]], weights: Optional[Sequence[float]] = None, k: int = 60
) -> Dict[str, float]:
    weights = list(weights or [1.0] * len(ranked_lists))
    scores: Dict[str, float] = defaultdict(float)
    for weight, ranked in zip(weights, ranked_lists):
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] += weight / (k + rank)
    return scores
