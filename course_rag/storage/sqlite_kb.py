from __future__ import annotations


import json
import sqlite3
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from course_rag.core.models import Chunk, Document, utc_now
from course_rag.core.ranking import HashingEmbeddingModel, pack_vector, unpack_vector
from course_rag.core.text import tokenize
from course_rag.ingestion.chunking import HierarchicalChunker
from course_rag.ingestion.readers import DocumentReader

# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class SQLiteKnowledgeBase:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source_uri TEXT NOT NULL,
                title TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );

            CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_uri);
            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source_uri TEXT NOT NULL,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                tokens_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                metadata_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_active ON chunks(active);

            CREATE TABLE IF NOT EXISTS update_events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                source_uri TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def source_state(self, source_uri: str) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT * FROM documents WHERE source_uri=? AND active=1 ORDER BY updated_at DESC LIMIT 1",
            (source_uri,),
        )
        return cur.fetchone()

    def upsert_document(self, doc: Document, chunks: Sequence[Chunk]) -> str:
        existing = self.source_state(doc.source_uri)
        if existing and existing["content_hash"] == doc.content_hash:
            self._event("skip_unchanged", doc.source_uri, {"doc_id": existing["doc_id"]})
            return "skipped"

        with self.conn:
            if existing:
                self.conn.execute(
                    "UPDATE documents SET active=0 WHERE source_uri=?",
                    (doc.source_uri,),
                )
                self.conn.execute(
                    "UPDATE chunks SET active=0 WHERE source_uri=?",
                    (doc.source_uri,),
                )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO documents
                    (doc_id, source_uri, title, content_hash, metadata_json, updated_at, active)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    doc.doc_id,
                    doc.source_uri,
                    doc.title,
                    doc.content_hash,
                    json.dumps(doc.metadata, ensure_ascii=False),
                    doc.updated_at,
                ),
            )
            for chunk in chunks:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                        (chunk_id, doc_id, source_uri, title, section, ordinal, text,
                         content_hash, tokens_json, embedding, metadata_json, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.source_uri,
                        chunk.title,
                        chunk.section,
                        chunk.ordinal,
                        chunk.text,
                        chunk.content_hash,
                        json.dumps(chunk.tokens, ensure_ascii=False),
                        pack_vector(chunk.embedding),
                        json.dumps(chunk.metadata, ensure_ascii=False),
                    ),
                )
        self._event("upsert", doc.source_uri, {"doc_id": doc.doc_id, "chunks": len(chunks)})
        return "updated" if existing else "inserted"

    def delete_missing_sources(self, existing_uris: set[str]) -> int:
        cur = self.conn.execute("SELECT source_uri FROM documents WHERE active=1")
        to_delete = {row["source_uri"] for row in cur.fetchall()} - existing_uris
        with self.conn:
            for uri in to_delete:
                self.conn.execute("UPDATE documents SET active=0 WHERE source_uri=?", (uri,))
                self.conn.execute("UPDATE chunks SET active=0 WHERE source_uri=?", (uri,))
                self._event("delete_missing", uri, {})
        return len(to_delete)

    def load_chunks(self) -> List[Chunk]:
        cur = self.conn.execute("SELECT * FROM chunks WHERE active=1 ORDER BY title, ordinal")
        chunks: List[Chunk] = []
        for row in cur.fetchall():
            chunks.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    source_uri=row["source_uri"],
                    title=row["title"],
                    section=row["section"],
                    text=row["text"],
                    ordinal=int(row["ordinal"]),
                    content_hash=row["content_hash"],
                    tokens=json.loads(row["tokens_json"] or "[]"),
                    embedding=unpack_vector(row["embedding"]),
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )
        return chunks

    def stats(self) -> Dict[str, Any]:
        docs = self.conn.execute("SELECT COUNT(*) FROM documents WHERE active=1").fetchone()[0]
        chunks = self.conn.execute("SELECT COUNT(*) FROM chunks WHERE active=1").fetchone()[0]
        events = self.conn.execute("SELECT COUNT(*) FROM update_events").fetchone()[0]
        return {"documents": docs, "chunks": chunks, "events": events, "db_path": str(self.db_path)}

    def list_documents(self, limit: int = 100) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT d.doc_id, d.source_uri, d.title, d.content_hash, d.metadata_json, d.updated_at,
                   COUNT(c.chunk_id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.doc_id AND c.active = 1
            WHERE d.active = 1
            GROUP BY d.doc_id, d.source_uri, d.title, d.content_hash, d.metadata_json, d.updated_at
            ORDER BY d.updated_at DESC, d.title ASC
            LIMIT ?
            """,
            (limit,),
        )
        rows: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            metadata = json.loads(row["metadata_json"] or "{}")
            rows.append(
                {
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "source_uri": row["source_uri"],
                    "content_hash": row["content_hash"],
                    "updated_at": row["updated_at"],
                    "chunk_count": int(row["chunk_count"]),
                    "extension": metadata.get("extension", ""),
                    "size": metadata.get("size", 0),
                }
            )
        return rows

    def recent_events(self, limit: int = 30) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT event_id, event_type, source_uri, details_json, created_at
            FROM update_events
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [
            {
                "event_id": row["event_id"],
                "event_type": row["event_type"],
                "source_uri": row["source_uri"],
                "details": json.loads(row["details_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in cur.fetchall()
        ]

    def source_distribution(self) -> List[Dict[str, Any]]:
        docs = self.list_documents(limit=10000)
        counts = Counter(doc.get("extension") or "unknown" for doc in docs)
        return [{"extension": ext, "documents": count} for ext, count in sorted(counts.items())]

    def _event(self, event_type: str, source_uri: str, details: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO update_events(event_id, event_type, source_uri, details_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                event_type,
                source_uri,
                json.dumps(details, ensure_ascii=False),
                utc_now(),
            ),
        )
        self.conn.commit()


class IndexingPipeline:
    def __init__(
        self,
        kb: SQLiteKnowledgeBase,
        reader: Optional[DocumentReader] = None,
        chunker: Optional[HierarchicalChunker] = None,
        embedder: Optional[HashingEmbeddingModel] = None,
    ) -> None:
        self.kb = kb
        self.reader = reader or DocumentReader()
        self.chunker = chunker or HierarchicalChunker()
        self.embedder = embedder or HashingEmbeddingModel()

    def index_paths(self, paths: Sequence[Path], delete_missing: bool = False) -> Dict[str, Any]:
        counts = Counter()
        seen: set[str] = set()
        for doc in self.reader.iter_documents(paths):
            seen.add(doc.source_uri)
            chunks = self.chunker.chunk_document(doc)
            for chunk in chunks:
                chunk.tokens = tokenize(" ".join([chunk.title, chunk.section, chunk.text]))
                chunk.embedding = self.embedder.embed(" ".join([chunk.title, chunk.section, chunk.text]))
            status = self.kb.upsert_document(doc, chunks)
            counts[status] += 1
            counts["chunks"] += len(chunks) if status != "skipped" else 0
        if delete_missing:
            counts["deleted"] = self.kb.delete_missing_sources(seen)
        return dict(counts)
