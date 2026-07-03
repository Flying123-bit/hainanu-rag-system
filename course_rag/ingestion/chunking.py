from __future__ import annotations


import re
from typing import List, Tuple

from course_rag.core.models import Chunk, Document, stable_hash
from course_rag.core.text import detect_heading, normalize_text, split_sentences

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class HierarchicalChunker:
    """Heading-aware chunking with overlap.

    This is stronger than fixed-length splitting because each chunk keeps a
    section title and neighbors overlap slightly, improving both retrieval and
    citation readability.
    """

    def __init__(self, max_chars: int = 900, overlap_chars: int = 160) -> None:
        if max_chars < 250:
            raise ValueError("max_chars should be at least 250")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_document(self, doc: Document) -> List[Chunk]:
        sections = self._split_sections(doc.text)
        chunks: List[Chunk] = []
        ordinal = 0
        for section_title, section_text in sections:
            section_chunks = self._chunk_section(section_text)
            for text in section_chunks:
                if len(text.strip()) < 20:
                    continue
                chunk_id = stable_hash(
                    f"{doc.doc_id}::{ordinal}::{stable_hash(text, 32)}", 32
                )
                meta = dict(doc.metadata)
                meta.update(
                    {
                        "section": section_title,
                        "title": doc.title,
                        "chunk_chars": len(text),
                    }
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        source_uri=doc.source_uri,
                        title=doc.title,
                        section=section_title,
                        text=text,
                        ordinal=ordinal,
                        content_hash=stable_hash(text, 64),
                        metadata=meta,
                    )
                )
                ordinal += 1
        return chunks

    def _split_sections(self, text: str) -> List[Tuple[str, str]]:
        lines = normalize_text(text).splitlines()
        sections: List[Tuple[str, List[str]]] = []
        current_title = "正文"
        current_lines: List[str] = []
        for line in lines:
            heading = detect_heading(line)
            if heading and current_lines:
                sections.append((current_title, current_lines))
                current_title = heading
                current_lines = [line]
            else:
                if heading:
                    current_title = heading
                current_lines.append(line)
        if current_lines:
            sections.append((current_title, current_lines))
        return [(title, normalize_text("\n".join(lines))) for title, lines in sections]

    def _chunk_section(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            paragraphs = split_sentences(text)

        chunks: List[str] = []
        buf: List[str] = []
        buf_len = 0
        for para in paragraphs:
            if len(para) > self.max_chars:
                for small in self._split_long_paragraph(para):
                    chunks.extend(self._append_piece(buf, small, buf_len))
                    if chunks and chunks[-1] == small:
                        buf = []
                        buf_len = 0
                    else:
                        buf = [small]
                        buf_len = len(small)
                continue
            projected = buf_len + len(para) + 2
            if projected > self.max_chars and buf:
                joined = normalize_text("\n\n".join(buf))
                chunks.append(joined)
                overlap = self._tail_overlap(joined)
                buf = [overlap, para] if overlap else [para]
                buf_len = sum(len(x) for x in buf) + 2 * max(0, len(buf) - 1)
            else:
                buf.append(para)
                buf_len = projected
        if buf:
            chunks.append(normalize_text("\n\n".join(buf)))
        return chunks

    def _append_piece(self, buf: List[str], small: str, buf_len: int) -> List[str]:
        if not buf:
            return [small] if len(small) >= self.max_chars else []
        projected = buf_len + len(small) + 2
        if projected > self.max_chars:
            return [normalize_text("\n\n".join(buf))]
        return []

    def _split_long_paragraph(self, para: str) -> List[str]:
        sentences = split_sentences(para)
        pieces: List[str] = []
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) > self.max_chars and buf:
                pieces.append(buf.strip())
                tail = self._tail_overlap(buf)
                buf = f"{tail} {sent}" if tail else sent
            else:
                buf = f"{buf} {sent}".strip()
        if buf:
            pieces.append(buf.strip())
        return pieces

    def _tail_overlap(self, text: str) -> str:
        if self.overlap_chars <= 0:
            return ""
        return text[-self.overlap_chars :].strip()
