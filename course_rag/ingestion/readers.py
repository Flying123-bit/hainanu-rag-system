from __future__ import annotations


import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple

from course_rag.core.models import Document, file_sha256, stable_hash
from course_rag.core.text import normalize_text, strip_xml_tags

# ---------------------------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------------------------


class DocumentReader:
    """Read common course materials into text.

    Supported without third-party packages:
      - .txt, .md, .csv, .json, .jsonl, .html
      - .docx and .pptx through zip/xml extraction

    Optional:
      - .pdf if pypdf is installed
    """

    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".json",
        ".jsonl",
        ".html",
        ".htm",
        ".docx",
        ".pptx",
        ".pdf",
    }

    def read_path(self, path: Path) -> Document:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(str(path))
        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")

        raw = self._extract_text(path, ext)
        text = normalize_text(raw)
        digest = file_sha256(path)
        stat = path.stat()
        doc_id = stable_hash(f"{path.as_posix()}::{digest}", 32)
        metadata = {
            "path": str(path),
            "extension": ext,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "mtime_iso": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }
        return Document(
            doc_id=doc_id,
            source_uri=str(path),
            title=path.stem,
            text=text,
            content_hash=digest,
            metadata=metadata,
        )

    def iter_documents(self, paths: Sequence[Path]) -> Iterator[Document]:
        for raw in paths:
            path = raw.resolve()
            if path.is_dir():
                for child in sorted(path.rglob("*")):
                    if child.is_file() and child.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                        try:
                            yield self.read_path(child)
                        except Exception as exc:
                            print(f"[WARN] skip {child}: {exc}", file=sys.stderr)
            elif path.is_file():
                yield self.read_path(path)

    def _extract_text(self, path: Path, ext: str) -> str:
        if ext in {".txt", ".md", ".markdown", ".csv", ".jsonl"}:
            return self._read_text_lossy(path)
        if ext == ".json":
            return self._read_json(path)
        if ext in {".html", ".htm"}:
            return self._read_html(path)
        if ext == ".docx":
            return self._read_docx(path)
        if ext == ".pptx":
            return self._read_pptx(path)
        if ext == ".pdf":
            return self._read_pdf(path)
        raise ValueError(f"Unsupported file type: {ext}")

    def _read_text_lossy(self, path: Path) -> str:
        data = path.read_bytes()
        for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="ignore")

    def _read_json(self, path: Path) -> str:
        text = self._read_text_lossy(path)
        try:
            obj = json.loads(text)
            return json.dumps(obj, ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            return text

    def _read_html(self, path: Path) -> str:
        text = self._read_text_lossy(path)
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
        text = re.sub(r"(?is)<br\s*/?>", "\n", text)
        text = re.sub(r"(?is)</p\s*>", "\n", text)
        return strip_xml_tags(text)

    def _read_docx(self, path: Path) -> str:
        chunks: List[str] = []
        with zipfile.ZipFile(path) as zf:
            names = [
                name
                for name in zf.namelist()
                if name.startswith("word/") and name.endswith(".xml")
            ]
            priority = ["word/document.xml"]
            ordered = priority + [n for n in names if n not in priority]
            for name in ordered:
                try:
                    xml_bytes = zf.read(name)
                except KeyError:
                    continue
                xml_text = xml_bytes.decode("utf-8", errors="ignore")
                xml_text = re.sub(r"</w:p>", "\n", xml_text)
                xml_text = re.sub(r"</w:tr>", "\n", xml_text)
                chunks.append(strip_xml_tags(xml_text))
        return "\n".join(chunks)

    def _read_pptx(self, path: Path) -> str:
        slides: List[Tuple[int, str]] = []
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                m = re.match(r"ppt/slides/slide(\d+)\.xml$", name)
                if not m:
                    continue
                idx = int(m.group(1))
                xml_text = zf.read(name).decode("utf-8", errors="ignore")
                xml_text = re.sub(r"</a:p>", "\n", xml_text)
                slides.append((idx, strip_xml_tags(xml_text)))
        slides.sort(key=lambda x: x[0])
        return "\n\n".join(f"Slide {idx}\n{text}" for idx, text in slides)

    def _read_pdf(self, path: Path) -> str:
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "PDF parsing requires pypdf. Install it or convert PDF to text/docx."
            ) from exc
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            pages.append(f"[Page {i + 1}]\n{page.extract_text() or ''}")
        return "\n\n".join(pages)
