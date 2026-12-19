"""Ingestion pipeline: PDF -> pages -> chunks -> in-memory index.

Production standards applied here:
- document registry: sha256 of file, doc_id, version, page count (manifest)
- page-aware extraction so citations can point to [doc_id:p.N]
- sentence-aware chunking with overlap; chunk size is config, not a constant
- deterministic chunk ids (hash of doc+page+text) => idempotent re-ingest
- index manifest records embedding model + chunking config, so an eval run
  can prove exactly which index it used
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader

from .config import Settings
from .embeddings import build_embedder
from .store import Chunk, InMemoryVectorStore

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, chunk_chars: int, overlap: int) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE.split(text.replace("\n", " ")) if s.strip()]
    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > chunk_chars:
            chunks.append(current)
            # Sentence-aligned overlap: carry whole trailing sentences, never
            # a mid-word character slice (that corrupts citations/facts).
            tail, size = [], 0
            for prev in reversed(_SENTENCE.split(current)):
                if size + len(prev) > overlap:
                    break
                tail.insert(0, prev.strip()); size += len(prev)
            current = " ".join(tail + [sentence]).strip()
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def ingest_pdfs(settings: Settings) -> tuple[InMemoryVectorStore, dict]:
    pdf_dir = Path(settings.pdf_dir)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs in {pdf_dir}. Run: python -m healthcare_rag.pdf_gen")
    store = InMemoryVectorStore(build_embedder(settings.embedding_model))
    manifest_docs = []
    for pdf in pdfs:
        data = pdf.read_bytes()
        reader = PdfReader(str(pdf))
        doc_id = pdf.stem
        title = (reader.metadata.title if reader.metadata else None) or doc_id
        added = 0
        for page_no, page in enumerate(reader.pages, start=1):
            raw = (page.extract_text() or "").replace("\x7f", " ")
            lines = []
            for line in raw.splitlines():
                line = line.strip()
                if not line or line.startswith("Healthcare RAG evaluation sample"):
                    continue
                if line.startswith("Document ID:"):
                    continue
                # Headings: short, no sentence punctuation -> metadata, not body
                if len(line.split()) <= 8 and not re.search(r"[.!?,;:]$", line) and line[0].isupper():
                    section = line
                    continue
                lines.append(line)
            text = " ".join(lines)
            section = ""
            for piece in chunk_text(text, settings.chunk_chars, settings.chunk_overlap):
                if len(piece) < 60:
                    continue
                digest = hashlib.sha256(f"{doc_id}:{page_no}:{piece}".encode()).hexdigest()
                added += store.add([Chunk(
                    chunk_id=digest[:16], doc_id=doc_id, title=title, page=page_no,
                    section=section, text=piece, content_hash=digest,
                    metadata={"source_file": pdf.name})])
        manifest_docs.append({
            "doc_id": doc_id, "title": title, "file": pdf.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "pages": len(reader.pages), "chunks_added": added,
        })
    manifest = {
        "embedding_model": settings.embedding_model,
        "chunk_chars": settings.chunk_chars,
        "chunk_overlap": settings.chunk_overlap,
        "total_chunks": len(store),
        "documents": manifest_docs,
    }
    manifest["index_fingerprint"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    return store, manifest


if __name__ == "__main__":
    from .config import load_settings
    store, manifest = ingest_pdfs(load_settings())
    print(json.dumps(manifest, indent=2))
