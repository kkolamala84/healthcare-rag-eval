"""In-memory vector store with production retrieval semantics, no vector DB.

Implements the pieces a real vector DB would give you, explicitly:
- dense cosine search over normalised embeddings
- BM25 lexical search (exact terms matter in healthcare: drug names, A1C, mmHg)
- hybrid fusion with Reciprocal Rank Fusion (RRF)
- metadata filtering (doc_id / audience)
- MMR diversification so top-k is not four near-duplicate chunks
- deterministic chunk ids + content hashes for dedup and traceability

Swap this class for pgvector / Qdrant / OpenSearch later; the interface
(add / search) is the contract the agent and evals depend on.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .embeddings import tokenize


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str
    text: str
    content_hash: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float          # fused score used for ranking / abstention
    dense_score: float
    bm25_score: float
    rank: int = 0


class InMemoryVectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self._bm25: list[Counter] = []
        self._doc_len: list[int] = []
        self._idf: dict[str, float] = {}

    # ---- indexing -------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> int:
        seen = {c.chunk_id for c in self.chunks}
        new = [c for c in chunks if c.chunk_id not in seen]  # idempotent ingest
        if not new:
            return 0
        vectors = self.embedder.embed([f"{c.title}. {c.section}. {c.text}" for c in new])
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks.extend(new)
        self._rebuild_bm25()
        return len(new)

    def _rebuild_bm25(self) -> None:
        self._bm25 = [Counter(tokenize(f"{c.title} {c.section} {c.text}")) for c in self.chunks]
        self._doc_len = [sum(c.values()) for c in self._bm25]
        n = len(self.chunks)
        df = Counter()
        for counts in self._bm25:
            df.update(counts.keys())
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- retrieval ------------------------------------------------------
    def _bm25_scores(self, query: str) -> np.ndarray:
        terms = tokenize(query)
        avg_len = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 1.0
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        k1, b = 1.5, 0.75
        for term in terms:
            idf = self._idf.get(term, 0.0)
            if idf == 0:
                continue
            for i, counts in enumerate(self._bm25):
                tf = counts.get(term, 0)
                if tf:
                    denom = tf + k1 * (1 - b + b * self._doc_len[i] / avg_len)
                    scores[i] += idf * tf * (k1 + 1) / denom
        return scores

    def search(self, query: str, top_k: int = 4, candidate_k: int = 20,
               hybrid: bool = True, mmr_lambda: float = 0.7,
               doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        qvec = self.embedder.embed_one(query)
        dense = self.vectors @ qvec                       # cosine (normalised)
        bm25 = self._bm25_scores(query)
        allowed = np.array([doc_ids is None or c.doc_id in doc_ids for c in self.chunks])

        def ranks(scores: np.ndarray) -> dict[int, int]:
            order = [i for i in np.argsort(-scores) if allowed[i]]
            return {idx: r + 1 for r, idx in enumerate(order)}

        dense_rank, bm25_rank = ranks(dense), ranks(bm25)
        fused = np.zeros(len(self.chunks))
        for i in range(len(self.chunks)):
            if not allowed[i]:
                fused[i] = -1
                continue
            fused[i] = 1.0 / (60 + dense_rank[i])
            if hybrid:
                fused[i] += 1.0 / (60 + bm25_rank[i])
        # Normalise fused score to ~0..1 for a stable abstention threshold.
        max_fused = 2.0 / 61 if hybrid else 1.0 / 61
        candidates = [i for i in np.argsort(-fused) if allowed[i]][:candidate_k]

        selected: list[int] = []
        while candidates and len(selected) < top_k:
            best, best_val = None, -1e9
            for i in candidates:
                relevance = fused[i] / max_fused
                redundancy = max((float(self.vectors[i] @ self.vectors[j]) for j in selected),
                                 default=0.0)
                val = mmr_lambda * relevance - (1 - mmr_lambda) * redundancy
                if val > best_val:
                    best, best_val = i, val
            selected.append(best)
            candidates.remove(best)

        q_terms = set(tokenize(query))
        total_idf = sum(self._idf.get(t, 1.0) for t in q_terms) or 1.0
        def relevance(i: int) -> float:
            present = q_terms & set(self._bm25[i].keys())
            return sum(self._idf.get(t, 1.0) for t in present) / total_idf
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(relevance(i)),
                           dense_score=float(dense[i]), bm25_score=float(bm25[i]), rank=r + 1)
            for r, i in enumerate(selected)
        ]
