"""Embedding providers.

Default is a deterministic hashing embedder so the whole project runs offline
with no API key and no model download (important for CI and reproducibility).
For production quality set EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
(or an API embedding model) — the store/agent code does not change.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in is are for with on as by at from that this it be can should what how why when which who does do much many according documents document".split())


def _stem(token: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(token) > 5 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower())
            if t not in STOP and len(t) > 2]


class HashingEmbedder:
    """Word unigram+bigram feature hashing, L2-normalised. Deterministic."""

    def __init__(self, dim: int = 384, model_id: str = "hashing-384-v1"):
        self.dim = dim
        self.model_id = model_id

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for feat, count in Counter(features).items():
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                idx, sign = h % self.dim, 1.0 if (h >> 8) % 2 == 0 else -1.0
                out[i, idx] += sign * (1.0 + math.log(count))
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class SentenceTransformerEmbedder:
    """Optional production embedder. Requires requirements-optional.txt."""

    def __init__(self, model_id: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model_id = model_id
        self._model = SentenceTransformer(model_id.replace("sentence-transformers/", ""))

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def build_embedder(model_id: str):
    if model_id.startswith("sentence-transformers/"):
        return SentenceTransformerEmbedder(model_id)
    return HashingEmbedder(model_id=model_id)
