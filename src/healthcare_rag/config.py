"""Configuration: one place for variant, model, retrieval and eval settings.

A/B testing rule: a run is only comparable when dataset hash + scorer versions
match, and exactly the intended variable (model / prompt / retrieval) differs.
Everything that can change an answer is captured in Settings and written into
the run manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    variant: str = "champion"               # champion | challenger | custom name
    # Generation
    llm_provider: str = "extractive"         # extractive (offline) | openai-compatible
    llm_model: str = "extractive-v1"
    llm_base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.0
    prompt_version: str = "rag-grounded-v1"
    max_answer_sentences: int = 4
    # Retrieval
    embedding_model: str = "hashing-384-v1"  # or sentence-transformers model name
    chunk_chars: int = 700
    chunk_overlap: int = 120
    top_k: int = 4
    candidate_k: int = 20
    hybrid: bool = True                      # dense + BM25, fused with RRF
    mmr_lambda: float = 0.7                  # 1.0 = relevance only
    min_retrieval_score: float = 0.40        # below this -> abstain
    # Paths
    pdf_dir: str = str(ROOT / "data" / "pdfs")
    golden_path: str = str(ROOT / "data" / "golden" / "golden_dataset.jsonl")
    results_dir: str = str(ROOT / "results")
    # Telemetry
    service_name: str = "healthcare-rag-agent"
    otel_exporter: str = "jsonl"             # jsonl | otlp | console | none
    capture_content: bool = False            # never log raw prompts by default

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def public_dict(self) -> dict:
        return asdict(self)


VARIANTS: dict[str, dict] = {
    # Champion: current production candidate.
    "champion": {},
    # Challenger: deliberately weaker retrieval so the A/B demo shows a real,
    # measurable delta. For a model A/B, keep retrieval identical and change
    # only --model / LLM_MODEL instead.
    "challenger": {
        "top_k": 2,
        "candidate_k": 8,
        "hybrid": False,
        "mmr_lambda": 1.0,
        "prompt_version": "rag-grounded-v0",
        "max_answer_sentences": 2,
    },
}


def load_settings(variant: str = "champion", **overrides) -> Settings:
    values: dict = dict(VARIANTS.get(variant, {}))
    values["variant"] = variant
    # Environment overrides (12-factor style); explicit overrides win last.
    env_map = {
        "LLM_PROVIDER": "llm_provider",
        "LLM_MODEL": "llm_model",
        "LLM_BASE_URL": "llm_base_url",
        "EMBEDDING_MODEL": "embedding_model",
        "PROMPT_VERSION": "prompt_version",
        "OTEL_EXPORTER": "otel_exporter",
    }
    for env_key, field_name in env_map.items():
        if os.getenv(env_key):
            values[field_name] = os.environ[env_key]
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        values.setdefault("otel_exporter", "otlp")
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Settings(**values)
