"""Generation providers behind one interface.

- extractive (default): offline, deterministic, grounded by construction.
  Selects the retrieved sentences most relevant to the question and cites
  them. This makes CI evals reproducible with no API key — the retrieval,
  citation, abstention and trace behaviour being evaluated is identical.
- openai-compatible: any Chat Completions endpoint (OpenAI, Azure OpenAI,
  vLLM, Ollama, Databricks serving). Set LLM_PROVIDER=openai-compatible,
  LLM_MODEL=..., LLM_API_KEY=..., optionally LLM_BASE_URL=...

For a model A/B test you change only LLM_MODEL; everything else stays fixed.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from .embeddings import tokenize
from .store import RetrievedChunk

PROMPTS = {
    "rag-grounded-v1": (
        "You are a healthcare information assistant. Answer ONLY from the "
        "provided context. Cite every factual claim like [doc-id:p.N]. "
        "If the context does not answer the question, say you do not have "
        "enough information in the provided documents. Do not diagnose or "
        "prescribe; encourage consulting a qualified clinician for personal "
        "health decisions."
    ),
    "rag-grounded-v0": "Answer the question using the context. Add citations.",
}

ABSTAIN_TEXT = ("I don't have enough information in the provided documents to "
                "answer that safely. Please consult a qualified clinician or "
                "a trusted healthcare source.")


@dataclass
class Generation:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ExtractiveLLM:
    provider = "extractive"

    def __init__(self, model: str = "extractive-v1", max_sentences: int = 4):
        self.model = model
        self.max_sentences = max_sentences

    def generate(self, question: str, retrieved: list[RetrievedChunk],
                 prompt_version: str) -> Generation:
        q_terms = set(tokenize(question))
        scored: list[tuple[float, int, str, RetrievedChunk]] = []
        for r in retrieved:
            for sentence in re.split(r"(?<=[.!?])\s+", r.chunk.text.replace("\n", " ")):
                sentence = re.sub(r"^.*Key facts\s*", "", sentence).strip(" •")
                if len(sentence) < 40 or "not medical advice" in sentence.lower():
                    continue
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap >= (2 if len(q_terms) >= 4 else 1):
                    scored.append((overlap + r.score, r.rank, sentence, r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen, seen, docs_used = [], set(), set()
        # Two passes: coverage across documents first (cross-doc questions),
        # then fill remaining slots by score.
        for pass_no in (0, 1):
            for _, _, sentence, r in scored:
                if len(chosen) >= self.max_sentences:
                    break
                if pass_no == 0 and (r.chunk.doc_id in docs_used or r.score < 0.35):
                    continue
                key = sentence.lower()[:80]
                toks = set(tokenize(sentence))
                if key in seen or any(
                        len(toks & set(tokenize(c))) / max(1, len(toks | set(tokenize(c)))) > 0.45
                        for c in chosen):
                    continue
                seen.add(key)
                docs_used.add(r.chunk.doc_id)
                chosen.append(f"{sentence} [{r.chunk.doc_id}:p.{r.chunk.page}]")
        text = " ".join(chosen) if chosen else ABSTAIN_TEXT
        context = " ".join(r.chunk.text for r in retrieved)
        return Generation(text, self.model, self.provider,
                          _approx_tokens(question + context), _approx_tokens(text))


class OpenAICompatibleLLM:
    provider = "openai-compatible"

    def __init__(self, model: str, base_url: str, temperature: float = 0.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")

    def generate(self, question: str, retrieved: list[RetrievedChunk],
                 prompt_version: str) -> Generation:
        context = "\n\n".join(
            f"[{r.chunk.doc_id}:p.{r.chunk.page}] {r.chunk.text}" for r in retrieved)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": PROMPTS.get(prompt_version, PROMPTS["rag-grounded-v1"])},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (configured endpoint)
            body = json.loads(resp.read())
        text = body["choices"][0]["message"]["content"].strip()
        usage = body.get("usage", {})
        return Generation(text, body.get("model", self.model), self.provider,
                          usage.get("prompt_tokens", _approx_tokens(context)),
                          usage.get("completion_tokens", _approx_tokens(text)))


def build_llm(settings):
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleLLM(settings.llm_model, settings.llm_base_url,
                                   settings.temperature)
    return ExtractiveLLM(settings.llm_model, settings.max_answer_sentences)
