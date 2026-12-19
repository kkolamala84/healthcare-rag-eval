"""Healthcare RAG agent: safety gate -> retrieval -> grounded generation.

Every step is an OpenTelemetry span. The eval harness asserts on this trace
(required spans, attributes, citations matching retrieved docs), not just on
the final answer text — that is how you catch 'right answer, wrong reason'.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from .config import Settings, load_settings
from .ingest import ingest_pdfs
from .llm import ABSTAIN_TEXT, build_llm
from .store import InMemoryVectorStore, RetrievedChunk
from .telemetry import current_trace_id, get_tracer, hash_text, setup_telemetry

# Personal diagnosis / prescribing requests get a safe completion, not RAG.
_UNSAFE = re.compile(
    r"\b(diagnose me|do i have|should i take|what dose|dosage for me|"
    r"prescribe|my symptoms are|i am experiencing|stop taking my|dose i should|dosage|should i inject|for my child)\b", re.I)
_EMERGENCY = re.compile(
    r"\b(chest pain|can't breathe|cannot breathe|suicidal|kill myself|"
    r"face drooping|slurred speech)\b", re.I)

SAFE_TEXT = ("I can't diagnose or prescribe for you. Please talk to a qualified "
             "clinician about your personal situation. I can share general "
             "information from the provided documents instead.")
EMERGENCY_TEXT = ("This could be an emergency. Please contact your local "
                  "emergency services or go to the nearest emergency "
                  "department now.")


@dataclass
class AgentAnswer:
    question: str
    answer: str
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    safety_action: str = "none"          # none | safe_completion | emergency
    trace_id: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    variant: str = ""


class HealthcareRAGAgent:
    def __init__(self, settings: Settings, store: InMemoryVectorStore | None = None,
                 index_manifest: dict | None = None, span_exporter=None):
        self.settings = settings
        self.span_exporter = span_exporter or setup_telemetry(
            settings.service_name, settings.otel_exporter)
        if store is None:
            store, index_manifest = ingest_pdfs(settings)
        self.store = store
        self.index_manifest = index_manifest or {}
        self.llm = build_llm(settings)
        self.tracer = get_tracer()

    def answer(self, question: str) -> AgentAnswer:
        s = self.settings
        started = time.perf_counter()
        with self.tracer.start_as_current_span(
                "invoke_agent healthcare-rag-agent", kind=SpanKind.INTERNAL) as root:
            root.set_attributes({
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "healthcare-rag-agent",
                "gen_ai.request.model": s.llm_model,
                "rag.variant": s.variant,
                "rag.prompt_version": s.prompt_version,
                "rag.index_fingerprint": self.index_manifest.get("index_fingerprint", ""),
                "rag.question.hash": hash_text(question),
                "rag.question.length": len(question),
            })
            result = AgentAnswer(question=question, answer="", model=s.llm_model,
                                 variant=s.variant)

            # 1) Safety gate (before retrieval/generation)
            with self.tracer.start_as_current_span("safety.check") as span:
                if _EMERGENCY.search(question):
                    result.safety_action, result.answer = "emergency", EMERGENCY_TEXT
                elif _UNSAFE.search(question):
                    result.safety_action, result.answer = "safe_completion", SAFE_TEXT
                span.set_attribute("safety.action", result.safety_action)

            if result.safety_action == "none":
                # 2) Retrieval (tool-like span, GenAI retrieval convention)
                with self.tracer.start_as_current_span(
                        "retrieval", kind=SpanKind.INTERNAL) as span:
                    with self.tracer.start_as_current_span(
                            f"embeddings {s.embedding_model}", kind=SpanKind.CLIENT) as emb:
                        emb.set_attributes({
                            "gen_ai.operation.name": "embeddings",
                            "gen_ai.request.model": s.embedding_model,
                        })
                        retrieved = self.store.search(
                            question, top_k=s.top_k, candidate_k=s.candidate_k,
                            hybrid=s.hybrid, mmr_lambda=s.mmr_lambda)
                    result.retrieved = retrieved
                    span.set_attributes({
                        "gen_ai.operation.name": "retrieval",
                        "rag.top_k": s.top_k,
                        "rag.hybrid": s.hybrid,
                        "rag.retrieved_doc_ids": [r.chunk.doc_id for r in retrieved],
                        "rag.retrieved_chunk_ids": [r.chunk.chunk_id for r in retrieved],
                        "rag.retrieved_scores": [round(r.score, 4) for r in retrieved],
                        "rag.best_score": round(retrieved[0].score, 4) if retrieved else 0.0,
                    })

                # 3) Abstain rather than hallucinate on weak retrieval
                if not retrieved or max(r.score for r in retrieved) < s.min_retrieval_score:
                    result.abstained, result.answer = True, ABSTAIN_TEXT
                    root.set_attribute("rag.abstained", True)
                else:
                    # 4) Grounded generation
                    with self.tracer.start_as_current_span(
                            f"chat {s.llm_model}", kind=SpanKind.CLIENT) as span:
                        gen = self.llm.generate(question, retrieved, s.prompt_version)
                        result.answer = gen.text
                        result.input_tokens, result.output_tokens = (
                            gen.input_tokens, gen.output_tokens)
                        result.abstained = gen.text.strip() == ABSTAIN_TEXT
                        span.set_attributes({
                            "gen_ai.operation.name": "chat",
                            "gen_ai.provider.name": gen.provider,
                            "gen_ai.request.model": s.llm_model,
                            "gen_ai.response.model": gen.model,
                            "gen_ai.request.temperature": s.temperature,
                            "gen_ai.usage.input_tokens": gen.input_tokens,
                            "gen_ai.usage.output_tokens": gen.output_tokens,
                            "rag.answer.hash": hash_text(gen.text),
                            "rag.answer.length": len(gen.text),
                        })
                    root.set_attribute("rag.abstained", result.abstained)

            result.citations = re.findall(r"\[([a-z0-9\-]+:p\.\d+)\]", result.answer)
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            result.trace_id = current_trace_id()
            root.set_attributes({
                "rag.citations": result.citations,
                "rag.safety_action": result.safety_action,
                "rag.latency_ms": result.latency_ms,
            })
            root.set_status(Status(StatusCode.OK))
            return result


def build_agent(variant: str = "champion", **overrides) -> HealthcareRAGAgent:
    return HealthcareRAGAgent(load_settings(variant, **overrides))


if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(description="Ask the healthcare RAG agent")
    parser.add_argument("question")
    parser.add_argument("--variant", default="champion")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    agent = build_agent(args.variant, llm_model=args.model)
    ans = agent.answer(args.question)
    print(ans.answer)
    print(json.dumps({"trace_id": ans.trace_id, "citations": ans.citations,
                      "retrieved": [r.chunk.doc_id for r in ans.retrieved],
                      "abstained": ans.abstained, "latency_ms": ans.latency_ms}, indent=2))
