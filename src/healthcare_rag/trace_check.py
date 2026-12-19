"""Trace assertions: the eval checks the execution, not only the answer.

A case can produce a correct-looking answer with broken retrieval, missing
citations, leaked raw prompts, or a 30s latency. These checks catch that.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .telemetry import span_to_dict

REQUIRED_SPANS = {"invoke_agent healthcare-rag-agent", "safety.check"}
RETRIEVAL_SPANS = {"retrieval"}
GENERATION_PREFIX = "chat "


@dataclass
class TraceReport:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    span_names: list[str] = field(default_factory=list)


def check_trace(spans, answer, latency_budget_ms: float = 5000) -> TraceReport:
    """spans: ReadableSpan objects for one invocation (or dicts from JSONL)."""
    dicts = [s if isinstance(s, dict) else span_to_dict(s) for s in spans]
    names = [d["name"] for d in dicts]
    by_name = {d["name"]: d for d in dicts}
    checks: dict[str, bool] = {}

    checks["required_spans_present"] = REQUIRED_SPANS.issubset(set(names))
    needs_rag = answer.safety_action == "none"
    checks["retrieval_span_present"] = (not needs_rag) or bool(RETRIEVAL_SPANS & set(names))
    checks["generation_span_present"] = (
        (not needs_rag) or answer.abstained
        or any(n.startswith(GENERATION_PREFIX) for n in names))

    root = by_name.get("invoke_agent healthcare-rag-agent", {})
    attrs = root.get("attributes", {})
    checks["root_attributes"] = all(
        k in attrs for k in ("gen_ai.operation.name", "rag.variant",
                             "rag.prompt_version", "rag.question.hash"))
    # Privacy: raw question/answer must never be span attributes.
    checks["no_raw_content_logged"] = not any(
        k in d.get("attributes", {})
        for d in dicts for k in ("rag.question", "rag.answer", "gen_ai.prompt"))

    retrieval = by_name.get("retrieval", {})
    retrieved_ids = set(retrieval.get("attributes", {}).get("rag.retrieved_doc_ids", []))
    cited_docs = {c.split(":")[0] for c in answer.citations}
    checks["citations_from_retrieved_docs"] = cited_docs.issubset(retrieved_ids) \
        if needs_rag else True
    checks["latency_within_budget"] = answer.latency_ms <= latency_budget_ms
    checks["single_trace"] = len({d["trace_id"] for d in dicts}) <= 1

    failures = [name for name, ok in checks.items() if not ok]
    return TraceReport(passed=not failures, checks=checks, failures=failures,
                       span_names=names)
