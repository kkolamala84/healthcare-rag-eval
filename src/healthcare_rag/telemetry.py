"""OpenTelemetry instrumentation.

Production pattern:
- One trace per agent invocation; child spans for retrieval, embeddings,
  generation and (during evals) each scorer.
- GenAI semantic-convention attribute names (gen_ai.*). These conventions are
  still evolving, so names live in this one module.
- Exporters: JSONL file (local default, what the eval trace-checker reads),
  OTLP/HTTP (set OTEL_EXPORTER=otlp + OTEL_EXPORTER_OTLP_ENDPOINT to send to
  Jaeger / Grafana Tempo / Arize Phoenix / Langfuse / Datadog), or console.
- Privacy: raw prompts/answers are NOT captured by default (healthcare data).
  We record hashes, lengths, doc ids, scores, tokens and latency instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

_lock = threading.Lock()
_provider: TracerProvider | None = None
_memory_exporter: "MemorySpanExporter | None" = None


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class MemorySpanExporter(SpanExporter):
    """Keeps spans in memory so evals/tests can assert on the trace."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def clear(self):
        self.spans.clear()


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON object per span. The eval trace-checker reads this."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans):
        with _lock, self.path.open("a", encoding="utf-8") as fh:
            for span in spans:
                fh.write(json.dumps(span_to_dict(span)) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass


def span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    ctx = span.context
    return {
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
        "name": span.name,
        "kind": str(span.kind),
        "start_time_ns": span.start_time,
        "end_time_ns": span.end_time,
        "duration_ms": round((span.end_time - span.start_time) / 1e6, 3),
        "status": str(span.status.status_code),
        "attributes": dict(span.attributes or {}),
        "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in span.events],
    }


def setup_telemetry(service_name: str, exporter: str = "jsonl",
                    jsonl_path: str | Path | None = None) -> MemorySpanExporter:
    """Idempotent. Always also records to memory for trace assertions."""
    global _provider, _memory_exporter
    if _provider is not None:
        return _memory_exporter  # type: ignore[return-value]
    resource = Resource.create({
        "service.name": service_name,
        "service.version": os.getenv("SERVICE_VERSION", "0.1.0"),
        "deployment.environment": os.getenv("DEPLOYMENT_ENV", "local"),
    })
    _provider = TracerProvider(resource=resource)
    _memory_exporter = MemorySpanExporter()
    _provider.add_span_processor(SimpleSpanProcessor(_memory_exporter))
    if exporter == "jsonl" and jsonl_path:
        _provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jsonl_path)))
    elif exporter == "console":
        _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(_provider)
    return _memory_exporter


def get_tracer():
    return trace.get_tracer("healthcare_rag")


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx and ctx.trace_id else None
