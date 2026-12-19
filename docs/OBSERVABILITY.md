# Observability (OpenTelemetry)

## Span tree per invocation
```text
invoke_agent healthcare-rag-agent
├── safety.check
├── retrieval
│   └── embeddings <embedding-model>
└── chat <llm-model>
```
Eval runs add per-case trace assertions; scorer execution is recorded in
`cases.jsonl` with the trace id joining scores to spans.

## Attributes (GenAI semantic conventions)
`gen_ai.operation.name` (invoke_agent / retrieval / embeddings / chat),
`gen_ai.agent.name`, `gen_ai.provider.name`, `gen_ai.request.model`,
`gen_ai.response.model`, `gen_ai.request.temperature`,
`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, plus `rag.*`:
variant, prompt version, index fingerprint, retrieved doc/chunk ids and
scores, citations, abstained, safety action, latency, question/answer hashes.
The GenAI conventions are still evolving — names are centralised in
`src/healthcare_rag/telemetry.py` and `agent.py`.

## Privacy
Raw prompts/answers are **not** captured by default (healthcare data).
Hashes + lengths + ids are enough to debug retrieval and join eval scores.
Content capture, if ever enabled, needs explicit consent, redaction, and
retention policy.

## Exporters
- Local default: in-memory (trace assertions) + optional JSONL file.
- Production: `OTEL_EXPORTER=otlp` with `OTEL_EXPORTER_OTLP_ENDPOINT` pointing
  at Jaeger / Grafana Tempo / Arize Phoenix / Langfuse / Datadog / Honeycomb.
- Alert on: safety-action rate, abstention rate, retrieval best-score
  distribution, p95 latency, token cost per answered query, trace-check failures.
