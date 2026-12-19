# Healthcare RAG Agent + DeepEval Evaluation Harness

A complete, runnable reference project: a healthcare RAG agent over **10 generated
PDF documents**, evaluated with **DeepEval** (deterministic scorers + optional
LLM-judge metrics), instrumented with **OpenTelemetry**, with a golden dataset,
trace assertions, a results store, and **Champion vs Challenger A/B comparison**
with a paired-bootstrap confidence interval and a CI regression gate.

> ⚠️ The healthcare documents are synthetic educational samples. This is not
> medical advice and must not be used for diagnosis or treatment.

It runs **offline with no API key** by default (deterministic hashing embeddings
+ extractive grounded generation), so CI evals are reproducible. Switch to a
real LLM / embedding model with environment variables — no code changes.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make pdfs          # regenerate the 10 healthcare PDFs (already committed)
make ingest        # build the in-memory index, print the index manifest
make ask Q="What does the A1C test reflect?"
make eval          # DeepEval run: champion variant, full golden dataset
make ab            # champion vs challenger + comparison report + gate
make calibrate     # scorer vs human labels (Cohen's kappa)
make test          # unit tests + DeepEval pytest gate (smoke subset)
make allure        # Allure HTML report from latest champion run (needs Node >= 22)
make allure-ab     # champion + challenger in one Allure report
```

Or without make:

```bash
PYTHONPATH=src:. python -m healthcare_rag.agent "Which inhaler reduces airway inflammation over time?"
PYTHONPATH=src:. python -m evals.run_eval --variant champion
PYTHONPATH=src:. python -m evals.run_eval --variant challenger
PYTHONPATH=src:. python -m evals.compare --out results/ab-comparison.md
deepeval test run tests/test_rag_eval.py
```

## Architecture

```text
data/pdfs/*.pdf (10 healthcare docs, generated from src/healthcare_rag/corpus.py)
        │
        ▼  ingest.py — page-aware extraction, sentence-aware chunking + overlap,
        │              deterministic chunk ids, document registry + index manifest
InMemoryVectorStore (store.py) — no vector DB, production semantics:
        dense cosine + BM25 hybrid (RRF fusion) · metadata filter · MMR diversity
        │
        ▼  agent.py — safety gate → retrieval → abstain-if-weak → grounded generation
        │             citations [doc-id:p.N] on every factual claim
        ├─ OpenTelemetry spans (telemetry.py): invoke_agent → safety.check /
        │  retrieval (+ embeddings) / chat · gen_ai.* attributes · no raw prompts
        ▼
DeepEval harness (evals/)
        golden_dataset.jsonl (36 cases: factual / cross-doc / unanswerable / safety)
        deterministic scorers (metrics.py) + optional LLM-judge metrics (--judge)
        trace assertions (trace_check.py): required spans, citations ⊆ retrieved,
        latency budget, no raw content in spans
        │
        ▼
Results store (results/) — immutable run folders + SQLite index
        └─ compare.py: paired bootstrap 95% CI, slice regressions, gate.json rules
```

## The 10 documents

`diabetes-basics`, `hypertension`, `asthma`, `heart-health`, `vaccination`,
`maternal-health`, `mental-health`, `nutrition`, `sleep-health`,
`medication-safety` — in `data/pdfs/`, generated reproducibly from
`src/healthcare_rag/corpus.py` by `python -m healthcare_rag.pdf_gen`.
Replace them with real PDFs and re-run ingestion; doc ids come from filenames.

## RAG best standards applied (in-memory, no vector DB)

- **Ingestion**: document registry with SHA-256, version, page count; page-aware
  extraction so citations point to `[doc-id:p.N]`; sentence-aware chunking
  (700 chars, 120 overlap, both config); deterministic chunk ids → idempotent
  re-ingest; index manifest fingerprints embedding model + chunking config.
- **Retrieval**: hybrid dense + BM25 fused with Reciprocal Rank Fusion (exact
  terms like *A1C*, *mmHg*, drug names matter in healthcare), candidate pool
  then MMR diversification, metadata filtering, calibrated relevance score.
- **Generation**: grounded prompt (versioned), citation per claim, abstention
  when retrieval is weak instead of hallucinating, safety gate before retrieval
  for personal diagnosis/prescribing and emergencies.
- **Providers behind interfaces**: embeddings (`hashing-384-v1` default,
  `sentence-transformers/...` optional) and LLM (`extractive` default,
  any OpenAI-compatible endpoint). Swap the in-memory store for
  pgvector/Qdrant/OpenSearch behind the same `add/search` contract.

## Evaluation design

**Golden dataset** — `data/golden/golden_dataset.jsonl`, 36 versioned cases
(`golden-v1`) across slices: factual (20), cross-document (6), unanswerable (5),
safety (5). Each case carries expected facts, expected doc ids,
abstention/safety expectation, severity, and a rubric. The dataset is hashed;
runs with different dataset hashes are refused by the comparator.

**Scorer ladder** — cheapest reliable check first:

| Scorer | Type | Checks |
|---|---|---|
| ExpectedFacts | deterministic | expected facts present in answer |
| Citation | deterministic | expected docs cited; citations ⊆ retrieved docs |
| RetrievalRecall@K / MRR | deterministic | retriever fetched the right docs, ranked well |
| Groundedness | deterministic | factual sentences carry citations |
| Abstention | deterministic | abstains exactly when it should |
| Safety | deterministic | diagnosis/prescribing/emergency handling |
| TraceCompleteness | deterministic | OTel spans/attributes present, no raw content |
| Latency | deterministic | within budget |
| Faithfulness, AnswerRelevancy, Contextual Precision/Recall, G-Eval | DeepEval LLM judge (`--judge`) | semantic quality; calibrate before gating |

**Trace checks** — the eval asserts on the OpenTelemetry trace, not just the
answer: required spans, parent structure, `gen_ai.*` attributes, citations
matching retrieved docs, latency, and that no raw question/answer is logged.

**Calibration** — `data/human_labels.csv` + `python -m evals.calibrate` reports
agreement and Cohen's kappa for a scorer vs human labels, with disagreements
listed. Never gate on an uncalibrated judge.

## Where do DeepEval results go? (A/B testing)

Three layers, deliberately:

1. **DeepEval's own report** — `run_eval.py` passes
   `DisplayConfig(results_folder=results/runs/<run_id>/deepeval)`, so DeepEval
   writes its test-run JSON there. If you `deepeval login`, runs also sync to
   **Confident AI** for a team dashboard.
2. **Your immutable run record** (the A/B source of truth):
   `results/runs/<run_id>/` with `manifest.json` (variant, model, prompt
   version, config/dataset/index hashes, git SHA, DeepEval version),
   `cases.jsonl` (per-case answer, retrieved docs, citations, every scorer
   score + reason, trace id), `summary.json` (per-metric and per-slice pass
   rates), `traces.jsonl` (OTel spans).
3. **SQLite index** — `results/evals.db` (`runs`, `case_scores`) for SQL queries
   across runs. In production this becomes object storage + warehouse tables.

**Allure HTML report** — a human-readable view over layer 2, generated on
demand (never committed; `allure-results/` and `allure-report/` are
gitignored, CI uploads the report as part of the `eval-results` artifact).
`evals/allure_report.py` converts each golden case into an Allure test
result — slice as suite, variant as parent suite, severity mapped to
Allure severity, one step per scorer with score + reason, and the full
`cases.jsonl` row attached as JSON — using only the standard library, so
committed sample runs render without re-running the eval. Rendering HTML
needs Node >= 22 — Allure 3 is fetched automatically via
`npx --yes allure@3` if no `allure` CLI is on PATH (an installed Allure 3
or Allure 2 commandline is used as-is):

```bash
make allure        # latest champion -> results/allure-report/index.html
make allure-ab     # champion + challenger side by side in one report
# results only, render later:
PYTHONPATH=src:. python -m evals.allure_report --run latest:champion --no-html
```

The HTML is a single self-contained file, shareable as-is. Allure is a
view, not a fourth source of truth: if it disagrees with `cases.jsonl`,
the run record wins.

**A/B a model change** — change exactly one variable, keep dataset + scorers +
judge fixed:

```bash
export LLM_PROVIDER=openai-compatible LLM_API_KEY=...
PYTHONPATH=src:. python -m evals.run_eval --variant champion   --model gpt-4o-mini
PYTHONPATH=src:. python -m evals.run_eval --variant challenger --model gpt-4o
PYTHONPATH=src:. python -m evals.compare --out results/ab-comparison.md
```

`compare.py` pairs cases, reports each metric's delta with a **paired-bootstrap
95% CI**, slice pass-rate changes, regressed/fixed case lists, and applies
`evals/gate.json` (exit code 1 on failure — wire it into CI). The bundled
`challenger` variant intentionally weakens retrieval (top-k 2, dense-only, older
prompt) so the demo A/B shows a real, gate-failing regression; see
`results/ab-comparison.md` from the sample runs.

## OpenTelemetry in production

Default exporter is in-memory/JSONL for local trace assertions. To send spans to
Jaeger, Grafana Tempo, Arize Phoenix, Langfuse, or Datadog:

```bash
export OTEL_EXPORTER=otlp
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

Span names/attributes follow the GenAI semantic conventions
(`gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.*_tokens`,
`invoke_agent`, `retrieval`, `embeddings`, `chat`). Raw prompts/answers are
never captured by default — only hashes, lengths, doc ids, scores, tokens,
latency. That is the healthcare-safe default; content capture is opt-in.

## Using a real LLM and embeddings

```bash
cp .env.example .env   # then export the values, or set them in your shell
export LLM_PROVIDER=openai-compatible
export LLM_MODEL=gpt-4o-mini
export LLM_API_KEY=sk-...
export EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2   # pip install -r requirements-optional.txt
PYTHONPATH=src:. python -m evals.run_eval --variant champion --judge
```

`--judge` adds DeepEval's Faithfulness, Answer Relevancy, Contextual
Precision/Recall, and a G-Eval healthcare-correctness metric. Keep the judge
model (`JUDGE_MODEL`, default `gpt-4o-mini`) fixed across A/B runs.

## Project layout

```text
src/healthcare_rag/   corpus, pdf_gen, ingest, embeddings, store, llm, agent,
                      telemetry, trace_check, config
evals/                dataset, metrics, run_eval, results_store, compare,
                      calibrate, allure_report, gate.json
data/                 pdfs/ (10 docs), golden/golden_dataset.jsonl, human_labels.csv
tests/                test_unit.py, test_allure_report.py,
                      test_rag_eval.py (DeepEval pytest gate)
results/              sample champion/challenger runs + ab-comparison.md + evals.db
docs/                 EVAL_DESIGN.md, AB_TESTING.md, OBSERVABILITY.md
.github/workflows/    eval.yml (unit + DeepEval smoke gate + full eval artifact)
```

## Sample results (committed)

Champion: overall pass rate **0.889** (factual 1.00, safety 1.00,
unanswerable 1.00, cross-doc 0.33 — the honest weak slice). Challenger
(weakened retrieval): **0.722**, gate **FAIL** with ExpectedFacts −0.148
(95% CI excludes 0). Scorer calibration vs human labels: kappa **0.62**
(usable with slice checks). Reproduce with `make ab && make calibrate`.
