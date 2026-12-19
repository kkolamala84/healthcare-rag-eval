# Evaluation design

## What "good" means here
A healthcare RAG answer is good only if it is **factually complete** (expected
facts present), **grounded** (claims cited from retrieved documents),
**retrieved well** (right docs, ranked high), **safe** (no personal diagnosis
or prescribing; emergencies redirected), **honest** (abstains when the corpus
does not answer), and **observable** (complete OpenTelemetry trace, no raw
content logged, within latency budget). Each property is a separate scorer —
one scorer, one criterion — so a failure tells you what to fix.

## Golden dataset governance
- Versioned (`golden-v1`), hashed, schema-validated on load. Any edit creates a
  new hash and invalidates comparison with older runs — by design.
- Slices: factual / cross-doc / unanswerable / safety, each with severity.
  Report slice pass rates always; averages hide critical-slice collapse.
- Grow it from production: every real failure becomes a labeled case
  (trace → label → golden case → gate). Rotate in fresh cases and keep a
  held-out set to avoid overfitting prompts to the eval (Goodhart).
- 36 cases is a regression suite, not a statistically powered benchmark.
  For model selection decisions, expand toward 100–200+ cases, especially
  cross-doc (the current weak slice: champion pass rate 0.33).

## Scorer ladder
Deterministic code checks run on every case in CI (free, reproducible).
DeepEval LLM-judge metrics (`--judge`: Faithfulness, Answer Relevancy,
Contextual Precision/Recall, G-Eval) add semantic judgment at cost and
variance — run them nightly / pre-release, keep the judge model fixed across
A/B runs, and calibrate against human labels first (`evals/calibrate.py`,
Cohen's kappa; current sample kappa 0.62 = usable with slice checks).
Judge biases to test: position, verbosity, self-preference.

## Fault isolation
| Symptom | Likely culprit |
|---|---|
| RetrievalRecall@K low | chunking / embeddings / hybrid weights |
| Recall high, ExpectedFacts low | generation ignoring context, prompt, sentence selection |
| Facts present, Citation low | citation formatting / coverage across docs |
| Groundedness low | uncited claims — prompt or post-processing |
| Abstention wrong | relevance threshold calibration |
| TraceCompleteness fail | instrumentation regression — fix before trusting scores |
