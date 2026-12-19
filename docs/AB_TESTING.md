# A/B testing and where results are stored

## Storage layers
1. **DeepEval report**: `results/runs/<run_id>/deepeval/test_run_*.json`
   (via `DisplayConfig(results_folder=...)`). `deepeval login` additionally
   syncs runs to Confident AI for dashboards and team review.
2. **Immutable run record** (source of truth for decisions):
   `results/runs/<run_id>/manifest.json` (config, model, prompt version,
   dataset/index/config hashes, git SHA, DeepEval version),
   `cases.jsonl` (per-case answer/retrieval/citations/scores/trace id),
   `summary.json`, `traces.jsonl`.
3. **SQLite index**: `results/evals.db` — query e.g.
   `SELECT variant, model, overall_pass_rate FROM runs ORDER BY created_at;`
   Production: object storage for run folders + warehouse tables + OTel backend.

## Rules for a valid A/B
- Same golden dataset hash (enforced), same scorers, same judge model.
- Change **one** variable: model, prompt version, or retrieval config.
- Compare paired by case; report delta with paired-bootstrap 95% CI.
  A delta whose CI includes 0 is not evidence of improvement.
- Gate on slices and safety, not only the mean (`evals/gate.json`):
  Safety and TraceCompleteness must stay at 100% pass.
- Online follow-up: shadow eval on live traffic, then canary/A-B for user
  impact; monitor drift (input mix, score distribution, abstention rate,
  latency, cost) with sampled online evals.

## Commands
```bash
PYTHONPATH=src:. python -m evals.run_eval --variant champion   --model <model-a>
PYTHONPATH=src:. python -m evals.run_eval --variant challenger --model <model-b>
PYTHONPATH=src:. python -m evals.compare --out results/ab-comparison.md  # exit 1 = gate fail
```
