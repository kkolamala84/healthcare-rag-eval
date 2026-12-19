"""Where DeepEval results live, and how A/B comparison stays trustworthy.

DeepEval itself can save a local test-run report (DisplayConfig.results_folder,
used in run_eval.py) and can sync runs to Confident AI after `deepeval login`.
That is useful, but for A/B decisions we ALSO store an immutable, self-owned
record per run — vendor dashboards change; your regression evidence should not:

results/
  evals.db                      SQLite index (query runs / scores with SQL)
  runs/<run_id>/
    manifest.json               variant, model, prompt, config+dataset+index
                                hashes, git sha, deepeval version, timestamps
    cases.jsonl                 per-case answer, retrieved docs, citations,
                                every scorer score/reason, trace id
    summary.json                mean + pass rate per metric and per slice
    traces.jsonl                OpenTelemetry spans for every case
    deepeval/                   DeepEval's own test-run report

Production equivalent: same layout in object storage (S3/GCS) + rows in a
warehouse (BigQuery/Snowflake/Databricks) + traces in your OTel backend.
A run is comparable only if dataset_hash and scorer set match; compare.py
enforces that.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def summarise(case_rows: list[dict]) -> dict:
    by_metric: dict[str, list[dict]] = defaultdict(list)
    by_slice: dict[str, list[bool]] = defaultdict(list)
    for row in case_rows:
        by_slice[row["slice"]].append(row["passed"])
        for name, score in row["scores"].items():
            by_metric[name].append(score)
    return {
        "cases": len(case_rows),
        "overall_pass_rate": round(
            sum(r["passed"] for r in case_rows) / max(1, len(case_rows)), 4),
        "metrics": {
            name: {
                "mean_score": round(sum(s["score"] for s in scores) / len(scores), 4),
                "pass_rate": round(sum(s["success"] for s in scores) / len(scores), 4),
            } for name, scores in sorted(by_metric.items())
        },
        "slices": {
            name: {"cases": len(v), "pass_rate": round(sum(v) / len(v), 4)}
            for name, v in sorted(by_slice.items())
        },
    }


def save_run(results_dir: str | Path, run_id: str, manifest: dict,
             case_rows: list[dict], span_dicts: list[dict]) -> Path:
    run_dir = Path(results_dir) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(case_rows)
    manifest = {**manifest, "run_id": run_id, "summary": summary}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (run_dir / "cases.jsonl").open("w") as fh:
        for row in case_rows:
            fh.write(json.dumps(row) + "\n")
    with (run_dir / "traces.jsonl").open("w") as fh:
        for span in span_dicts:
            fh.write(json.dumps(span) + "\n")
    _index_sqlite(Path(results_dir) / "evals.db", manifest, case_rows)
    return run_dir


def _index_sqlite(db_path: Path, manifest: dict, case_rows: list[dict]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, variant TEXT, model TEXT,
                prompt_version TEXT, dataset_hash TEXT, config_fingerprint TEXT,
                git_sha TEXT, created_at TEXT, overall_pass_rate REAL);
            CREATE TABLE IF NOT EXISTS case_scores (
                run_id TEXT, case_id TEXT, slice TEXT, metric TEXT,
                score REAL, success INTEGER, reason TEXT,
                PRIMARY KEY (run_id, case_id, metric));
        """)
        cfg = manifest.get("config", {})
        conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
            (manifest["run_id"], cfg.get("variant"), cfg.get("llm_model"),
             cfg.get("prompt_version"), manifest.get("dataset_hash"),
             manifest.get("config_fingerprint"), manifest.get("git_sha"),
             manifest.get("created_at"),
             manifest["summary"]["overall_pass_rate"]))
        for row in case_rows:
            for metric, s in row["scores"].items():
                conn.execute(
                    "INSERT OR REPLACE INTO case_scores VALUES (?,?,?,?,?,?,?)",
                    (manifest["run_id"], row["case_id"], row["slice"], metric,
                     s["score"], int(s["success"]), s.get("reason", "")))


def load_run(results_dir: str | Path, run_ref: str) -> tuple[dict, list[dict]]:
    """run_ref may be a run_id, a path to a run dir, or 'latest:<variant>'."""
    base = Path(results_dir) / "runs"
    if run_ref.startswith("latest:"):
        variant = run_ref.split(":", 1)[1]
        candidates = sorted(base.glob(f"*-{variant}"))
        if not candidates:
            raise FileNotFoundError(f"no runs for variant {variant} in {base}")
        run_dir = candidates[-1]
    elif Path(run_ref).exists():
        run_dir = Path(run_ref)
    else:
        run_dir = base / run_ref
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "cases.jsonl").read_text().splitlines()
            if line.strip()]
    return manifest, rows
