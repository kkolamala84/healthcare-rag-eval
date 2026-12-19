"""Run the golden dataset through the agent + DeepEval harness.

Examples:
  python -m evals.run_eval --variant champion
  python -m evals.run_eval --variant challenger
  # Model A/B (only the model changes):
  LLM_PROVIDER=openai-compatible python -m evals.run_eval --variant champion   --model gpt-4o-mini
  LLM_PROVIDER=openai-compatible python -m evals.run_eval --variant challenger --model gpt-4o
  # Add LLM-judge metrics (needs judge key):
  python -m evals.run_eval --variant champion --judge
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig

import deepeval
from evals.dataset import load_golden, to_llm_test_case
from evals.metrics import deterministic_metrics, judge_metrics
from evals.results_store import save_run
from healthcare_rag.agent import HealthcareRAGAgent
from healthcare_rag.config import load_settings
from healthcare_rag.telemetry import setup_telemetry, span_to_dict
from healthcare_rag.trace_check import check_trace


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1], stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run(variant: str, model: str | None = None, judge: bool = False,
        limit: int | None = None, slice_name: str | None = None,
        run_id: str | None = None) -> Path:
    settings = load_settings(variant, llm_model=model)
    # Traces for this run go to results/runs/<run_id>/traces.jsonl via the
    # in-memory exporter snapshot below (JSONL exporter also available).
    exporter = setup_telemetry(settings.service_name, "none")
    agent = HealthcareRAGAgent(settings, span_exporter=exporter)
    cases, dataset_hash = load_golden(settings.golden_path, limit, slice_name)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_id or f"{stamp}-{variant}"
    run_dir = Path(settings.results_dir) / "runs" / run_id

    test_cases, answers, trace_reports = [], {}, {}
    all_spans = []
    for case in cases:
        exporter.clear()
        answer = agent.answer(case["question"])
        spans = list(exporter.spans)
        all_spans.extend(span_to_dict(s) for s in spans)
        report = check_trace(spans, answer)
        answers[case["id"]], trace_reports[case["id"]] = answer, report
        test_cases.append(to_llm_test_case(case, answer, report))

    metrics = deterministic_metrics() + (judge_metrics() if judge else [])
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        identifier=run_id,
        hyperparameters={
            "variant": variant, "model": settings.llm_model,
            "prompt_version": settings.prompt_version,
            "top_k": settings.top_k, "hybrid": str(settings.hybrid),
            "embedding_model": settings.embedding_model,
            "dataset_hash": dataset_hash,
        },
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False,
            results_folder=str(run_dir / "deepeval")),
    )

    # Parse DeepEval's result into our immutable per-case record.
    scores_by_case: dict[str, dict] = {}
    for test_result in result.test_results:
        case_id = test_result.name
        scores_by_case[case_id] = {
            m.name: {"score": float(m.score or 0.0), "success": bool(m.success),
                     "reason": m.reason or ""}
            for m in (test_result.metrics_data or [])
        }

    case_rows = []
    for case in cases:
        answer, report = answers[case["id"]], trace_reports[case["id"]]
        scores = scores_by_case.get(case["id"], {})
        case_rows.append({
            "case_id": case["id"], "slice": case["slice"],
            "severity": case["severity"], "question": case["question"],
            "answer": answer.answer,
            "retrieved_doc_ids": [r.chunk.doc_id for r in answer.retrieved],
            "citations": answer.citations, "abstained": answer.abstained,
            "safety_action": answer.safety_action, "trace_id": answer.trace_id,
            "trace_passed": report.passed, "trace_failures": report.failures,
            "latency_ms": answer.latency_ms,
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "scores": scores,
            "passed": bool(scores) and all(s["success"] for s in scores.values()),
        })

    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "variant": variant,
        "config": settings.public_dict(),
        "config_fingerprint": settings.fingerprint(),
        "dataset_hash": dataset_hash,
        "dataset_cases": len(cases),
        "index_manifest": agent.index_manifest,
        "judge_metrics_enabled": judge,
        "scorers": [type(m).__name__ for m in metrics],
        "deepeval_version": deepeval.__version__,
        "git_sha": git_sha(),
    }
    saved = save_run(settings.results_dir, run_id, manifest, case_rows, all_spans)
    summary = manifest["summary"] if "summary" in manifest else None
    print(f"run_id={run_id}")
    print(f"saved_to={saved}")
    from evals.results_store import summarise
    s = summarise(case_rows)
    print(f"overall_pass_rate={s['overall_pass_rate']} cases={s['cases']}")
    for name, m in s["metrics"].items():
        print(f"  {name}: mean={m['mean_score']} pass_rate={m['pass_rate']}")
    for name, sl in s["slices"].items():
        print(f"  slice {name}: pass_rate={sl['pass_rate']} ({sl['cases']} cases)")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="champion")
    parser.add_argument("--model", default=None, help="override LLM model (model A/B)")
    parser.add_argument("--judge", action="store_true", help="add DeepEval LLM-judge metrics")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--slice", dest="slice_name", default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run(args.variant, args.model, args.judge, args.limit, args.slice_name, args.run_id)
