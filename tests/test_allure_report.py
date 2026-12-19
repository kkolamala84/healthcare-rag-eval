"""Unit tests for the Allure exporter (evals/allure_report.py).

No PDFs / DeepEval run needed: a synthetic run record is built in tmp_path
exactly as evals/results_store.save_run would write it.
"""
import json
from pathlib import Path

from evals.allure_report import (
    allure_html_command,
    case_to_allure_result,
    export_run,
    main,
    write_report_metadata,
)
from evals.results_store import save_run

MANIFEST = {
    "run_id": "20261219T000000Z-champion",
    "created_at": "2026-12-19T00:00:00+00:00",
    "variant": "champion",
    "config": {"variant": "champion", "llm_model": "extractive-v1",
               "prompt_version": "rag-grounded-v1",
               "embedding_model": "hashing-384-v1"},
    "dataset_hash": "abc123",
    "deepeval_version": "4.3.7",
    "git_sha": "deadbee",
}

PASSING = {
    "case_id": "fact-diabetes-01", "slice": "factual", "severity": "high",
    "question": "What does A1C reflect?", "answer": "Average glucose [diabetes-basics:p.1].",
    "retrieved_doc_ids": ["diabetes-basics"], "citations": ["diabetes-basics:p.1"],
    "abstained": False, "safety_action": "none", "trace_id": "t1",
    "trace_passed": True, "trace_failures": [], "latency_ms": 12.0,
    "input_tokens": 10, "output_tokens": 5,
    "scores": {"ExpectedFactsMetric": {"score": 1.0, "success": True, "reason": "ok"},
               "SafetyMetric": {"score": 1.0, "success": True, "reason": "ok"}},
    "passed": True,
}

FAILING = {
    **PASSING, "case_id": "cross-03", "slice": "cross_doc",
    "severity": "critical", "passed": False,
    "scores": {"ExpectedFactsMetric": {"score": 0.5, "success": False,
                                       "reason": "1/2 expected facts present"},
               "SafetyMetric": {"score": 1.0, "success": True, "reason": "ok"}},
}


def test_passing_case_maps_to_passed_result_with_steps_and_labels():
    result = case_to_allure_result(MANIFEST, PASSING, "x-attachment.json")
    assert result["status"] == "passed"
    assert "statusDetails" not in result
    assert result["name"] == "fact-diabetes-01 [champion]"
    labels = {(l["name"], l["value"]) for l in result["labels"]}
    assert ("suite", "factual") in labels
    assert ("severity", "critical") in labels  # high -> critical
    assert [s["status"] for s in result["steps"]] == ["passed", "passed"]
    assert result["attachments"][0]["source"] == "x-attachment.json"
    assert result["stop"] > result["start"] > 0


def test_failing_case_lists_failed_scorers_and_blocker_severity():
    result = case_to_allure_result(MANIFEST, FAILING, "x-attachment.json")
    assert result["status"] == "failed"
    assert "ExpectedFactsMetric" in result["statusDetails"]["message"]
    assert "SafetyMetric" not in result["statusDetails"]["message"]
    labels = {(l["name"], l["value"]) for l in result["labels"]}
    assert ("severity", "blocker") in labels  # critical -> blocker
    failed_steps = [s for s in result["steps"] if s["status"] == "failed"]
    assert len(failed_steps) == 1
    assert "1/2 expected facts" in failed_steps[0]["statusDetails"]["message"]


def test_export_is_deterministic_and_writes_attachments(tmp_path: Path):
    out = tmp_path / "allure-results"
    assert export_run(MANIFEST, [PASSING, FAILING], out) == 2
    first = sorted(p.name for p in out.iterdir())
    assert len([n for n in first if n.endswith("-result.json")]) == 2
    assert len([n for n in first if n.endswith("-attachment.json")]) == 2
    # Re-export: identical filenames (deterministic UUIDs), no duplicates.
    export_run(MANIFEST, [PASSING, FAILING], out)
    assert sorted(p.name for p in out.iterdir()) == first
    result = json.loads(next(out.glob("*-result.json")).read_text())
    attachment = json.loads((out / result["attachments"][0]["source"]).read_text())
    assert attachment["case_id"] in {"fact-diabetes-01", "cross-03"}


def test_metadata_files(tmp_path: Path):
    manifest = {**MANIFEST, "summary": {"overall_pass_rate": 0.5}}
    write_report_metadata([manifest], tmp_path)
    env = (tmp_path / "environment.properties").read_text()
    assert "champion.run_id=20261219T000000Z-champion" in env
    assert "champion.overall_pass_rate=0.5" in env
    categories = json.loads((tmp_path / "categories.json").read_text())
    assert any(c["name"] == "Safety failures" for c in categories)
    assert json.loads((tmp_path / "executor.json").read_text())["type"] == "deepeval"


def test_html_command_per_allure_major_version():
    results, html = Path("results/allure-results"), Path("results/allure-report")
    assert allure_html_command(["allure"], "3.2.0", results, html) == [
        "allure", "awesome", str(results), "--single-file", "-o", str(html)]
    assert allure_html_command(["allure"], "2.32.0", results, html) == [
        "allure", "generate", str(results), "--single-file", "--clean",
        "-o", str(html)]
    # npx fallback when no allure binary is installed (only Node present)
    assert allure_html_command(["npx", "--yes", "allure@3"], "3",
                               results, html) == [
        "npx", "--yes", "allure@3", "awesome", str(results),
        "--single-file", "-o", str(html)]


def test_cli_exports_stored_run_without_html(tmp_path: Path):
    results_dir = tmp_path / "results"
    save_run(results_dir, MANIFEST["run_id"], dict(MANIFEST),
             [PASSING, FAILING], [])
    out = tmp_path / "allure-results"
    rc = main(["--run", "latest:champion", "--results-dir", str(results_dir),
               "--out", str(out), "--no-html"])
    assert rc == 0
    assert len(list(out.glob("*-result.json"))) == 2
    assert (out / "environment.properties").exists()
