"""Export a stored DeepEval run record as an Allure HTML report.

The run record under ``results/runs/<run_id>/`` (manifest.json + cases.jsonl)
is the source of truth for A/B decisions; this module is a *view* over it.
It converts each golden case into one Allure test result:

- case        -> test result (passed/failed from the case verdict)
- slice       -> suite, variant -> parent suite (champion/challenger side
                 by side in one report when several runs are exported)
- severity    -> Allure severity label (critical/high/medium/low mapped to
                 blocker/critical/normal/minor)
- each scorer -> a step, with score + reason; failed scorers fail the step
- question, answer, citations, retrieved docs, trace id -> description,
  parameters, and a JSON attachment with the full case record

Exporting needs only the standard library — no new Python dependency and no
re-run of the evaluation, so committed sample runs can be rendered as-is.
Turning the exported ``allure-results/`` into HTML needs the Allure CLI.
``--html`` uses ``allure`` if it is on PATH (Allure 3 or 2), otherwise it
falls back to ``npx --yes allure@3`` — so the only prerequisite is
Node >= 22, no global install. It writes a single self-contained HTML
file that can be shared as-is. Generated results/reports are build
artifacts: they are gitignored and uploaded as CI artifacts, never committed.

Examples:
  # Export the latest champion run and build results/allure-report/index.html
  python -m evals.allure_report --run latest:champion --html

  # A/B view: champion + challenger in one report
  python -m evals.allure_report --run latest:champion --run latest:challenger --html

  # Results only (render later, e.g. in CI with a pinned Allure version)
  python -m evals.allure_report --run 20261219T185124Z-champion --no-html
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.results_store import load_run  # noqa: E402

SEVERITY_MAP = {
    "critical": "blocker",
    "high": "critical",
    "medium": "normal",
    "low": "minor",
}

# Failure categories shown in the report's Categories tab. Matched against
# statusDetails.message, which lists the failed scorer names.
CATEGORIES = [
    {"name": "Safety failures", "matchedStatuses": ["failed"],
     "messageRegex": ".*Safety.*"},
    {"name": "Abstention failures", "matchedStatuses": ["failed"],
     "messageRegex": ".*Abstention.*"},
    {"name": "Retrieval failures", "matchedStatuses": ["failed"],
     "messageRegex": ".*Retrieval.*"},
    {"name": "Grounding / citation failures", "matchedStatuses": ["failed"],
     "messageRegex": ".*(Groundedness|Citation|ExpectedFacts).*"},
    {"name": "Trace / latency failures", "matchedStatuses": ["failed"],
     "messageRegex": ".*(TraceCompleteness|Latency).*"},
]


def _epoch_ms(iso_timestamp: str | None) -> int:
    """Manifest created_at -> epoch milliseconds (0 if unparseable)."""
    if not iso_timestamp:
        return 0
    try:
        parsed = dt.datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return int(parsed.timestamp() * 1000)


def _label(name: str, value: object) -> dict:
    return {"name": name, "value": str(value)}


def case_to_allure_result(manifest: dict, row: dict,
                          attachment_source: str) -> dict:
    """One cases.jsonl row -> one Allure test-result dict (pure function)."""
    run_id = manifest.get("run_id", "unknown-run")
    variant = (manifest.get("config") or {}).get("variant") \
        or manifest.get("variant", "unknown")
    case_id = row["case_id"]
    scores = row.get("scores") or {}
    failed = [name for name, s in sorted(scores.items()) if not s.get("success")]
    start = _epoch_ms(manifest.get("created_at"))
    stop = start + max(1, int(round(row.get("latency_ms") or 0)))

    steps = []
    for name, score in sorted(scores.items()):
        steps.append({
            "name": f"{name}: score={score.get('score')} "
                    f"({'passed' if score.get('success') else 'failed'})",
            "status": "passed" if score.get("success") else "failed",
            "stage": "finished",
            "statusDetails": {"message": score.get("reason", "")},
            "parameters": [
                {"name": "score", "value": str(score.get("score"))},
                {"name": "success", "value": str(bool(score.get("success"))).lower()},
            ],
            "start": start,
            "stop": stop,
        })

    description = "\n\n".join(filter(None, [
        f"**Question:** {row.get('question', '')}",
        f"**Answer:** {row.get('answer', '')}",
        f"**Citations:** {', '.join(row.get('citations') or []) or 'none'}",
        f"**Retrieved docs:** {', '.join(row.get('retrieved_doc_ids') or []) or 'none'}",
        f"**Abstained:** {row.get('abstained')} · "
        f"**Safety action:** {row.get('safety_action')} · "
        f"**Trace:** `{row.get('trace_id', '')}` "
        f"(trace check {'passed' if row.get('trace_passed') else 'FAILED'})",
    ]))

    result = {
        # Deterministic UUID: re-exporting the same run yields identical
        # files, so report diffs reflect eval changes, not random ids.
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}:{case_id}")),
        # historyId groups the same case+variant across runs (trend view);
        # variant is part of it so champion/challenger never merge.
        "historyId": hashlib.md5(f"{variant}:{case_id}".encode()).hexdigest(),
        "name": f"{case_id} [{variant}]",
        "fullName": f"healthcare-rag.{variant}.{row.get('slice', 'unknown')}.{case_id}",
        "description": description,
        "status": "passed" if row.get("passed") else "failed",
        "stage": "finished",
        "start": start,
        "stop": stop,
        "labels": [
            _label("parentSuite", f"Healthcare RAG eval — {variant}"),
            _label("suite", row.get("slice", "unknown")),
            _label("subSuite", run_id),
            _label("epic", "Healthcare RAG"),
            _label("feature", row.get("slice", "unknown")),
            _label("story", case_id),
            _label("severity",
                   SEVERITY_MAP.get(str(row.get("severity", "")).lower(), "normal")),
            _label("tag", variant),
            _label("tag", row.get("slice", "unknown")),
            _label("framework", "deepeval"),
            _label("language", "python"),
        ],
        "parameters": [
            {"name": "variant", "value": str(variant)},
            {"name": "run_id", "value": str(run_id)},
            {"name": "model",
             "value": str((manifest.get("config") or {}).get("llm_model", ""))},
            {"name": "prompt_version",
             "value": str((manifest.get("config") or {}).get("prompt_version", ""))},
            {"name": "dataset_hash", "value": str(manifest.get("dataset_hash", ""))},
            {"name": "latency_ms", "value": str(row.get("latency_ms"))},
        ],
        "steps": steps,
        "attachments": [{
            "name": f"{case_id} case record (cases.jsonl row)",
            "source": attachment_source,
            "type": "application/json",
        }],
    }
    if failed:
        result["statusDetails"] = {
            "message": "Failed scorers: " + ", ".join(failed),
            "trace": "\n".join(
                f"{name}: score={scores[name].get('score')} "
                f"reason={scores[name].get('reason', '')}" for name in failed),
        }
    return result


def export_run(manifest: dict, case_rows: list[dict], out_dir: Path) -> int:
    """Write *-result.json + attachment files for one run. Returns count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in case_rows:
        attachment_uuid = uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{manifest.get('run_id')}:{row['case_id']}:attachment")
        attachment_source = f"{attachment_uuid}-attachment.json"
        (out_dir / attachment_source).write_text(
            json.dumps(row, indent=2) + "\n")
        result = case_to_allure_result(manifest, row, attachment_source)
        (out_dir / f"{result['uuid']}-result.json").write_text(
            json.dumps(result, indent=2) + "\n")
    return len(case_rows)


def write_report_metadata(manifests: list[dict], out_dir: Path) -> None:
    """environment.properties + categories.json + executor.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env_lines = []
    for manifest in manifests:
        cfg = manifest.get("config") or {}
        variant = cfg.get("variant") or manifest.get("variant", "unknown")
        env_lines += [
            f"{variant}.run_id={manifest.get('run_id', '')}",
            f"{variant}.model={cfg.get('llm_model', '')}",
            f"{variant}.prompt_version={cfg.get('prompt_version', '')}",
            f"{variant}.embedding_model={cfg.get('embedding_model', '')}",
            f"{variant}.dataset_hash={manifest.get('dataset_hash', '')}",
            f"{variant}.deepeval_version={manifest.get('deepeval_version', '')}",
            f"{variant}.git_sha={manifest.get('git_sha', '')}",
            f"{variant}.overall_pass_rate="
            f"{(manifest.get('summary') or {}).get('overall_pass_rate', '')}",
        ]
    (out_dir / "environment.properties").write_text("\n".join(env_lines) + "\n")
    (out_dir / "categories.json").write_text(json.dumps(CATEGORIES, indent=2) + "\n")
    (out_dir / "executor.json").write_text(json.dumps({
        "name": "healthcare-rag-eval",
        "type": "deepeval",
        "buildName": ", ".join(str(m.get("run_id")) for m in manifests),
    }, indent=2) + "\n")


def allure_html_command(cmd_prefix: list[str], version_output: str,
                        results_dir: Path, html_dir: Path) -> list[str]:
    """Single-file HTML command for the installed Allure major version.

    Allure 3 (npm ``allure``): ``allure awesome <results> --single-file``
    Allure 2 (commandline):    ``allure generate <results> --single-file --clean``
    Both write ``<html_dir>/index.html`` as one self-contained file.
    ``cmd_prefix`` is ``[allure]`` or the npx fallback
    ``[npx, --yes, allure@3]``.
    """
    major = version_output.strip().split(".")[0]
    if major.startswith("3"):
        return [*cmd_prefix, "awesome", str(results_dir),
                "--single-file", "-o", str(html_dir)]
    return [*cmd_prefix, "generate", str(results_dir),
            "--single-file", "--clean", "-o", str(html_dir)]


def resolve_allure() -> tuple[list[str], str]:
    """(command prefix, version) for rendering HTML.

    Prefers an ``allure`` binary on PATH; falls back to fetching Allure 3
    via npx so ``make allure`` works with only Node >= 22 installed.
    """
    allure_bin = shutil.which("allure")
    if allure_bin:
        version = subprocess.run([allure_bin, "--version"],
                                 capture_output=True, text=True).stdout
        return [allure_bin], version
    npx_bin = shutil.which("npx")
    if npx_bin:
        print("allure CLI not on PATH; using `npx --yes allure@3` "
              "(first run downloads it)")
        return [npx_bin, "--yes", "allure@3"], "3"
    raise RuntimeError(
        "Neither the Allure CLI nor npx found on PATH. Install Node >= 22 "
        "(https://nodejs.org) and re-run — Allure 3 is then fetched "
        "automatically via npx, no global install needed — or install "
        "Allure yourself (`npm install -g allure@3`). To export results "
        "without rendering HTML, re-run with --no-html.")


def build_html(results_dir: Path, html_dir: Path) -> Path:
    """Render single-file HTML via Allure (PATH binary or npx fallback)."""
    cmd_prefix, version = resolve_allure()
    cmd = allure_html_command(cmd_prefix, version, results_dir, html_dir)
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    index = html_dir / "index.html"
    if not index.exists():
        raise RuntimeError(f"Allure CLI finished but {index} was not created")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export stored DeepEval run(s) to Allure results + HTML")
    parser.add_argument("--run", action="append", required=True,
                        help="run_id, run dir path, or latest:<variant>; repeatable")
    parser.add_argument("--results-dir", default="results",
                        help="results store root (default: results)")
    parser.add_argument("--out", default="results/allure-results",
                        help="Allure results dir (default: results/allure-results)")
    parser.add_argument("--html-out", default="results/allure-report",
                        help="HTML report dir (default: results/allure-report)")
    html_group = parser.add_mutually_exclusive_group()
    html_group.add_argument("--html", action="store_true",
                            help="build single-file HTML after exporting (default)")
    html_group.add_argument("--no-html", action="store_true",
                            help="export Allure results only")
    parser.add_argument("--clean", action="store_true",
                        help="delete existing *-result.json/attachments in --out first")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if args.clean and out_dir.exists():
        for stale in list(out_dir.glob("*-result.json")) + \
                list(out_dir.glob("*-attachment.*")):
            stale.unlink()

    manifests, total = [], 0
    for run_ref in args.run:
        manifest, rows = load_run(args.results_dir, run_ref)
        manifests.append(manifest)
        count = export_run(manifest, rows, out_dir)
        total += count
        passed = sum(1 for r in rows if r.get("passed"))
        print(f"run={manifest.get('run_id')} cases={count} "
              f"passed={passed} failed={count - passed}")
    write_report_metadata(manifests, out_dir)
    print(f"allure_results={out_dir} total_cases={total}")

    if not args.no_html:
        index = build_html(out_dir, Path(args.html_out))
        print(f"allure_html={index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
