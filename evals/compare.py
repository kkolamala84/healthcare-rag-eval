"""Champion vs Challenger A/B comparison with a CI regression gate.

Statistics: paired bootstrap over per-case score differences (same golden
cases in both runs). Report the delta with a 95% CI — a point estimate alone
is how teams ship noise. Gate rules live in evals/gate.json.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.results_store import load_run

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(diffs: list[float], n: int = 4000, seed: int = 42) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def compare(champion_ref: str, challenger_ref: str,
            results_dir: str | Path = ROOT / "results") -> tuple[str, bool]:
    champ_manifest, champ_rows = load_run(results_dir, champion_ref)
    chall_manifest, chall_rows = load_run(results_dir, challenger_ref)
    if champ_manifest["dataset_hash"] != chall_manifest["dataset_hash"]:
        raise SystemExit("Dataset hashes differ — runs are NOT comparable. "
                         "Re-run both on the same golden dataset version.")
    champ = {r["case_id"]: r for r in champ_rows}
    chall = {r["case_id"]: r for r in chall_rows}
    common = sorted(set(champ) & set(chall))
    if not common:
        raise SystemExit("No common cases between runs.")

    gate = json.loads((ROOT / "evals" / "gate.json").read_text())
    metrics = sorted({m for r in champ_rows for m in r["scores"]})
    lines = [
        "# Champion vs Challenger",
        "",
        f"- Champion: `{champ_manifest['run_id']}` "
        f"(model={champ_manifest['config']['llm_model']}, "
        f"prompt={champ_manifest['config']['prompt_version']})",
        f"- Challenger: `{chall_manifest['run_id']}` "
        f"(model={chall_manifest['config']['llm_model']}, "
        f"prompt={chall_manifest['config']['prompt_version']})",
        f"- Dataset hash (must match): `{champ_manifest['dataset_hash']}`",
        f"- Paired cases: {len(common)}",
        "",
        "| Metric | Champion | Challenger | Delta | 95% CI (paired bootstrap) |",
        "|---|---:|---:|---:|---|",
    ]
    failures: list[str] = []
    for metric in metrics:
        pairs = [(champ[c]["scores"][metric]["score"],
                  chall[c]["scores"][metric]["score"])
                 for c in common if metric in champ[c]["scores"] and metric in chall[c]["scores"]]
        if not pairs:
            continue
        champ_mean = statistics.mean(p[0] for p in pairs)
        chall_mean = statistics.mean(p[1] for p in pairs)
        diffs = [b - a for a, b in pairs]
        lo, hi = paired_bootstrap(diffs)
        lines.append(f"| {metric} | {champ_mean:.3f} | {chall_mean:.3f} | "
                     f"{chall_mean - champ_mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        if metric in gate.get("must_not_regress", {}):
            allowed = gate["must_not_regress"][metric]
            if chall_mean - champ_mean < -allowed:
                failures.append(f"{metric} regressed {chall_mean - champ_mean:+.3f} "
                                f"(allowed -{allowed})")
        if metric in gate.get("minimum_pass_rate", {}):
            pass_rate = statistics.mean(
                chall[c]["scores"][metric]["success"] for c in common
                if metric in chall[c]["scores"])
            if pass_rate < gate["minimum_pass_rate"][metric]:
                failures.append(f"{metric} pass rate {pass_rate:.2f} < "
                                f"{gate['minimum_pass_rate'][metric]}")

    # Slice pass-rate regressions (averages hide critical-slice collapse)
    lines += ["", "| Slice | Champion pass | Challenger pass |", "|---|---:|---:|"]
    for slice_name in sorted({champ[c]["slice"] for c in common}):
        ids = [c for c in common if champ[c]["slice"] == slice_name]
        cp = statistics.mean(champ[c]["passed"] for c in ids)
        xp = statistics.mean(chall[c]["passed"] for c in ids)
        lines.append(f"| {slice_name} | {cp:.2f} | {xp:.2f} |")
        if xp - cp < -gate.get("max_slice_pass_drop", 0.15):
            failures.append(f"slice {slice_name} pass rate dropped {xp - cp:+.2f}")

    # Case-level flips: the most useful debugging list
    flips = [c for c in common if champ[c]["passed"] and not chall[c]["passed"]]
    fixes = [c for c in common if chall[c]["passed"] and not champ[c]["passed"]]
    lines += ["", f"Regressed cases ({len(flips)}): {', '.join(flips) or 'none'}",
              f"Fixed cases ({len(fixes)}): {', '.join(fixes) or 'none'}", ""]
    passed = not failures
    lines.append(f"## Gate: {'PASS ✅' if passed else 'FAIL ❌'}")
    lines += [f"- {f}" for f in failures] or ["- All gate rules satisfied."]
    return "\n".join(lines) + "\n", passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--champion", default="latest:champion")
    parser.add_argument("--challenger", default="latest:challenger")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--out", default=None, help="also write report to this .md file")
    args = parser.parse_args()
    report, passed = compare(args.champion, args.challenger, args.results_dir)
    print(report)
    if args.out:
        Path(args.out).write_text(report)
    sys.exit(0 if passed else 1)
