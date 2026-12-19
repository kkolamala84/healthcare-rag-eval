"""Judge/scorer calibration against human labels (Cohen's kappa).

Never gate a release on an uncalibrated judge. Workflow:
1. Humans label a sample of real outputs (data/human_labels.csv).
2. Run this script against an eval run + the metric you want to trust
   (deterministic scorer here; swap in a G-Eval/Faithfulness metric name
   when running with --judge).
3. Report kappa + confusion per slice. Low kappa = fix the rubric first.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.results_store import load_run

ROOT = Path(__file__).resolve().parents[1]


def cohens_kappa(pairs: list[tuple[int, int]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in pairs if a == b) / n
    p_human = sum(a for a, _ in pairs) / n
    p_scorer = sum(b for _, b in pairs) / n
    expected = p_human * p_scorer + (1 - p_human) * (1 - p_scorer)
    return 1.0 if expected == 1 else (agree - expected) / (1 - expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="latest:champion")
    parser.add_argument("--metric", default="ExpectedFactsMetric")
    parser.add_argument("--labels", default=str(ROOT / "data" / "human_labels.csv"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    labels = {r["case_id"]: int(r["human_pass"])
              for r in csv.DictReader(open(args.labels))}
    _, rows = load_run(args.results_dir, args.run)
    pairs, disagreements = [], []
    for row in rows:
        if row["case_id"] in labels and args.metric in row["scores"]:
            human = labels[row["case_id"]]
            scorer = int(row["scores"][args.metric]["success"])
            pairs.append((human, scorer))
            if human != scorer:
                disagreements.append((row["case_id"], human, scorer))
    kappa = cohens_kappa(pairs)
    print(f"metric={args.metric} labelled_cases={len(pairs)} "
          f"agreement={sum(a == b for a, b in pairs)}/{len(pairs)} "
          f"cohens_kappa={kappa:.3f}")
    print("interpretation:", "strong" if kappa >= 0.8 else
          "usable with slice checks" if kappa >= 0.6 else
          "do not gate on this scorer yet — fix rubric/labels first")
    for case_id, human, scorer in disagreements:
        print(f"  disagreement {case_id}: human={human} scorer={scorer}")
