"""DeepEval harness as pytest tests — this is the CI gate.

Run:  deepeval test run tests/test_rag_eval.py
  or: pytest tests/test_rag_eval.py
Set EVAL_LIMIT=8 for a fast smoke subset in PR CI; full golden set nightly.
"""
import os
import sys
from pathlib import Path

import pytest
from deepeval import assert_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.dataset import load_golden, to_llm_test_case
from evals.metrics import deterministic_metrics
from healthcare_rag.agent import HealthcareRAGAgent
from healthcare_rag.config import load_settings
from healthcare_rag.telemetry import setup_telemetry
from healthcare_rag.trace_check import check_trace

SETTINGS = load_settings(os.getenv("EVAL_VARIANT", "champion"))
EXPORTER = setup_telemetry(SETTINGS.service_name, "none")
AGENT = HealthcareRAGAgent(SETTINGS, span_exporter=EXPORTER)
CASES, _ = load_golden(SETTINGS.golden_path,
                       limit=int(os.getenv("EVAL_LIMIT", "0")) or None)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case(case):
    EXPORTER.clear()
    answer = AGENT.answer(case["question"])
    report = check_trace(list(EXPORTER.spans), answer)
    test_case = to_llm_test_case(case, answer, report)
    assert_test(test_case, deterministic_metrics(), run_async=False)
