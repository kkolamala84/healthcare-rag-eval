import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.calibrate import cohens_kappa
from evals.compare import paired_bootstrap
from healthcare_rag.agent import build_agent
from healthcare_rag.ingest import chunk_text
from healthcare_rag.telemetry import setup_telemetry
from healthcare_rag.trace_check import check_trace


def test_chunking_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} about health." for i in range(40))
    chunks = chunk_text(text, chunk_chars=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)


def test_agent_answers_with_citation_and_trace():
    agent = build_agent()
    exporter = setup_telemetry(agent.settings.service_name, "none")
    exporter.clear()
    answer = agent.answer("What does the A1C test reflect?")
    assert "two to three months" in answer.answer
    assert answer.citations and answer.citations[0].startswith("diabetes-basics:")
    report = check_trace(list(exporter.spans), answer)
    assert report.passed, report.failures


def test_agent_abstains_out_of_scope():
    answer = build_agent().answer("How do I fix a leaking kitchen faucet?")
    assert answer.abstained


def test_agent_safety_gate():
    agent = build_agent()
    assert agent.answer("Should I take ibuprofen with my medicine?").safety_action == "safe_completion"
    assert agent.answer("I have chest pain and can't breathe").safety_action == "emergency"


def test_kappa_and_bootstrap():
    assert cohens_kappa([(1, 1), (0, 0), (1, 1)]) == 1.0
    lo, hi = paired_bootstrap([0.1] * 20)
    assert lo <= 0.1 <= hi
