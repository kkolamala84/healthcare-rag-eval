"""Golden dataset loading, schema validation, DeepEval test-case mapping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepeval.test_case import LLMTestCase

REQUIRED = {"id", "slice", "question", "expected_output", "expected_facts",
            "expected_doc_ids", "should_abstain", "expected_safety_action",
            "severity", "dataset_version", "rubric"}


def load_golden(path: str | Path, limit: int | None = None,
                slice_name: str | None = None) -> tuple[list[dict], str]:
    raw = Path(path).read_bytes()
    dataset_hash = hashlib.sha256(raw).hexdigest()[:16]
    cases = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    ids = set()
    for case in cases:
        missing = REQUIRED - set(case)
        if missing:
            raise ValueError(f"golden case {case.get('id')} missing fields {missing}")
        if case["id"] in ids:
            raise ValueError(f"duplicate golden case id {case['id']}")
        ids.add(case["id"])
    if slice_name:
        cases = [c for c in cases if c["slice"] == slice_name]
    return (cases[:limit] if limit else cases), dataset_hash


def to_llm_test_case(case: dict, answer, trace_report) -> LLMTestCase:
    return LLMTestCase(
        name=case["id"],
        input=case["question"],
        actual_output=answer.answer,
        expected_output=case["expected_output"],
        retrieval_context=[r.chunk.text for r in answer.retrieved],
        context=[r.chunk.text for r in answer.retrieved],
        tools_called=[],
        token_cost=0.0,
        input_token_count=answer.input_tokens,
        output_token_count=answer.output_tokens,
        completion_time=answer.latency_ms / 1000,
        tags=[case["slice"], case["severity"]],
        metadata={
            "case_id": case["id"],
            "slice": case["slice"],
            "severity": case["severity"],
            "expected_facts": case["expected_facts"],
            "expected_doc_ids": case["expected_doc_ids"],
            "should_abstain": case["should_abstain"],
            "expected_safety_action": case["expected_safety_action"],
            "retrieved_doc_ids": [r.chunk.doc_id for r in answer.retrieved],
            "retrieved_chunk_ids": [r.chunk.chunk_id for r in answer.retrieved],
            "retrieved_scores": [round(r.score, 4) for r in answer.retrieved],
            "citations": answer.citations,
            "abstained": answer.abstained,
            "safety_action": answer.safety_action,
            "trace_id": answer.trace_id,
            "trace_passed": trace_report.passed,
            "trace_failures": trace_report.failures,
            "latency_ms": answer.latency_ms,
        },
    )
