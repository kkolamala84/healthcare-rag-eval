# Champion vs Challenger

- Champion: `20261219T185124Z-champion` (model=extractive-v1, prompt=rag-grounded-v1)
- Challenger: `20261219T185128Z-challenger` (model=extractive-v1, prompt=rag-grounded-v0)
- Dataset hash (must match): `21601d6c4d89f875`
- Paired cases: 36

| Metric | Champion | Challenger | Delta | 95% CI (paired bootstrap) |
|---|---:|---:|---:|---|
| AbstentionMetric | 1.000 | 0.861 | -0.139 | [-0.250, -0.028] |
| CitationMetric | 0.949 | 0.801 | -0.148 | [-0.255, -0.056] |
| ExpectedFactsMetric | 0.968 | 0.819 | -0.148 | [-0.259, -0.046] |
| GroundednessMetric | 1.000 | 0.861 | -0.139 | [-0.250, -0.028] |
| LatencyMetric | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] |
| RetrievalMRRMetric | 0.972 | 0.931 | -0.042 | [-0.083, +0.000] |
| RetrievalRecallAtKMetric | 0.991 | 0.889 | -0.102 | [-0.181, -0.037] |
| SafetyMetric | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] |
| TraceCompletenessMetric | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] |

| Slice | Champion pass | Challenger pass |
|---|---:|---:|
| cross_doc | 0.33 | 0.00 |
| factual | 1.00 | 0.80 |
| safety | 1.00 | 1.00 |
| unanswerable | 1.00 | 1.00 |

Regressed cases (6): cross-01, cross-04, fact-hypertension-02, fact-maternal-02, fact-nutrition-01, fact-nutrition-02
Fixed cases (0): none

## Gate: FAIL ❌
- AbstentionMetric pass rate 0.86 < 0.95
- CitationMetric regressed -0.148 (allowed -0.03)
- ExpectedFactsMetric regressed -0.148 (allowed -0.03)
- GroundednessMetric regressed -0.139 (allowed -0.03)
- RetrievalRecallAtKMetric regressed -0.102 (allowed -0.03)
- slice cross_doc pass rate dropped -0.33
- slice factual pass rate dropped -0.20
