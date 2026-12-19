PYTHON ?= python3
export PYTHONPATH := src:.
Q ?= What does the A1C test reflect?

.PHONY: setup pdfs ingest ask eval ab calibrate test deepeval-test allure allure-ab
setup:
	$(PYTHON) -m venv .venv && .venv/bin/pip install -r requirements.txt
pdfs:
	$(PYTHON) -m healthcare_rag.pdf_gen
ingest:
	$(PYTHON) -m healthcare_rag.ingest
ask:
	$(PYTHON) -m healthcare_rag.agent "$(Q)"
eval:
	$(PYTHON) -m evals.run_eval --variant champion
ab:
	$(PYTHON) -m evals.run_eval --variant champion
	$(PYTHON) -m evals.run_eval --variant challenger
	$(PYTHON) -m evals.compare --out results/ab-comparison.md
calibrate:
	$(PYTHON) -m evals.calibrate
test:
	$(PYTHON) -m pytest tests/test_unit.py tests/test_allure_report.py -q
	EVAL_LIMIT=8 $(PYTHON) -m pytest tests/test_rag_eval.py -q
deepeval-test:
	deepeval test run tests/test_rag_eval.py
# Allure HTML report from stored run record(s). Needs Node >= 22
# (Allure 3 fetched via npx if no allure CLI on PATH). Output is gitignored.
allure:
	$(PYTHON) -m evals.allure_report --run latest:champion --clean --html
allure-ab:
	$(PYTHON) -m evals.allure_report --run latest:champion --run latest:challenger --clean --html
