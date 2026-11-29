PY ?= python

.PHONY: install lint test data cov check audit run

install:            ## Install runtime + dev dependencies and git hooks
	$(PY) -m pip install -r requirements-dev.txt
	pre-commit install --hook-type pre-commit --hook-type pre-push

lint:               ## Static checks
	$(PY) -m ruff check .

test:               ## Unit & integration tests (offline)
	$(PY) -m pytest -m "not data"

data:               ## Data-quality checks on app/data/seed_plants.csv
	$(PY) -m pytest -m data
	$(PY) scripts/check_plant_aliases.py

cov:                ## Tests with coverage report
	$(PY) -m pytest --cov --cov-report=term --cov-report=html

check: lint cov     ## Everything CI runs (except the audit)

audit:              ## Known-vulnerability scan of runtime dependencies
	$(PY) -m pip_audit -r requirements.txt

run:                ## Start the dev server
	$(PY) -m uvicorn app.main:app --reload
