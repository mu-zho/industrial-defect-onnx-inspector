.PHONY: setup ingest-colab validate benchmark triage drift figures api dashboard lint test

setup:
	uv sync --all-groups

ingest-colab:
	uv run python -m src.data.ingest_colab

validate:
	uv run python -m src.data.validate

benchmark:
	uv run python -m src.benchmarks.latency_profiler

triage:
	uv run python -m src.models.cost_triage

drift:
	uv run python -m src.monitoring.drift_audit

figures:
	uv run python -m src.reporting.build_figures

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	uv run streamlit run app/dashboard.py

lint:
	uv run ruff check .

test:
	uv run pytest -v
