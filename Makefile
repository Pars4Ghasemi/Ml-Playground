.PHONY: sync train serve test lint
sync:   ; uv sync
train:  ; PYTHONPATH=projects uv run python -m iris_detection.train
serve:  ; uv run uvicorn iris_detection.api.app:app --app-dir projects --reload
test:   ; uv run pytest -q
lint:   ; uv run ruff check --fix . && uv run ruff format .
