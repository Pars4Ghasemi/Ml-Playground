.PHONY: sync train serve test lint train-titanic serve-titanic
sync:   ; uv sync
train:  ; PYTHONPATH=projects uv run python -m iris_detection.train
serve:  ; uv run uvicorn iris_detection.api.app:app --app-dir projects --reload
test:   ; uv run pytest -q
lint:   ; uv run ruff check --fix . && uv run ruff format .
train-titanic: ; PYTHONPATH=projects uv run python -m titanic.train
serve-titanic: ; uv run uvicorn titanic.api.app:app --app-dir projects --port 8001 --reload
