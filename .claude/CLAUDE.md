# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Overview

`mini-ml-dl-projects`: a collection of small, self-contained ML/DL projects sharing one uv environment (Python 3.12, `.python-version`). Dependencies live in the root `pyproject.toml` and `uv.lock`. Projects: `projects/iris_detection` and `projects/titanic` (Hugging Face `phihung/titanic`), each with a training pipeline, notebook and FastAPI dashboard.

## Commands

Always go through uv (or `make`, which wraps it). Never `pip` or a bare `python`. `.venv` is gitignored.

```sh
make sync     # uv sync
make train    # PYTHONPATH=projects uv run python -m iris_detection.train
make train-all / make serve   # serve = uvicorn hub.app:app --app-dir projects --reload (port 8000)
make site     # build static Pages site into ./site (gitignored)
make train-titanic            # Titanic
make test     # uv run pytest -q   (single test: uv run pytest tests/iris_detection/test_api.py::test_predict -q)
make lint     # ruff check --fix . && ruff format .
uv add <pkg> / uv add --dev <pkg>
```

## Structure and conventions

- `projects/<name>/` is one importable package per project (code, `notebooks/`, `artifacts/`). The root is not a package (`[tool.uv] package = false`); `pythonpath = ["projects"]` in pytest config and `PYTHONPATH=projects` / `--app-dir projects` elsewhere make `import iris_detection` work. No `src/` layout.
- Tests mirror projects: `tests/<name>/`. Keep logic in the package (testable); notebooks stay thin and only call it.
- A new project needs `projects/<name>/__init__.py`, tests in `tests/<name>/`, its own README, and a row in the root README table.
- Iris: split happens before fitting, model selection uses CV on train only, the test set is evaluated once. Artifacts (`model.joblib`, `metrics.json`) are committed because tiny; retrain with `make train` after upgrading scikit-learn. Loading joblib files is only safe from trusted sources.
- Titanic: imputation/encoding live inside the sklearn `Pipeline` (fit on training folds only); selection by CV ROC AUC; the HF dataset is not revision-pinned. Pytest runs with `--import-mode=importlib` because test basenames repeat across projects.
- One dashboard (`projects/hub`): static front end (no CDN, no build step) shared by the FastAPI hub and the GitHub Pages site (`.github/workflows/pages.yml`, deploys `main`). Each project exposes a router mounted at `/api/<project>/` and an `export.py` that writes `artifacts/model.json`; the browser runs inference from that file (`hub/static/inference.js`). Any change to a model, its features or its export must keep `tests/hub` parity tests green (needs node). `make train-*` regenerates all artifacts; commit them.
- Charts follow the dataviz rules: fixed categorical order (blue, orange, aqua), one-hue sequential, thin marks, tooltips, table toggle, dark mode.
- Ruff is configured in `pyproject.toml` (line length 100, notebooks excluded).
- Local GPU is Apple Silicon `mps`; select device cuda → mps → cpu, never hardcode `"cuda"`. The sklearn projects run on CPU.
- `.gitignore` excludes `.venv`, data, checkpoints (`*.pt`, `*.safetensors`, ...), experiment logs and `.claude/settings.local.json`; `.claude/settings.json` is committed.

## Remote

`origin` is `git@github.com:Pars4Ghasemi/mini-ml-dl-projects.git`, SSH, default branch `main`. Work on feature branches and open PRs; do not push to `main` directly.
