# mini-ml-dl-projects

A collection of small, self-contained ML/DL projects that share one [uv](https://docs.astral.sh/uv/) environment (Python 3.12).

## Dashboard

One dashboard with a tab per project: KPIs vs. a baseline, model comparison, confusion matrix, feature importance, project-specific charts and a **live prediction panel**. The models are exported to JSON (`artifacts/model.json`) and run in the browser, so the same front end works from the FastAPI hub and from static hosting.

- **Live:** deployed to GitHub Pages on every push to `main` (`.github/workflows/pages.yml`). The URL is shown in the repo's *Settings → Pages* and in the Actions run.
- **Local:** `make serve` → http://127.0.0.1:8000 (also exposes `/api/<project>/metrics` and `/api/<project>/predict`; see `/docs`).

## Projects

| Project | What it is |
|---|---|
| [`projects/iris_detection`](projects/iris_detection/README.md) | Iris species classifier on the scikit-learn dataset |
| [`projects/titanic`](projects/titanic/README.md) | Titanic survival classifier on a Hugging Face dataset |
| [`projects/hub`](projects/hub/README.md) | The dashboard (static front end, FastAPI app, Pages build) |

## Quickstart

```sh
make sync        # uv sync
make train-all   # train both models, write artifacts (metrics.json, model.joblib, model.json)
make serve       # dashboard at http://127.0.0.1:8000
make site        # build the static site into ./site (what Pages deploys)
make test        # pytest (includes browser-vs-sklearn inference parity, needs node)
make lint        # ruff check --fix + format
```

## Layout

```
projects/<name>/     # one folder per project (importable package: code, notebooks/, artifacts/)
projects/hub/        # dashboard shared by all projects
.github/workflows/   # Pages deployment
tests/<name>/        # tests mirror the project folders
pyproject.toml       # single shared dependency set; pytest uses pythonpath=projects
.claude/             # Claude Code guidance and shared settings
```

## Stack

numpy, pandas, scipy, scikit-learn, torch/torchvision/torchaudio (Apple `mps` locally), transformers, datasets, matplotlib, seaborn, jupyter, FastAPI + uvicorn. Dev: pytest, ruff, httpx.

Add dependencies with `uv add <pkg>` (`--dev` for tooling); never `pip install`.

## Adding a project

Create `projects/<name>/` with an `__init__.py`, a JSON router in `api/app.py`, an `export.py` writing `artifacts/model.json`, tests in `tests/<name>/`, a view module in `hub/static/<name>.js`, and one entry each in `hub/registry.py` and `hub/static/app.js`.
