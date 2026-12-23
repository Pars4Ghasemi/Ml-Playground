# mini-ml-dl-projects

A collection of small, self-contained ML/DL projects that share one [uv](https://docs.astral.sh/uv/) environment (Python 3.12).

## Projects

| Project | What it is |
|---|---|
| [`projects/iris_detection`](projects/iris_detection/README.md) | Iris species classifier: tested training pipeline, notebook, FastAPI dashboard + prediction API |
| [`projects/titanic`](projects/titanic/README.md) | Titanic survival classifier on a Hugging Face dataset: pipelines with imputation, CV, dashboard on port 8001 |

## Quickstart

```sh
make sync     # uv sync
make train    # train Iris model, write artifacts
make serve    # Iris dashboard at http://127.0.0.1:8000
make train-titanic && make serve-titanic   # Titanic dashboard at http://127.0.0.1:8001
make test     # pytest
make lint     # ruff check --fix + format
```

## Layout

```
projects/<name>/     # one folder per project (importable package: code, notebooks/, artifacts/)
tests/<name>/        # tests mirror the project folders
pyproject.toml       # single shared dependency set; pytest uses pythonpath=projects
.claude/             # Claude Code guidance and shared settings
```

## Stack

numpy, pandas, scipy, scikit-learn, torch/torchvision/torchaudio (Apple `mps` locally), transformers, datasets, matplotlib, seaborn, jupyter, FastAPI + uvicorn. Dev: pytest, ruff, httpx.

Add dependencies with `uv add <pkg>` (`--dev` for tooling); never `pip install`.

## Adding a project

Create `projects/<name>/` with an `__init__.py`, put tests in `tests/<name>/`, and add a row to the table above.
