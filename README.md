# test

A tiny calculator package with unit tests, plus a ready-to-use ML/DL environment managed by [uv](https://docs.astral.sh/uv/).

## Setup

Requires `uv`. Python 3.12 is pinned in `.python-version`; uv downloads it if missing.

```sh
uv sync          # creates .venv and installs everything from uv.lock
```

## Stack

- **Data / numerics:** numpy, pandas, scipy
- **Classical ML:** scikit-learn
- **Deep learning:** torch, torchvision, torchaudio (Apple Silicon GPU via MPS)
- **NLP / models:** transformers, datasets
- **Visualization:** matplotlib, seaborn
- **Notebooks:** jupyter, ipykernel
- **Dev:** pytest, ruff

Add packages with `uv add <pkg>` (or `uv add --dev <pkg>`); never `pip install` into `.venv`.

## Running

```sh
uv run python -m unittest discover -s tests -v   # tests
uv run jupyter lab                               # notebooks
uv run ruff check .                              # lint
```

In VS Code, select `.venv/bin/python` as the interpreter / notebook kernel.

## Layout

```
src/calculator/   # package source
tests/            # unittest test suite
```
