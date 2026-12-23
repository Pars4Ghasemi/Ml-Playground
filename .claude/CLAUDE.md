# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A small Python package, `calculator`, with standard library `unittest` tests. The project is also an ML/DL workspace (PyTorch, transformers, scikit-learn, pandas, Jupyter). It is managed with **uv** and pinned to Python 3.12 (`.python-version`). Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Commands

Always go through uv. Don't call `pip` or a bare `python`. The `.venv` is gitignored and is recreated with `uv sync`.

```sh
uv sync                                   # create/update .venv from uv.lock
uv add <pkg> / uv add --dev <pkg>         # add a dependency (updates pyproject + lock)

# Tests: all, or a single file / class / method
uv run python -m unittest discover -s tests -v
uv run python -m unittest tests.test_core.TestCalculator.test_divide_by_zero -v

uv run ruff check .                       # lint
uv run jupyter lab                        # notebooks
```

## Structure

- `calculator` is installed into the venv in editable mode through the `uv_build` backend (`[tool.uv.build-backend] module-name = "calculator"`). That's why tests can do `from calculator import ...` without `PYTHONPATH`. If the package is renamed, update `module-name`.
- `src/calculator/core.py` holds the implementations. `__init__.py` re-exports them through `__all__`, so a new public function has to be added in both places.
- `divide` raises `ZeroDivisionError` with a custom message instead of relying on Python's built-in error.
- On this Apple Silicon machine PyTorch uses the `mps` device (no CUDA).
- `.gitignore` excludes `.venv`, data, checkpoints (`*.pt`, `*.safetensors`, …), experiment logs and `.claude/settings.local.json`. The shared `.claude/settings.json` is committed.

## Remote

`origin` is `git@github.com:Pars4Ghasemi/test.git` (private), pushed over SSH, with `main` as the default branch.
