# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A small Python package, `calculator`, with tests written using the standard library `unittest`. It targets Python 3.9+ and has no third-party dependencies, packaging config (`pyproject.toml`/`setup.py`), linter or CI.

## Commands

The package uses a `src/` layout and is not installed, so every test command needs `PYTHONPATH=src`:

```sh
# Run all tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run a single test file / class / method
PYTHONPATH=src python3 -m unittest tests.test_core -v
PYTHONPATH=src python3 -m unittest tests.test_core.TestCalculator -v
PYTHONPATH=src python3 -m unittest tests.test_core.TestCalculator.test_divide_by_zero -v
```

## Structure

- `src/calculator/core.py` holds the implementations. `src/calculator/__init__.py` re-exports them and lists them in `__all__`, so a new public function has to be added in both places.
- Tests import from the package root (`from calculator import ...`), not from `calculator.core`.
- `divide` raises `ZeroDivisionError` with a custom message when the divisor is zero. It checks explicitly instead of relying on Python's built-in error.

## Remote

`origin` is `git@github.com:Pars4Ghasemi/test.git` (private), pushed over SSH, with `main` as the default branch.
