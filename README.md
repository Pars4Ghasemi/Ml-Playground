# test

A simple Python project: a tiny calculator package with unit tests.

## Layout

```
src/calculator/   # package source
tests/            # unittest test suite
```

## Running the tests

Requires Python 3.9+. No third-party dependencies.

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Usage

```python
from calculator import add, divide

add(2, 3)      # 5
divide(10, 4)  # 2.5
```
