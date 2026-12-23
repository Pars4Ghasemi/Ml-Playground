"""Hub: one dashboard (FastAPI app or static site) for every project in this repo."""

from pathlib import Path

STATIC_DIR = Path(__file__).parent / "static"
SITE_DIR = Path(__file__).parents[2] / "site"
