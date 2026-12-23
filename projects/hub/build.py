"""Build the static site (GitHub Pages) into ./site:  make site"""

import shutil
import sys

from . import SITE_DIR, STATIC_DIR
from .registry import DATA_FILES, PROJECTS


def build() -> None:
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    shutil.copytree(STATIC_DIR, SITE_DIR)
    for p in PROJECTS:
        out = SITE_DIR / "data" / p.id
        out.mkdir(parents=True)
        for name in DATA_FILES:
            src = p.artifact_dir / name
            if not src.exists():
                sys.exit(f"missing {src}: train the models first (make train train-titanic)")
            shutil.copy(src, out / name)
    (SITE_DIR / ".nojekyll").touch()
    print(f"built {SITE_DIR}")


if __name__ == "__main__":
    build()
