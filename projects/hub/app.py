"""FastAPI hub: serves the dashboard, its data files, and each project's JSON API.

Run from the repo root:  make serve   (http://127.0.0.1:8000)
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from iris_detection.api.app import router as iris_router
from titanic.api.app import router as titanic_router

from . import STATIC_DIR
from .registry import DATA_FILES, PROJECTS

app = FastAPI(title="Mini ML/DL projects")
app.include_router(iris_router, prefix="/api/iris_detection", tags=["iris"])
app.include_router(titanic_router, prefix="/api/titanic", tags=["titanic"])

_DIRS = {p.id: p.artifact_dir for p in PROJECTS}


@app.get("/data/{project}/{name}")
def data_file(project: str, name: str) -> FileResponse:
    """Same URLs as the static site, so the front end is identical in both deployments."""
    if project not in _DIRS or name not in DATA_FILES or not (_DIRS[project] / name).exists():
        raise HTTPException(404)
    return FileResponse(_DIRS[project] / name, media_type="application/json")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
