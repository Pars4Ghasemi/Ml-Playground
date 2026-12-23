"""The projects shown in the dashboard. Add an entry here to add a tab."""

from dataclasses import dataclass
from pathlib import Path

from iris_detection import ARTIFACT_DIR as IRIS_ARTIFACTS
from titanic import ARTIFACT_DIR as TITANIC_ARTIFACTS


@dataclass(frozen=True)
class Project:
    id: str
    title: str
    artifact_dir: Path


# Metadata shown in the UI (descriptions, labels) lives in hub/static/projects.js.
PROJECTS = [
    Project("iris_detection", "Iris", IRIS_ARTIFACTS),
    Project("titanic", "Titanic", TITANIC_ARTIFACTS),
]
DATA_FILES = ("metrics.json", "model.json")
