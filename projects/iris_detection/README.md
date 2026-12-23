# Iris classifier + FastAPI dashboard

A small end-to-end example: train a classifier on the Iris dataset (package + notebook), export the model and its metrics, and show it in the shared dashboard (`projects/hub`) and serve a prediction API with FastAPI.

## Contents

| Path | Purpose |
|---|---|
| `data.py` | Load data (shape/NaN asserts) and stratified split |
| `train.py` | Candidates, CV, selection, single test evaluation, artifact export (`python -m iris_detection.train`) |
| `api/app.py`, `api/schemas.py` | FastAPI router and pydantic models (mounted by the hub) |
| `export.py` | Writes `artifacts/model.json` (scaler + softmax weights) for in-browser inference |
| `notebooks/iris_training.ipynb` | Thin notebook: explore, call the package, plot |
| `artifacts/` | `model.joblib` + `metrics.json` (generated; committed because tiny) |
| `../../tests/iris_detection/` | Split/baseline tests and API tests |

## How to run (from the repo root)

```bash
make sync && make train && make serve     # http://127.0.0.1:8000
make test
```

## Notebook pipeline

1. **Load** the 150-sample, 4-feature, 3-class Iris data (`sklearn.datasets.load_iris`), assert shapes and no NaNs. All of `random`, `numpy` are seeded (`SEED=42`); package versions are printed and stored in `metrics.json`.
2. **Split first**: stratified 80/20 train/test (120/30) before any fitting, so no preprocessing sees test data.
3. **Compare** on the training set only, with 5-fold stratified CV:
   - majority-class baseline (about 33%, the floor any model must beat)
   - `StandardScaler` + `LogisticRegression`
   - `RandomForestClassifier` (200 trees)

   The best non-baseline model by mean CV accuracy is selected. Test data plays no part in selection.
4. **Evaluate once** on the held-out test set: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix. Probabilities are asserted finite with shape `(n, 3)`.
5. **Export** `model.joblib` and `metrics.json`.

### Results (seed 42)

| Model | CV accuracy (train) |
|---|---|
| Majority baseline | 0.333 |
| Logistic regression (selected) | 0.958 ± 0.026 |
| Random forest | 0.950 ± 0.031 |

Test accuracy is **0.933** (28/30), macro-F1 0.933. The only errors are one versicolor predicted as virginica and one virginica predicted as versicolor, as expected, since those two classes overlap.

Caveats: the test set is 30 samples, so one sample moves accuracy by 3.3 points. The CV difference between the two models (0.8 points, within one std) is not significant; logistic regression was picked by a tiny margin. Do not read the test score as precise.

## Dashboard / API

- Dashboard tab: test KPIs vs. baseline, CV comparison, feature importance, confusion matrix, per-class table, petal scatter with a live marker, and an in-browser prediction panel (`hub/static/iris.js`).
- `GET /api/iris_detection/metrics` — contents of `metrics.json`.
- `POST /api/iris_detection/predict` — body `{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}` (cm, each in (0, 20]); returns the predicted class and class probabilities. Invalid input returns 422.
- If the artifacts are missing, the API returns 503 asking you to run `make train`.

## Design notes

- Artifacts are committed because they are tiny (2 KB model) and the dashboard then works straight after checkout. They are pinned to the sklearn version in `metrics.json`; retrain after upgrading sklearn.
- Everything runs on CPU. Iris is far too small to need `mps`/CUDA.
- Dependencies added: `fastapi`, `uvicorn[standard]` (runtime); `httpx` (dev, required by FastAPI's `TestClient`).

## Not verified

- The dashboard's JavaScript was syntax-checked with `node --check` and its endpoints were exercised over HTTP, but it was not rendered in a browser.
- Joblib files must only be loaded from trusted sources, since unpickling can execute code.
