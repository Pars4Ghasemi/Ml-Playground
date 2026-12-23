# Titanic survival classifier + FastAPI dashboard

Binary classification (survived / died) on the Titanic passenger table, loaded from the Hugging Face Hub (`phihung/titanic`, 891 labelled rows; `datasets.load_dataset`, cached locally after the first download).

```bash
make train-titanic && make serve    # shared dashboard, http://127.0.0.1:8000/#/titanic
make test
```

## Layout

| Path | Purpose |
|---|---|
| `data.py` | Hub loading, row-wise feature engineering (`FamilySize`), stratified split |
| `train.py` | Pipelines, 5-fold CV, selection, one test evaluation, artifact export |
| `api/` | FastAPI router (`/api/titanic/metrics`, `/api/titanic/predict`) and pydantic schemas, mounted by the hub |
| `export.py` | Writes `artifacts/model.json` (all 300 trees, float32 thresholds) for in-browser inference |
| `notebooks/titanic_training.ipynb` | Thin exploration notebook |
| `artifacts/` | `model.joblib` + `metrics.json` (committed, small; retrain after upgrading scikit-learn) |

## Method

- **Features:** `Age, Fare, SibSp, Parch, FamilySize` (numeric); `Pclass, Sex, Embarked` (categorical). Dropped: `Name, Ticket, Cabin` (77% missing), `PassengerId`. I did not extract a title from `Name`, which usually adds a few accuracy points, to keep the prediction form simple.
- **No leakage:** the stratified 80/20 split (712/179) happens first. Median/most-frequent imputation, scaling and one-hot encoding sit inside the sklearn `Pipeline`, so they are fit on training folds only.
- **Selection:** majority baseline vs logistic regression vs random forest vs histogram gradient boosting, by mean 5-fold CV **ROC AUC** on the train split. Classes are 62/38, so accuracy alone flatters the majority class. The test split is scored once.

## Results (seed 42)

| Model | CV acc | CV ROC AUC |
|---|---|---|
| Majority baseline | 0.617 | 0.500 |
| Logistic regression | 0.802 | 0.853 |
| Random forest (selected) | 0.822 | 0.878 |
| Hist. gradient boosting | 0.816 | 0.878 |

Test (179 passengers): accuracy **0.810**, ROC AUC **0.839**, F1 0.726 (baseline accuracy 0.615). Confusion matrix `[[100, 10], [24, 45]]`: the model misses survivors more often than it invents them. `Sex` dominates permutation importance (about 0.22 AUC drop), well ahead of `Fare` and `Pclass`.

Caveats: random forest and gradient boosting tie on CV AUC (random forest won by a rounding-level margin), and with 179 test rows one passenger moves accuracy by 0.6 points, so differences of a point or two are noise. Permutation importance is computed on the test split and is a descriptive diagnostic, not part of selection.

## Not verified

- The dashboard was exercised over HTTP and its JS syntax-checked, but not rendered in a browser.
- `load_dataset` pulls the latest revision of the Hub dataset; the repo does not pin a revision, and an upstream change would alter the data. `load_raw` asserts 891 rows and 0/1 labels as a guard.
