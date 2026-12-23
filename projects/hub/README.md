# Hub: one dashboard for every project

| Path | Purpose |
|---|---|
| `static/` | The front end (no build step, no CDN): `index.html`, `style.css`, `app.js` (tabs, theme, routing), `iris.js` / `titanic.js` (project views), `charts.js` (SVG/HTML chart helpers), `inference.js` (model evaluation) |
| `app.py` | FastAPI app: serves `static/`, `/data/<project>/{metrics,model}.json`, and each project's router under `/api/<project>/` |
| `build.py` | Copies `static/` plus each project's `metrics.json` and `model.json` into `site/` (stdlib only; used by CI) |
| `registry.py` | Projects shown in the dashboard |

## Design

- **Browser inference.** `export.py` in each project writes the fitted model as JSON (Iris: scaler + softmax coefficients; Titanic: all 300 trees, thresholds floored to float32). `inference.js` evaluates it, so GitHub Pages (static only) can offer live predictions. `tests/hub/test_hub.py` runs the JS under Node against scikit-learn on every dataset row: Iris matches to 1e-9, Titanic to 1e-4 (leaf probabilities are rounded to 5 decimals).
- **Same URLs everywhere.** The front end fetches relative `data/<project>/*.json`; FastAPI and the Pages site both serve those paths.
- **Hash routing** (`#/titanic`) works on a sub-path like `/<repo>/`.
- **Charts.** One categorical colour per entity (blue / orange / aqua), single-hue sequential ramp for the confusion matrices, thin bars, hover tooltips, a Table toggle on each chart, light / dark / auto theme, keyboard focus on every data mark.

## Limits

- Loading a model.json means trusting the repo that produced it (it is data, not code, unlike joblib).
- Titanic's export supports only RandomForest pipelines and Iris' only logistic regression; `export_model` raises on anything else so a selection change cannot ship a wrong browser model silently.
- Layout was checked in headless Chrome (desktop light/dark); real mobile devices and Safari/Firefox were not tested.
