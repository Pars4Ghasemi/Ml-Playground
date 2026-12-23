"""FastAPI dashboard for the Iris model trained in iris_training.ipynb.

Run from this folder:  uv run uvicorn app:app --reload
"""

import json
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
MODEL_PATH, METRICS_PATH = HERE / "model.joblib", HERE / "metrics.json"

app = FastAPI(title="Iris model dashboard")


def _load() -> tuple[dict, dict]:
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        raise HTTPException(503, "Artifacts missing: run iris_training.ipynb first.")
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


class Measurements(BaseModel):
    sepal_length: float = Field(gt=0, le=20, description="cm")
    sepal_width: float = Field(gt=0, le=20, description="cm")
    petal_length: float = Field(gt=0, le=20, description="cm")
    petal_width: float = Field(gt=0, le=20, description="cm")


@app.get("/api/metrics")
def metrics() -> dict:
    return _load()[1]


@app.post("/api/predict")
def predict(m: Measurements) -> dict:
    import pandas as pd

    bundle, _ = _load()
    row = pd.DataFrame(
        [[m.sepal_length, m.sepal_width, m.petal_length, m.petal_width]],
        columns=list(bundle["model"].feature_names_in_),
    )
    proba = bundle["model"].predict_proba(row)[0]
    classes = bundle["class_names"]
    best = int(proba.argmax())
    return {
        "prediction": classes[best],
        "probabilities": {c: float(p) for c, p in zip(classes, proba)},
    }


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return PAGE


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Iris model dashboard</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--fg:#1c1c1a;--mut:#6b6b66;--line:#e2e2dc;
--c0:#2a7fbf;--c1:#d9822b;--c2:#3a9d6b}
@media(prefers-color-scheme:dark){:root{--bg:#16161a;--card:#1f1f25;--fg:#eee;--mut:#9a9aa5;--line:#33333c;
--c0:#5aa9e6;--c1:#f0a04b;--c2:#5cc98f}}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1000px;margin:0 auto;padding:24px;display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
h1{grid-column:1/-1;margin:0;font-size:22px}h2{margin:0 0 10px;font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.wide{grid-column:1/-1}.kpis{display:flex;gap:24px;flex-wrap:wrap}
.kpi b{display:block;font-size:26px}.kpi span{color:var(--mut);font-size:12px}
table{border-collapse:collapse;width:100%}td,th{padding:5px 8px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
.bar{height:10px;border-radius:5px;background:var(--c0)}.row{display:grid;grid-template-columns:110px 1fr 48px;gap:8px;align-items:center;margin:6px 0}
form{display:grid;grid-template-columns:1fr 1fr;gap:8px}label{display:grid;gap:2px;color:var(--mut);font-size:12px}
input{padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
button{grid-column:1/-1;padding:8px;border:0;border-radius:6px;background:var(--c0);color:#fff;font-weight:600;cursor:pointer}
.cm td{text-align:center}.err{color:#c0392b}
</style></head><body><main>
<h1>Iris model dashboard <small id="model" style="color:var(--mut);font-weight:400"></small></h1>
<section class="card wide"><h2>Test-set performance</h2><div class="kpis" id="kpis"></div></section>
<section class="card"><h2>Cross-validation accuracy (train only)</h2><div id="cv"></div></section>
<section class="card"><h2>Feature importance</h2><div id="fi"></div></section>
<section class="card"><h2>Confusion matrix (test)</h2><div id="cm"></div></section>
<section class="card"><h2>Per-class metrics (test)</h2><div id="pc"></div></section>
<section class="card"><h2>Petal length vs width</h2><svg id="sc" viewBox="0 0 340 240" width="100%"></svg><div id="lg"></div></section>
<section class="card"><h2>Try a prediction</h2><form id="f">
<label>Sepal length<input name="sepal_length" type="number" step="0.1" value="5.1" required></label>
<label>Sepal width<input name="sepal_width" type="number" step="0.1" value="3.5" required></label>
<label>Petal length<input name="petal_length" type="number" step="0.1" value="1.4" required></label>
<label>Petal width<input name="petal_width" type="number" step="0.1" value="0.2" required></label>
<button>Predict</button></form><div id="out" style="margin-top:12px"></div></section>
<script>
const $=id=>document.getElementById(id),pct=v=>(v*100).toFixed(1)+'%',col=i=>`var(--c${i})`;
const bars=(el,o)=>{$(el).innerHTML=Object.entries(o).map(([k,v])=>`<div class="row"><span>${k}</span><div><div class="bar" style="width:${v.w*100}%"></div></div><span>${v.t}</span></div>`).join('')};
fetch('/api/metrics').then(r=>{if(!r.ok)throw new Error('Run the notebook first to create model artifacts.');return r.json()}).then(m=>{
$('model').textContent=m.model;
$('kpis').innerHTML=[['Accuracy',pct(m.test.accuracy)],['Macro F1',pct(m.test.macro_f1)],['Baseline accuracy',pct(m.test.baseline_accuracy)],['Train / test',m.n_train+' / '+m.n_test]].map(([k,v])=>`<div class="kpi"><b>${v}</b><span>${k}</span></div>`).join('');
bars('cv',Object.fromEntries(Object.entries(m.cv).map(([k,v])=>[k,{w:v.mean,t:pct(v.mean)}])));
bars('fi',Object.fromEntries(Object.entries(m.feature_importance).map(([k,v])=>[k,{w:v,t:pct(v)}])));
const C=m.class_names;
$('cm').innerHTML='<table class="cm"><tr><th>true \\\\ pred</th>'+C.map(c=>`<th>${c}</th>`).join('')+'</tr>'+m.confusion_matrix.map((r,i)=>`<tr><th>${C[i]}</th>`+r.map((v,j)=>`<td style="background:color-mix(in srgb,var(--c${i==j?2:1}) ${v?35:0}%,transparent)">${v}</td>`).join('')+'</tr>').join('')+'</table>';
$('pc').innerHTML='<table><tr><th></th><th>precision</th><th>recall</th><th>F1</th><th>n</th></tr>'+C.map(c=>{const p=m.per_class[c];return `<tr><td>${c}</td><td>${p.precision.toFixed(2)}</td><td>${p.recall.toFixed(2)}</td><td>${p['f1-score'].toFixed(2)}</td><td>${p.support}</td></tr>`}).join('')+'</table>';
const P=m.points,xs=P.map(p=>p.x),ys=P.map(p=>p.y),x0=Math.min(...xs)-.2,x1=Math.max(...xs)+.2,y0=Math.min(...ys)-.1,y1=Math.max(...ys)+.1;
$('sc').innerHTML=P.map(p=>{const i=C.indexOf(p.label),x=30+(p.x-x0)/(x1-x0)*300,y=210-(p.y-y0)/(y1-y0)*200;
return p.split=='test'?`<circle cx="${x}" cy="${y}" r="5" fill="none" stroke="${col(i)}" stroke-width="2"/>`:`<circle cx="${x}" cy="${y}" r="3.5" fill="${col(i)}" opacity=".7"/>`}).join('')+'<text x="170" y="236" text-anchor="middle" font-size="10" fill="gray">petal length (cm)</text><text x="8" y="110" font-size="10" fill="gray" transform="rotate(-90 8 110)">petal width</text>';
$('lg').innerHTML=C.map((c,i)=>`<span style="margin-right:12px"><span style="color:${col(i)}">●</span> ${c}</span>`).join('')+'<span style="color:var(--mut)">(ring = test point)</span>';
}).catch(e=>{document.querySelector('main').insertAdjacentHTML('beforeend',`<p class="err">${e.message}</p>`)});
$('f').onsubmit=async e=>{e.preventDefault();const b=Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,+v]));
const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
if(!r.ok){$('out').innerHTML='<span class="err">Invalid input or model not ready.</span>';return}
const d=await r.json();const C=Object.keys(d.probabilities);
$('out').innerHTML=`<b>${d.prediction}</b>`+C.map((c,i)=>`<div class="row"><span>${c}</span><div><div class="bar" style="width:${d.probabilities[c]*100}%;background:${col(i)}"></div></div><span>${pct(d.probabilities[c])}</span></div>`).join('')};
</script></main></body></html>"""
