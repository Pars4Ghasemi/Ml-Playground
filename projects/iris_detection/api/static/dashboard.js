const $=id=>document.getElementById(id),pct=v=>(v*100).toFixed(1)+'%',col=i=>`var(--c${i})`;
const bars=(el,o)=>{$(el).innerHTML=Object.entries(o).map(([k,v])=>`<div class="row"><span>${k}</span><div><div class="bar" style="width:${v.w*100}%"></div></div><span>${v.t}</span></div>`).join('')};
fetch('/api/metrics').then(r=>{if(!r.ok)throw new Error('Run the notebook first to create model artifacts.');return r.json()}).then(m=>{
$('model').textContent=m.model;
$('kpis').innerHTML=[['Accuracy',pct(m.test.accuracy)],['Macro F1',pct(m.test.macro_f1)],['Baseline accuracy',pct(m.test.baseline_accuracy)],['Train / test',m.n_train+' / '+m.n_test]].map(([k,v])=>`<div class="kpi"><b>${v}</b><span>${k}</span></div>`).join('');
bars('cv',Object.fromEntries(Object.entries(m.cv).map(([k,v])=>[k,{w:v.mean,t:pct(v.mean)}])));
bars('fi',Object.fromEntries(Object.entries(m.feature_importance).map(([k,v])=>[k,{w:v,t:pct(v)}])));
const C=m.class_names;
$('cm').innerHTML='<table class="cm"><tr><th>true \\ pred</th>'+C.map(c=>`<th>${c}</th>`).join('')+'</tr>'+m.confusion_matrix.map((r,i)=>`<tr><th>${C[i]}</th>`+r.map((v,j)=>`<td style="background:color-mix(in srgb,var(--c${i==j?2:1}) ${v?35:0}%,transparent)">${v}</td>`).join('')+'</tr>').join('')+'</table>';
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
