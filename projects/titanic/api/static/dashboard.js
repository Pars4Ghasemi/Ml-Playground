const $ = (id) => document.getElementById(id), pct = (v) => (v * 100).toFixed(1) + '%';
const bars = (el, o, max) => {
  const m = max ?? Math.max(...Object.values(o).map((v) => v.w), 1e-9);
  $(el).innerHTML = Object.entries(o).map(([k, v]) =>
    `<div class="row"><span>${k}</span><div><div class="bar" style="width:${Math.max(v.w, 0) / m * 100}%"></div></div><span>${v.t}</span></div>`).join('');
};
fetch('/api/metrics').then((r) => { if (!r.ok) throw new Error('Run `make train-titanic` first to create model artifacts.'); return r.json(); }).then((m) => {
  $('model').textContent = m.model;
  $('kpis').innerHTML = [['Accuracy', pct(m.test.accuracy)], ['ROC AUC', m.test.roc_auc.toFixed(3)], ['F1', pct(m.test.f1)],
    ['Baseline accuracy', pct(m.test.baseline_accuracy)], ['Train / test', m.n_train + ' / ' + m.n_test]]
    .map(([k, v]) => `<div class="kpi"><b>${v}</b><span>${k}</span></div>`).join('');
  bars('cv', Object.fromEntries(Object.entries(m.cv).map(([k, v]) => [k, { w: v.roc_auc, t: v.roc_auc.toFixed(3) }])), 1);
  bars('fi', Object.fromEntries(Object.entries(m.feature_importance).map(([k, v]) => [k, { w: v, t: v.toFixed(3) }])));
  const L = ['died', 'survived'];
  $('cm').innerHTML = '<table class="cm"><tr><th>true \\ pred</th>' + L.map((c) => `<th>${c}</th>`).join('') + '</tr>' +
    m.confusion_matrix.map((r, i) => `<tr><th>${L[i]}</th>` + r.map((v, j) =>
      `<td style="background:color-mix(in srgb,var(--c${i == j ? 2 : 1}) 35%,transparent)">${v}</td>`).join('') + '</tr>').join('') + '</table>';
  const pts = m.roc.fpr.map((x, i) => `${20 + x * 220},${220 - m.roc.tpr[i] * 200}`).join(' ');
  $('roc').innerHTML = `<line x1="20" y1="220" x2="240" y2="20" stroke="gray" stroke-dasharray="4"/><polyline points="${pts}" fill="none" stroke="var(--c0)" stroke-width="2"/>` +
    '<text x="130" y="236" text-anchor="middle" font-size="10" fill="gray">false positive rate</text><text x="6" y="120" font-size="10" fill="gray" transform="rotate(-90 6 120)">true positive rate</text>';
  const surv = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, { w: v, t: pct(v) }]));
  bars('sex', surv(m.survival_by_sex), 1); bars('cls', surv(m.survival_by_class), 1);
}).catch((e) => document.querySelector('main').insertAdjacentHTML('beforeend', `<p class="err">${e.message}</p>`));
$('f').onsubmit = async (e) => {
  e.preventDefault();
  const b = Object.fromEntries([...new FormData(e.target)].map(([k, v]) => [k, ['sex', 'embarked'].includes(k) ? v : +v]));
  const r = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });
  if (!r.ok) { $('out').innerHTML = '<span class="err">Invalid input or model not ready.</span>'; return; }
  const d = await r.json();
  $('out').innerHTML = `<b>${d.survived ? 'Likely survived' : 'Likely did not survive'}</b>` +
    `<div class="row"><span>P(survive)</span><div><div class="bar" style="width:${d.probability * 100}%;background:var(--c2)"></div></div><span>${pct(d.probability)}</span></div>`;
};
