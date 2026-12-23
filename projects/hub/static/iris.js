import { h, card, kpi, hbar, heat, scatter, table, slider, pct, modelName } from './charts.js';
import { predictIris } from './inference.js';

const COLORS = ['var(--s1)', 'var(--s2)', 'var(--s3)'];
const PRESETS = {
  setosa: [5.0, 3.4, 1.5, 0.2], versicolor: [5.9, 2.8, 4.3, 1.3], virginica: [6.6, 3.0, 5.5, 2.0],
};

export function mount(root, { metrics: m, model }) {
  const C = m.class_names, t = m.test;
  const lift = (t.accuracy - t.baseline_accuracy) * 100;
  root.append(h('div', { class: 'kpis' },
    kpi({ label: 'Test accuracy', value: pct(t.accuracy), note: `+${lift.toFixed(1)} pts vs majority baseline`, tone: 'good' }),
    kpi({ label: 'Macro F1', value: pct(t.macro_f1), note: `${m.n_test} held-out samples` }),
    kpi({ label: 'CV accuracy', value: pct(m.cv[m.model].mean), note: `± ${pct(m.cv[m.model].std)} over 5 folds (train only)` }),
    kpi({ label: 'Selected model', value: modelName(m.model), note: `${m.n_train} train / ${m.n_test} test` })));

  /* live prediction */
  const sl = {
    'sepal length': slider({ name: 'sl', label: 'Sepal length (cm)', min: 4, max: 8, step: 0.1, value: 5.9 }),
    'sepal width': slider({ name: 'sw', label: 'Sepal width (cm)', min: 2, max: 4.5, step: 0.1, value: 3.0 }),
    'petal length': slider({ name: 'pl', label: 'Petal length (cm)', min: 1, max: 7, step: 0.1, value: 4.3 }),
    'petal width': slider({ name: 'pw', label: 'Petal width (cm)', min: 0.1, max: 2.5, step: 0.1, value: 1.3 }),
  };
  const result = h('div', { class: 'result', 'aria-live': 'polite' });
  const sc = scatter({ points: m.points, classes: C, colors: COLORS, xLabel: 'petal length (cm)', yLabel: 'petal width (cm)' });
  const update = () => {
    const x = Object.fromEntries(Object.entries(sl).map(([k, v]) => [k, +v.input.value]));
    const r = predictIris(model, x);
    sc.setMarker(x['petal length'], x['petal width']);
    result.replaceChildren(
      h('div', { class: 'verdict' }, h('span', { class: 'sub' }, 'Predicted species'), h('b', {}, r.prediction)),
      hbar(C.map((c, i) => ({ label: c, value: r.probs[c], text: pct(r.probs[c]), color: COLORS[i] })), { max: 1 }));
  };
  Object.values(sl).forEach((v) => v.input.addEventListener('input', update));
  const presets = h('div', { class: 'presets' }, h('span', { class: 'sub' }, 'Try a typical'),
    Object.entries(PRESETS).map(([name, v]) => h('button', { type: 'button', class: 'chip', onclick() {
      Object.values(sl).forEach((s, i) => { s.input.value = v[i]; s.input.dispatchEvent(new Event('input')); });
    } }, name)));
  update();

  root.append(h('div', { class: 'grid' },
    card({ title: 'Petal measurements', sub: 'Every flower in the dataset; the diamond follows your input', cls: 'span-7', body: sc.el }),
    card({ title: 'Try the model', sub: 'Runs in your browser, no server', cls: 'span-5',
      body: h('div', { class: 'predict' }, presets, Object.values(sl).map((v) => v.el), result) }),
    card({ title: 'Model comparison', sub: '5-fold CV accuracy on the train split · blue = selected', cls: 'span-4',
      body: hbar(Object.entries(m.cv).map(([k, v]) => ({ label: modelName(k), value: v.mean, text: pct(v.mean), color: k === m.model ? 'var(--s1)' : 'var(--muted-bar)', tip: `<b>${modelName(k)}</b><br>${pct(v.mean)} ± ${pct(v.std)}` })), { max: 1 }),
      tableEl: table(['Model', 'CV accuracy', 'Std'], Object.entries(m.cv).map(([k, v]) => [modelName(k), pct(v.mean), pct(v.std)])) }),
    card({ title: 'Feature importance', sub: 'Share of |coefficient| (normalised)', cls: 'span-4',
      body: hbar(Object.entries(m.feature_importance).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: k, value: v, text: pct(v), tip: `<b>${k}</b>: ${pct(v)}` }))),
      tableEl: table(['Feature', 'Importance'], Object.entries(m.feature_importance).map(([k, v]) => [k, pct(v)])) }),
    card({ title: 'Confusion matrix', sub: `Test set, ${m.n_test} flowers`, cls: 'span-4',
      body: heat(m.confusion_matrix, C), tableEl: table(['True \\ predicted', ...C], m.confusion_matrix.map((r, i) => [C[i], ...r])) }),
    card({ title: 'Per-class results', sub: 'Held-out test set', cls: 'span-12',
      body: table(['Class', 'Precision', 'Recall', 'F1', 'Samples'], C.map((c) => { const p = m.per_class[c]; return [c, pct(p.precision), pct(p.recall), pct(p['f1-score']), p.support]; })) })));
}
