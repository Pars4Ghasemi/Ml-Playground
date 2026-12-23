import { h, card, kpi, hbar, heat, rocChart, table, slider, segmented, pct, modelName } from './charts.js';
import { predictTitanic } from './inference.js';

const PRESETS = {
  'Rose-like': { cls: '1', sex: 'female', port: 'S', age: 17, fare: 134, sib: 0, par: 1 },
  'Jack-like': { cls: '3', sex: 'male', port: 'S', age: 20, fare: 8, sib: 0, par: 0 },
  'Family in 2nd': { cls: '2', sex: 'male', port: 'S', age: 40, fare: 26, sib: 1, par: 2 },
};

export function mount(root, { metrics: m, model }) {
  const t = m.test, lift = (t.accuracy - t.baseline_accuracy) * 100;
  root.append(h('div', { class: 'kpis' },
    kpi({ label: 'Test accuracy', value: pct(t.accuracy), note: `+${lift.toFixed(1)} pts vs majority baseline`, tone: 'good' }),
    kpi({ label: 'ROC AUC', value: t.roc_auc.toFixed(3), note: '0.5 = coin flip, 1 = perfect' }),
    kpi({ label: 'F1 (survived)', value: pct(t.f1), note: `${m.n_test} held-out passengers` }),
    kpi({ label: 'Selected model', value: modelName(m.model), note: `${m.n_train} train / ${m.n_test} test` })));

  /* live prediction */
  const cls = segmented({ name: 'cls', label: 'Ticket class', options: [['1', '1st'], ['2', '2nd'], ['3', '3rd']], value: '3' });
  const sex = segmented({ name: 'sex', label: 'Sex', options: [['female', 'Female'], ['male', 'Male']], value: 'male' });
  const port = segmented({ name: 'port', label: 'Embarked', options: [['S', 'Southampton'], ['C', 'Cherbourg'], ['Q', 'Queenstown']], value: 'S' });
  const age = slider({ name: 'age', label: 'Age', min: 0, max: 80, step: 1, value: 30, unit: ' yrs' });
  const fare = slider({ name: 'fare', label: 'Fare (£)', min: 0, max: 300, step: 1, value: 8 });
  const sib = slider({ name: 'sib', label: 'Siblings / spouses aboard', min: 0, max: 8, step: 1, value: 0 });
  const par = slider({ name: 'par', label: 'Parents / children aboard', min: 0, max: 6, step: 1, value: 0 });
  const result = h('div', { class: 'result', 'aria-live': 'polite' });
  const update = () => {
    const r = predictTitanic(model, { Pclass: cls.value, Sex: sex.value, Embarked: port.value, Age: +age.input.value,
      Fare: +fare.input.value, SibSp: +sib.input.value, Parch: +par.input.value });
    result.replaceChildren(
      h('div', { class: 'verdict' }, h('span', { class: 'sub' }, 'Estimated survival chance'),
        h('b', { class: r.survived ? 'good' : 'bad' }, pct(r.probability, 0))),
      hbar([{ label: r.survived ? 'Likely survived' : 'Likely did not survive', value: r.probability, text: pct(r.probability), color: r.survived ? 'var(--s1)' : 'var(--s2)' }], { max: 1 }),
      h('p', { class: 'sub' }, `Dataset base rate is ${pct(m.base_rate, 0)}. This is a statistical estimate from 1912 records, not a fact about any individual.`));
  };
  [cls, sex, port].forEach((c) => { c.onchange = update; });
  [age, fare, sib, par].forEach((s) => s.input.addEventListener('input', update));
  const presets = h('div', { class: 'presets' }, h('span', { class: 'sub' }, 'Try'),
    Object.entries(PRESETS).map(([name, p]) => h('button', { type: 'button', class: 'chip', onclick() {
      cls.set(p.cls); sex.set(p.sex); port.set(p.port);
      [[age, p.age], [fare, p.fare], [sib, p.sib], [par, p.par]].forEach(([s, v]) => { s.input.value = v; s.input.dispatchEvent(new Event('input')); });
    } }, name)));
  update();

  const rate = (o, fmt = (k) => k) => hbar(Object.entries(o).map(([k, v]) => ({ label: fmt(k), value: v, text: pct(v, 0), tip: `<b>${fmt(k)}</b>: ${pct(v)} survived` })), { max: 1 });
  const cap = (k) => k[0].toUpperCase() + k.slice(1);
  root.append(h('div', { class: 'grid' },
    card({ title: 'Try the model', sub: 'Runs in your browser, no server', cls: 'span-5',
      body: h('div', { class: 'predict' }, presets, cls.el, sex.el, port.el, age.el, fare.el, sib.el, par.el, result) }),
    h('div', { class: 'span-7 stack' },
      card({ title: 'ROC curve', sub: `Test set · AUC ${t.roc_auc.toFixed(3)}`, body: rocChart({ fpr: m.roc.fpr, tpr: m.roc.tpr, auc: t.roc_auc }) }),
      card({ title: 'Who survived', sub: `Whole dataset · overall ${pct(m.base_rate, 0)}`,
        body: h('div', { class: 'two' }, h('div', {}, h('h3', {}, 'By sex'), rate(m.survival_by_sex, cap)),
          h('div', {}, h('h3', {}, 'By class'), rate(m.survival_by_class, (k) => ({ 1: '1st', 2: '2nd', 3: '3rd' }[k])))) })),
    card({ title: 'Model comparison', sub: '5-fold CV ROC AUC on the train split · blue = selected', cls: 'span-4',
      body: hbar(Object.entries(m.cv).map(([k, v]) => ({ label: modelName(k), value: v.roc_auc, text: v.roc_auc.toFixed(3), color: k === m.model ? 'var(--s1)' : 'var(--muted-bar)', tip: `<b>${modelName(k)}</b><br>AUC ${v.roc_auc.toFixed(3)} · accuracy ${pct(v.accuracy)} ± ${pct(v.accuracy_std)}` })), { max: 1 }),
      tableEl: table(['Model', 'CV ROC AUC', 'CV accuracy'], Object.entries(m.cv).map(([k, v]) => [modelName(k), v.roc_auc.toFixed(3), pct(v.accuracy)])) }),
    card({ title: 'What drives predictions', sub: 'Permutation importance: AUC lost when a feature is shuffled', cls: 'span-4',
      body: hbar(Object.entries(m.feature_importance).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: k, value: Math.max(v, 0), text: v.toFixed(3), tip: `<b>${k}</b>: ${v.toFixed(3)} AUC drop` }))),
      tableEl: table(['Feature', 'AUC drop'], Object.entries(m.feature_importance).map(([k, v]) => [k, v.toFixed(3)])) }),
    card({ title: 'Confusion matrix', sub: `Test set, ${m.n_test} passengers`, cls: 'span-4',
      body: heat(m.confusion_matrix, ['Died', 'Survived']), tableEl: table(['True \\ predicted', 'Died', 'Survived'], m.confusion_matrix.map((r, i) => [['Died', 'Survived'][i], ...r])) })));
}
