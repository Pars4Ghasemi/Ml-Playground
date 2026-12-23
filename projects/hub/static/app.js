import { h } from './charts.js';
import * as iris from './iris.js';
import * as titanic from './titanic.js';

const PROJECTS = [
  { id: 'iris_detection', tab: 'Iris', title: 'Iris species classifier', mod: iris,
    blurb: 'Tell setosa, versicolor and virginica apart from four flower measurements.',
    chips: ['3 classes', '150 samples', 'scikit-learn dataset'] },
  { id: 'titanic', tab: 'Titanic', title: 'Titanic survival predictor', mod: titanic,
    blurb: 'Estimate whether a passenger survived from class, sex, age, fare and family size.',
    chips: ['Binary', '891 passengers', 'Hugging Face · phihung/titanic'] },
];
const cache = {};
const load = (id) => (cache[id] ??= Promise.all(['metrics', 'model'].map((f) => fetch(`data/${id}/${f}.json`).then((r) => {
  if (!r.ok) throw new Error(`${f}.json: HTTP ${r.status}`);
  return r.json();
}))).then(([metrics, model]) => ({ metrics, model })));

/* ----- theme: auto / light / dark ----- */
const THEMES = ['auto', 'light', 'dark'];
const themeBtn = h('button', { class: 'ghost theme', type: 'button' });
const setTheme = (t) => {
  if (t === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.dataset.theme = t;
  localStorage.setItem('theme', t);
  themeBtn.textContent = { auto: '◐ Auto', light: '☀ Light', dark: '☾ Dark' }[t];
  themeBtn.dataset.t = t;
};
themeBtn.onclick = () => setTheme(THEMES[(THEMES.indexOf(themeBtn.dataset.t) + 1) % 3]);
setTheme(localStorage.getItem('theme') || 'auto');

/* ----- shell ----- */
const tabs = h('nav', { class: 'tabs', 'aria-label': 'Projects', role: 'tablist' }, PROJECTS.map((p) =>
  h('a', { href: `#/${p.id}`, role: 'tab', id: `tab-${p.id}` }, p.tab)));
const main = h('main', { id: 'main', tabindex: -1 });
document.getElementById('app').append(
  h('header', { class: 'top' }, h('div', { class: 'top-in' },
    h('a', { class: 'brand', href: '#/' }, h('span', { class: 'logo', 'aria-hidden': 'true' }, '◆'), 'Mini ML/DL projects'), tabs, themeBtn)),
  main,
  h('footer', {}, 'Models are exported to JSON and run entirely in your browser. ',
    h('a', { href: 'https://github.com/Pars4Ghasemi/mini-ml-dl-projects' }, 'Source on GitHub')));

let token = 0;
async function route() {
  const id = location.hash.replace(/^#\//, '') || PROJECTS[0].id;
  const p = PROJECTS.find((x) => x.id === id) || PROJECTS[0];
  const mine = ++token;
  tabs.querySelectorAll('a').forEach((a) => a.setAttribute('aria-selected', String(a.id === `tab-${p.id}`)));
  document.title = `${p.title} · Mini ML/DL projects`;
  main.replaceChildren(h('div', { class: 'loading' }, 'Loading…'));
  try {
    const data = await load(p.id);
    if (mine !== token) return;
    const page = h('div', { class: 'page' }, h('div', { class: 'hero' },
      h('h1', {}, p.title), h('p', {}, p.blurb), h('div', { class: 'chips' }, p.chips.map((c) => h('span', { class: 'chip static' }, c)))));
    main.replaceChildren(page);
    p.mod.mount(page, data);
  } catch (e) {
    if (mine === token) main.replaceChildren(h('div', { class: 'error' }, h('b', {}, 'Could not load this project. '), String(e.message),
      h('p', {}, 'If you are running locally, train the models first: make train-all.')));
  }
}
addEventListener('hashchange', route);
route();
