// Small DOM + SVG helpers: elements, tooltip, cards, bars, heatmap, scatter, line chart, table.

const NS = 'http://www.w3.org/2000/svg';
const apply = (e, attrs, kids) => {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.setAttribute('class', v);
    else if (k === 'html') e.innerHTML = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
export const h = (tag, attrs, ...kids) => apply(document.createElement(tag), attrs, kids);
export const s = (tag, attrs, ...kids) => apply(document.createElementNS(NS, tag), attrs, kids);

export const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
export const MODEL_NAMES = {
  baseline_majority: 'Majority baseline', logistic_regression: 'Logistic regression',
  random_forest: 'Random forest', hist_gradient_boosting: 'Gradient boosting',
};
export const modelName = (k) => MODEL_NAMES[k] || k;

/* ---------- tooltip (one shared element) ---------- */
const tip = h('div', { class: 'tip', role: 'tooltip' });
document.body.append(tip);
export function tipShow(html, x, y) {
  tip.innerHTML = html;
  tip.classList.add('on');
  const w = tip.offsetWidth, hh = tip.offsetHeight;
  tip.style.transform = `translate(${Math.max(8, Math.min(x + 14, innerWidth - w - 8))}px,${Math.max(8, Math.min(y + 14, innerHeight - hh - 8))}px)`;
}
export const tipHide = () => tip.classList.remove('on');
export function tipOn(el, html) {
  el.addEventListener('pointerenter', (e) => tipShow(html(), e.clientX, e.clientY));
  el.addEventListener('pointermove', (e) => tipShow(html(), e.clientX, e.clientY));
  el.addEventListener('pointerleave', tipHide);
  el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); tipShow(html(), r.left + r.width / 2, r.bottom); });
  el.addEventListener('blur', tipHide);
}

/* ---------- table ---------- */
export function table(headers, rows) {
  return h('table', { class: 'data' },
    h('thead', {}, h('tr', {}, headers.map((x) => h('th', { scope: 'col' }, x)))),
    h('tbody', {}, rows.map((r) => h('tr', {}, r.map((c, i) => (i === 0 ? h('th', { scope: 'row' }, c) : h('td', {}, c)))))));
}

/* ---------- card with a chart <-> table toggle ---------- */
export function card({ title, sub, cls = '', body, tableEl }) {
  const view = h('div', { class: 'card-body' }, body);
  const alt = tableEl ? h('div', { class: 'card-body', hidden: true }, tableEl) : null;
  const btn = tableEl && h('button', { class: 'ghost', type: 'button', 'aria-pressed': 'false', onclick() {
    const on = alt.hidden;
    alt.hidden = !on; view.hidden = on;
    btn.setAttribute('aria-pressed', String(on)); btn.textContent = on ? 'Chart' : 'Table';
  } }, 'Table');
  return h('section', { class: `card ${cls}` },
    h('header', {}, h('div', {}, h('h2', {}, title), sub && h('p', { class: 'sub' }, sub)), btn), view, alt);
}

/* ---------- KPI tile ---------- */
export const kpi = ({ label, value, note, tone }) =>
  h('div', { class: 'kpi' }, h('span', { class: 'kpi-l' }, label), h('b', { class: 'kpi-v' }, value),
    note && h('span', { class: `kpi-n ${tone || ''}` }, note));

/* ---------- horizontal bars (HTML) ---------- */
export function hbar(items, { max } = {}) {
  const m = max ?? Math.max(...items.map((i) => i.value), 1e-9);
  return h('div', { class: 'hbars' }, items.map((i) => {
    const row = h('div', { class: 'hrow', tabindex: 0 },
      h('span', { class: 'hl' }, i.label),
      h('div', { class: 'track' }, h('div', { class: 'bar', style: `width:${Math.max(i.value, 0) / m * 100}%;background:${i.color || 'var(--s1)'}` })),
      h('span', { class: 'hv' }, i.text));
    if (i.tip) tipOn(row, () => i.tip);
    return row;
  }));
}

/* ---------- confusion matrix (single-hue sequential, counts always printed) ---------- */
export function heat(matrix, labels, { rowName = 'True', colName = 'Predicted' } = {}) {
  const el = h('div', { class: 'heat', style: `--n:${labels.length}` });
  el.append(h('span', { class: 'corner' }, `${rowName} ↓ / ${colName} →`));
  labels.forEach((l) => el.append(h('span', { class: 'hh' }, l)));
  matrix.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    el.append(h('span', { class: 'rh' }, labels[i]));
    row.forEach((v, j) => {
      const f = v / tot;
      const c = h('span', { class: 'cell' + (i === j ? ' diag' : ''), tabindex: 0,
        style: `background:color-mix(in srgb,var(--s1) ${Math.round(6 + f * 84)}%,var(--surface));color:${f > 0.5 ? '#fff' : 'var(--text)'}` }, String(v));
      tipOn(c, () => `<b>${v}</b> of ${tot} ${labels[i]} → predicted ${labels[j]} (${pct(f, 0)})`);
      el.append(c);
    });
  });
  return el;
}

/* ---------- scales ---------- */
export function ticks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= step0);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}
const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

function axes(svg, W, H, M, xs, ys, xt, yt, xl, yl, fmtX = String, fmtY = String) {
  yt.forEach((t) => {
    svg.append(s('line', { x1: M.l, x2: W - M.r, y1: ys(t), y2: ys(t), class: 'grid' }));
    svg.append(s('text', { x: M.l - 8, y: ys(t) + 4, class: 'tick', 'text-anchor': 'end' }, fmtY(t)));
  });
  xt.forEach((t) => svg.append(s('text', { x: xs(t), y: H - M.b + 16, class: 'tick', 'text-anchor': 'middle' }, fmtX(t))));
  svg.append(s('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, class: 'axis' }));
  svg.append(s('text', { x: (M.l + W - M.r) / 2, y: H - 6, class: 'axl', 'text-anchor': 'middle' }, xl));
  svg.append(s('text', { x: 12, y: (M.t + H - M.b) / 2, class: 'axl', 'text-anchor': 'middle', transform: `rotate(-90 12 ${(M.t + H - M.b) / 2})` }, yl));
}

/* ---------- scatter with optional live marker ---------- */
export function scatter({ points, classes, colors, xLabel, yLabel }) {
  const W = 520, H = 340, M = { l: 48, r: 14, t: 12, b: 40 };
  const xs0 = points.map((p) => p.x), ys0 = points.map((p) => p.y);
  const [x0, x1] = [Math.floor(Math.min(...xs0) - 0.3), Math.ceil(Math.max(...xs0) + 0.3)];
  const [y0, y1] = [0, Math.ceil(Math.max(...ys0) + 0.3)];
  const xs = lin(x0, x1, M.l, W - M.r), ys = lin(y0, y1, H - M.b, M.t);
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': `${yLabel} versus ${xLabel}, coloured by class` });
  axes(svg, W, H, M, xs, ys, ticks(x0, x1), ticks(y0, y1), xLabel, yLabel);
  points.forEach((p) => {
    const test = p.split === 'test', c = s('circle', { cx: xs(p.x), cy: ys(p.y), r: test ? 5.5 : 4.2, class: test ? 'pt test' : 'pt',
      fill: colors[classes.indexOf(p.label)], tabindex: 0 });
    tipOn(c, () => `<b>${p.label}</b> · ${test ? 'held-out test' : 'train'}<br>${xLabel}: ${p.x} · ${yLabel}: ${p.y}`);
    svg.append(c);
  });
  const mk = s('g', { class: 'marker', visibility: 'hidden' },
    s('path', { d: 'M0,-9 L9,0 L0,9 L-9,0 Z', class: 'mk' }), s('text', { y: -14, 'text-anchor': 'middle', class: 'mk-t' }, 'your input'));
  svg.append(mk);
  const legend = h('div', { class: 'legend' }, classes.map((c, i) => h('span', {}, h('i', { style: `background:${colors[i]}` }), c)),
    h('span', { class: 'muted' }, h('i', { class: 'ring' }), 'outlined = held-out test'));
  return { el: h('div', {}, svg, legend),
    setMarker(x, y) { mk.setAttribute('visibility', 'visible'); mk.setAttribute('transform', `translate(${xs(Math.max(x0, Math.min(x1, x)))},${ys(Math.max(y0, Math.min(y1, y)))})`); } };
}

/* ---------- ROC curve with crosshair ---------- */
export function rocChart({ fpr, tpr, auc }) {
  const W = 560, H = 330, M = { l: 48, r: 14, t: 12, b: 40 };
  const xs = lin(0, 1, M.l, W - M.r), ys = lin(0, 1, H - M.b, M.t);
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': `ROC curve, AUC ${auc.toFixed(3)}` });
  const t5 = [0, 0.25, 0.5, 0.75, 1];
  axes(svg, W, H, M, xs, ys, t5, t5, 'False positive rate', 'True positive rate', (v) => v.toFixed(2).replace(/0$/, ''), (v) => v.toFixed(2).replace(/0$/, ''));
  svg.append(s('line', { x1: xs(0), y1: ys(0), x2: xs(1), y2: ys(1), class: 'diag-line' }));
  const pts = fpr.map((x, i) => [xs(x), ys(tpr[i])]);
  svg.append(s('path', { class: 'area', d: `M${xs(0)},${ys(0)} ` + pts.map((p) => `L${p[0]},${p[1]}`).join(' ') + ` L${xs(1)},${ys(0)} Z` }));
  svg.append(s('polyline', { class: 'line', points: pts.map((p) => p.join(',')).join(' ') }));
  svg.append(s('text', { x: xs(0.52), y: ys(0.3), class: 'note' }, `AUC ${auc.toFixed(3)}`));
  const dot = s('circle', { r: 5, class: 'dot', visibility: 'hidden' });
  const overlay = s('rect', { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent' });
  overlay.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
    let k = 0, best = Infinity;
    pts.forEach((p, i) => { const d = Math.abs(p[0] - px); if (d < best) { best = d; k = i; } });
    dot.setAttribute('cx', pts[k][0]); dot.setAttribute('cy', pts[k][1]); dot.setAttribute('visibility', 'visible');
    tipShow(`<b>FPR ${fpr[k].toFixed(3)} · TPR ${tpr[k].toFixed(3)}</b><br>at this threshold`, e.clientX, e.clientY);
  });
  overlay.addEventListener('pointerleave', () => { dot.setAttribute('visibility', 'hidden'); tipHide(); });
  svg.append(dot, overlay);
  return svg;
}

/* ---------- inputs ---------- */
export const slider = ({ name, label, min, max, step, value, unit = '' }) => {
  const out = h('output', {}, value + unit);
  const input = h('input', { type: 'range', name, min, max, step, value, 'aria-label': label });
  input.addEventListener('input', () => { out.textContent = input.value + unit; });
  return { el: h('label', { class: 'field' }, h('span', { class: 'field-h' }, label, out), input), input, out };
};
export function segmented({ name, label, options, value }) {
  const el = h('div', { class: 'field' }, h('span', { class: 'field-h' }, label));
  const grp = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': label });
  const state = { value, onchange: () => {} };
  const btns = options.map(([v, t]) => {
    const b = h('button', { type: 'button', role: 'radio', 'aria-checked': String(v === value), onclick() {
      state.value = v; btns.forEach((x) => x.setAttribute('aria-checked', String(x === b))); state.onchange();
    } }, t);
    b.dataset.v = v; return b;
  });
  grp.append(...btns); el.append(grp);
  state.el = el;
  state.set = (v) => { state.value = v; btns.forEach((x) => x.setAttribute('aria-checked', String(x.dataset.v === String(v)))); };
  return state;
}
