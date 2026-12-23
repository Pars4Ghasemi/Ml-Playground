// Pure inference over the JSON exported by each project's export.py (no DOM, testable in Node).

export function predictIris(model, input) {
  const x = model.features.map((f, i) => (input[f] - model.mean[i]) / model.scale[i]);
  const z = model.coef.map((w, k) => w.reduce((s, wi, i) => s + wi * x[i], model.intercept[k]));
  const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  const probs = Object.fromEntries(model.classes.map((c, k) => [c, e[k] / s]));
  return { prediction: model.classes[e.indexOf(Math.max(...e))], probs };
}

export function titanicVector(model, input) {
  const row = { ...input, FamilySize: input.SibSp + input.Parch + 1 };
  const x = model.numeric.map((n, i) => (Number.isFinite(row[n]) ? row[n] : model.numeric_fill[i]));
  Object.entries(model.categorical).forEach(([col, cats], j) => {
    const v = row[col] == null ? model.categorical_fill[j] : String(row[col]);
    cats.forEach((c) => x.push(c === v ? 1 : 0));
  });
  return x;
}

export function predictTitanic(model, input) {
  const x = titanicVector(model, input).map(Math.fround); // sklearn trees compare in float32
  let sum = 0;
  for (const t of model.trees) {
    let n = 0;
    while (t.l[n] !== -1) n = x[t.f[n]] <= Math.fround(t.t[n]) ? t.l[n] : t.r[n];
    sum += t.p[n];
  }
  const p = sum / model.trees.length;
  return { probability: p, survived: p >= 0.5 };
}

export function predict(model, input) {
  return model.type === 'softmax_linear' ? predictIris(model, input) : predictTitanic(model, input);
}
