// usage: node parity.mjs <model.json> <cases.json> -> prints max |js - sklearn|
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

const [modelPath, casesPath, inferencePath] = process.argv.slice(2);
const { predict } = await import(pathToFileURL(resolve(inferencePath)).href);
const model = JSON.parse(readFileSync(modelPath, 'utf8'));
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
let worst = 0;
for (const { input, expected } of cases) {
  const r = predict(model, input);
  const got = r.probs ? model.classes.map((c) => r.probs[c]) : [r.probability];
  expected.forEach((e, i) => { worst = Math.max(worst, Math.abs(got[i] - e)); });
}
console.log(JSON.stringify({ n: cases.length, worst }));
