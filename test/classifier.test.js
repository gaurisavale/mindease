// The browser classifier must reproduce the Python (scikit-learn) model it was exported from.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { loadMindEaseClassifier } from '../public/model/mindease-classifier.js';

const fileFetch = async (url) => { const buf = await readFile(url); return { ok: true, json: async () => JSON.parse(buf.toString('utf8')) }; };
const clf = await loadMindEaseClassifier(new URL('../public/model/', import.meta.url), fileFetch);
const fx = JSON.parse(await readFile(new URL('./fixtures/classifier-parity.json', import.meta.url), 'utf8'));

test('probabilities match scikit-learn on all parity fixtures (|Δ| < 1e-5)', () => {
  let worst = 0;
  for (const c of fx.cases) {
    const p = clf.predict(c.text);
    for (const head of ['intent', 'risk']) {
      fx.classes[head].forEach((cls, i) => {
        const d = Math.abs(p[head].probs[cls] - c[head].probs[i]);
        worst = Math.max(worst, d);
        assert.ok(d < 1e-5, `${head}/${cls} on "${c.text}": js ${p[head].probs[cls]} vs py ${c[head].probs[i]}`);
      });
    }
  }
  assert.ok(fx.cases.length >= 40);
});

test('classifies clear messages', () => {
  assert.equal(clf.predict('i have my operating systems paper on thursday and ive done nothing').intent.label, 'academic');
  assert.notEqual(clf.predict('i feel like such a burden on my family').risk.label, 'none');
});

test('handles empty and odd input', () => {
  for (const s of ['', '   ', '😩😩', '!!!']) assert.ok(clf.predict(s).intent.label);
});
