// MindEase intent/risk classifier in plain JavaScript: TF-IDF (word 1-2 grams + char_wb 2-5 grams)
// + logistic regression, trained in model/classifier.py. This file re-implements scikit-learn's
// TfidfVectorizer exactly (tests/classifier.test.js checks it against Python to 1e-5).

// Python's re \w in Unicode mode = letters (L*), numbers (N*) and "_" — combining marks are NOT word chars,
// so Devanagari vowel signs split tokens exactly as they do in scikit-learn.
const WORD_RUN = /[\p{L}\p{N}_]{2,}/gu;
const PY_SPACE = /[\s\u001c-\u001f\u0085]+/u; // str.split() also splits on the ASCII separators and NEL

function wordNgrams(text) {
  const toks = text.match(WORD_RUN) || [];
  const out = toks.slice();
  for (let i = 0; i + 1 < toks.length; i++) out.push(toks[i] + ' ' + toks[i + 1]);
  return out;
}

function charWbNgrams(text, minN, maxN) {
  const out = [];
  for (const raw of text.split(PY_SPACE)) {
    if (!raw) continue;
    const w = [' ', ...raw, ' ']; // code points, like Python str indexing
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      out.push(w.slice(0, n).join(''));
      while (offset + n < w.length) { offset++; out.push(w.slice(offset, offset + n).join('')); }
      if (offset === 0) break; // short word counted once
    }
  }
  return out;
}

/** Sparse TF-IDF vector: Map(featureIndex -> value), L2-normalised, sublinear tf. */
function tfidf(grams, vocab, idf, offset) {
  const counts = new Map();
  for (const g of grams) { const j = vocab.get(g); if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1); }
  let norm = 0;
  const vals = [];
  for (const [j, c] of counts) { const v = (1 + Math.log(c)) * idf[j]; vals.push([j + offset, v]); norm += v * v; }
  norm = Math.sqrt(norm) || 1;
  return vals.map(([j, v]) => [j, v / norm]);
}

const b64ToInt8 = (s) => {
  const bin = typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString('binary');
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24;
  return out;
};

export class MindEaseClassifier {
  constructor(spec) {
    this.word = { vocab: new Map(spec.word.terms.map((t, i) => [t, i])), idf: spec.word.idf };
    this.char = { vocab: new Map(spec.char.terms.map((t, i) => [t, i])), idf: spec.char.idf, n: spec.char.ngram };
    this.nWord = spec.word.terms.length;
    this.nFeat = this.nWord + spec.char.terms.length;
    this.heads = {};
    for (const [name, h] of Object.entries(spec.heads)) {
      this.heads[name] = { classes: h.classes, scale: Float32Array.from(h.scale), bias: Float32Array.from(h.bias), w: b64ToInt8(h.weights_int8_b64) };
    }
  }

  features(text) {
    const t = text.toLowerCase();
    return [
      ...tfidf(wordNgrams(t), this.word.vocab, this.word.idf, 0),
      ...tfidf(charWbNgrams(t.replace(/\s\s+/gu, ' '), this.char.n[0], this.char.n[1]), this.char.vocab, this.char.idf, this.nWord),
    ];
  }

  /** { intent: {label, probs:{class:p}}, risk: {...}, nFeatures } */
  predict(text) {
    const x = this.features(text || '');
    const res = { nFeatures: x.length };
    for (const [name, h] of Object.entries(this.heads)) {
      const k = h.classes.length;
      const logits = new Float64Array(k);
      for (let c = 0; c < k; c++) {
        let s = 0;
        const row = c * this.nFeat;
        for (const [j, v] of x) s += h.w[row + j] * v;
        logits[c] = s * h.scale[c] + h.bias[c];
      }
      const m = Math.max(...logits);
      const e = Array.from(logits, (l) => Math.exp(l - m));
      const z = e.reduce((a, b) => a + b, 0);
      const probs = {};
      let best = 0;
      e.forEach((v, c) => { probs[h.classes[c]] = v / z; if (v > e[best]) best = c; });
      res[name] = { label: h.classes[best], p: e[best] / z, probs };
    }
    return res;
  }
}

export async function loadMindEaseClassifier(base, fetchImpl = globalThis.fetch) {
  const r = await fetchImpl(new URL('classifier.json', base));
  if (!r.ok) throw new Error(`classifier.json: HTTP ${r.status}`);
  return new MindEaseClassifier(await r.json());
}
