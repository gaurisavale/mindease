// MindEase-GPT inference in plain JavaScript (no libraries).
// A small decoder-only transformer trained from scratch on the MindEase corpus (see model/).
// Runs in the browser and in Node (tests). Weights are int8 per-row, dequantized on load.

const PRETOKEN = / ?[\p{L}\p{M}']+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+/gu;

class Tokenizer {
  constructor({ vocab, merges, special, tags }) {
    this.vocab = vocab;
    this.id = new Map(vocab.map((t, i) => [t, i]));
    this.rank = new Map(merges.map(([a, b], i) => [a + '\u0000' + b, i]));
    this.nSpecial = special.length + tags.length;
    this.cache = new Map();
  }
  word(w) {
    const hit = this.cache.get(w);
    if (hit) return hit;
    let s = [...w];
    while (s.length > 1) {
      let best = Infinity, bi = -1;
      for (let i = 0; i < s.length - 1; i++) {
        const r = this.rank.get(s[i] + '\u0000' + s[i + 1]);
        if (r !== undefined && r < best) { best = r; bi = i; }
      }
      if (bi < 0) break;
      s = [...s.slice(0, bi), s[bi] + s[bi + 1], ...s.slice(bi + 2)];
    }
    const ids = s.map(p => this.id.get(p) ?? 1);
    this.cache.set(w, ids);
    return ids;
  }
  encode(text) { return (text.match(PRETOKEN) || []).flatMap(w => this.word(w)); }
  decode(ids) { return ids.filter(i => i >= this.nSpecial).map(i => this.vocab[i]).join(''); }
}

function tensorsFrom(buf, table) {
  const T = {};
  for (const e of table) {
    const n = e.shape.reduce((a, b) => a * b, 1);
    if (e.dtype === 'float32') {
      T[e.name] = new Float32Array(buf, e.offset, n).slice();
    } else {
      const q = new Int8Array(buf, e.offset, n);
      const scale = new Float32Array(buf, e.scale_offset, e.shape[0]);
      const out = new Float32Array(n);
      const cols = e.shape[1];
      for (let r = 0; r < e.shape[0]; r++) {
        const s = scale[r], o = r * cols;
        for (let c = 0; c < cols; c++) out[o + c] = q[o + c] * s;
      }
      T[e.name] = out;
    }
  }
  return T;
}

// y = W x + b, W is [out, in] row-major (PyTorch Linear layout)
function linear(W, b, x, out, nOut, nIn) {
  for (let o = 0; o < nOut; o++) {
    let s = b ? b[o] : 0;
    const off = o * nIn;
    for (let i = 0; i < nIn; i++) s += W[off + i] * x[i];
    out[o] = s;
  }
  return out;
}
function layerNorm(x, g, b, out) {
  const n = x.length;
  let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
  let v = 0; for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; } v /= n;
  const inv = 1 / Math.sqrt(v + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * g[i] + b[i];
  return out;
}
const gelu = x => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

export class MindEaseGPT {
  constructor(config, tokenizer, weights) {
    this.config = config;
    this.cfg = config.cfg;
    this.tok = new Tokenizer(tokenizer);
    this.W = tensorsFrom(weights, config.tensors);
    const sp = this.tok.id;
    this.sp = { pad: sp.get('<pad>'), prev: sp.get('<prev>'), user: sp.get('<user>'), bot: sp.get('<bot>'), end: sp.get('<end>') };
    this.intentIds = config.intents.map(i => sp.get(`<i:${i}>`));
    this.riskIds = config.risks.map(r => sp.get(`<r:${r}>`));
  }

  /** Runs the network on one token at position `pos`, updating the KV cache. Returns logits. */
  step(token, pos, cache) {
    const { d, n_head, n_layer, vocab_size } = this.cfg;
    const W = this.W, hd = d / n_head, scale = 1 / Math.sqrt(hd);
    const x = new Float32Array(d);
    for (let i = 0; i < d; i++) x[i] = W['wte.weight'][token * d + i] + W['wpe.weight'][pos * d + i];
    const h = new Float32Array(d), qkv = new Float32Array(3 * d), att = new Float32Array(d), tmp = new Float32Array(d), ff = new Float32Array(4 * d);
    for (let l = 0; l < n_layer; l++) {
      const p = `blocks.${l}.`;
      layerNorm(x, W[p + 'ln1.weight'], W[p + 'ln1.bias'], h);
      linear(W[p + 'qkv.weight'], W[p + 'qkv.bias'], h, qkv, 3 * d, d);
      const K = cache.k[l], V = cache.v[l];
      K.set(qkv.subarray(d, 2 * d), pos * d);
      V.set(qkv.subarray(2 * d, 3 * d), pos * d);
      const scores = new Float32Array(pos + 1);
      for (let hh = 0; hh < n_head; hh++) {
        const o = hh * hd;
        let max = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += qkv[o + i] * K[t * d + o + i];
          s *= scale; scores[t] = s; if (s > max) max = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - max); sum += scores[t]; }
        for (let i = 0; i < hd; i++) {
          let s = 0;
          for (let t = 0; t <= pos; t++) s += scores[t] * V[t * d + o + i];
          att[o + i] = s / sum;
        }
      }
      linear(W[p + 'proj.weight'], W[p + 'proj.bias'], att, tmp, d, d);
      for (let i = 0; i < d; i++) x[i] += tmp[i];
      layerNorm(x, W[p + 'ln2.weight'], W[p + 'ln2.bias'], h);
      linear(W[p + 'fc.weight'], W[p + 'fc.bias'], h, ff, 4 * d, d);
      for (let i = 0; i < 4 * d; i++) ff[i] = gelu(ff[i]);
      linear(W[p + 'fc2.weight'], W[p + 'fc2.bias'], ff, tmp, d, 4 * d);
      for (let i = 0; i < d; i++) x[i] += tmp[i];
    }
    layerNorm(x, W['ln_f.weight'], W['ln_f.bias'], h);
    return linear(W['wte.weight'], null, h, new Float32Array(vocab_size), vocab_size, d);
  }

  /** Complete sentences written before the model became unsure (see confidentText). */
  confident(out, minP) { return confidentText(this, out, minP); }

  prompt(prev, user, persona = 'therapist', age = 'adult') {
    const { block } = this.cfg;
    // style and age-group tokens; models trained before these existed have neither in their vocabulary
    const head = [this.tok.id.get(`<p:${persona}>`), this.tok.id.get(`<a:${age}>`)].filter(t => t !== undefined);
    const u = [this.sp.user, ...this.tok.encode(' ' + user).slice(0, 48)];
    let ctx = prev ? [this.sp.prev, ...this.tok.encode(' ' + prev)] : [];
    const room = Math.max(0, block - head.length - u.length - 1 - 180); // leave space for the reply
    ctx = room ? ctx.slice(-room) : [];
    return [...head, ...ctx, ...u, this.sp.bot];
  }

  /**
   * Generate a reply. Returns { intent, risk, reply, ms, tokensIn, tokensOut }.
   * temperature 0 = greedy (deterministic, used by the tests).
   * intent / risk: force the control tags (classifier-guided generation): a tag name, or a function that
   * gets the model's own choice and returns the tag to use. The model's own choice is reported as
   * modelIntent / modelRisk.
   */
  generate({ prev = '', user, persona = 'therapist', age = 'adult', temperature = 0.4, topK = 8, maxNew = 180, rng = Math.random, intent, risk } = {}) {
    const now = () => (globalThis.performance || Date).now();
    const t0 = now();
    let tPrefill = 0, tFirst = 0;
    const own = {};
    const { d, n_layer, block } = this.cfg;
    const cache = { k: Array.from({ length: n_layer }, () => new Float32Array(block * d)), v: Array.from({ length: n_layer }, () => new Float32Array(block * d)) };
    const ids = this.prompt(prev, user, persona, age);
    let logits;
    ids.forEach((t, pos) => { logits = this.step(t, pos, cache); });
    tPrefill = now() - t0;
    const out = [], probs = [];
    const forced = (cands, names, want, key) => {
      own[key] = names[cands.indexOf(pickFrom(cands))];
      if (typeof want === 'function') want = want(own[key]); // e.g. max(classifier risk, model risk)
      const j = want ? names.indexOf(want) : -1;
      return j >= 0 ? cands[j] : pickFrom(cands);
    };
    const pickFrom = (cands) => cands.reduce((a, b) => (logits[b] > logits[a] ? b : a));
    const firstTag = this.sp.end + 1, lastTag = this.sp.end + this.intentIds.length + this.riskIds.length;
    for (let s = 0; s < maxNew && ids.length < block; s++) {
      let next;
      if (s === 0) {
        next = forced(this.intentIds, this.config.intents, intent, 'intent');
        // the model's own risk vote is read under its OWN intent (one extra step at the same position;
        // the forced intent token then overwrites that KV-cache slot), so forcing the intent can't bias it
        const ownId = this.intentIds[this.config.intents.indexOf(own.intent)];
        if (ownId !== next) { logits = this.step(ownId, ids.length, cache); own.riskFree = this.config.risks[this.riskIds.indexOf(pickFrom(this.riskIds))]; }
      } else if (s === 1) {
        if (own.riskFree) { const w = typeof risk === 'function' ? risk(own.riskFree) : risk; risk = w; }
        next = forced(this.riskIds, this.config.risks, risk, 'risk');
        if (own.riskFree) own.risk = own.riskFree;
      }
      else {
        for (let i = 0; i < this.sp.end; i++) logits[i] = -1e9;
        for (let i = firstTag; i <= lastTag; i++) logits[i] = -1e9;
        for (const t of repeatBans(out.slice(2), NO_REPEAT)) logits[t] = -1e9;
        next = temperature > 0 ? sample(logits, temperature, topK, rng) : argmax(logits);
        probs.push(softmaxAt(logits, next));
      }
      ids.push(next); out.push(next);
      if (s === 2) tFirst = now() - t0;
      if (next === this.sp.end) break;
      logits = this.step(next, ids.length - 1, cache);
    }
    const reply = this.tok.decode(out).trim();
    return {
      ids: out, probs, intent: this.tok.vocab[out[0]].slice(3, -1), risk: this.tok.vocab[out[1]].slice(3, -1), reply,
      modelIntent: own.intent, modelRisk: own.risk,
      finished: out[out.length - 1] === this.sp.end,
      ms: now() - t0, prefillMs: tPrefill, firstTokenMs: tFirst, tokensIn: ids.length - out.length, tokensOut: out.length
    };
  }
}

/**
 * Keeps only the complete sentences written before the model became unsure of itself.
 * probs[i] is the model's probability for reply token i. Returns '' if not even one sentence survives.
 */
export function confidentText(model, out, minP = 0.12) {
  const reply = out.ids.slice(2).filter(t => t !== model.sp.end);
  let text = '', safe = '';
  for (let i = 0; i < reply.length; i++) {
    if (out.probs[i] < minP) break;
    text += model.tok.decode([reply[i]]);
    if (/[.?!।]["')]?$/.test(text.trim())) safe = text;
  }
  if (out.finished && reply.every((_, i) => out.probs[i] >= minP)) safe = text;
  return safe.trim();
}

function softmaxAt(logits, k) {
  let m = -Infinity; for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
  let z = 0; for (let i = 0; i < logits.length; i++) z += Math.exp(logits[i] - m);
  return Math.exp(logits[k] - m) / z;
}

// Tokens that would repeat an n-gram already in the reply (stops "even small bits even small bits" loops).
const NO_REPEAT = 4;
function repeatBans(reply, n) {
  const bans = [];
  if (reply.length < n - 1) return bans;
  const tail = reply.slice(reply.length - (n - 1));
  for (let i = 0; i + n - 1 < reply.length; i++) {
    let same = true;
    for (let j = 0; j < n - 1; j++) if (reply[i + j] !== tail[j]) { same = false; break; }
    if (same) bans.push(reply[i + n - 1]);
  }
  return bans;
}

function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
function sample(logits, temperature, k, rng) {
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, k);
  const m = logits[idx[0]];
  const p = idx.map(i => Math.exp((logits[i] - m) / temperature));
  const z = p.reduce((a, b) => a + b, 0);
  let r = rng() * z;
  for (let j = 0; j < idx.length; j++) { r -= p[j]; if (r <= 0) return idx[j]; }
  return idx[idx.length - 1];
}

/** Loads config, tokenizer and weights from `base` (URL in the browser, folder path in Node). */
export async function loadMindEaseGPT(base, fetchImpl = globalThis.fetch) {
  const get = async (f, kind) => { const r = await fetchImpl(new URL(f, base)); if (!r.ok) throw new Error(`model file ${f}: HTTP ${r.status}`); return kind === 'json' ? r.json() : r.arrayBuffer(); };
  const [config, tokenizer, weights] = await Promise.all([get('config.json', 'json'), get('tokenizer.json', 'json'), get('weights.bin', 'bin')]);
  return new MindEaseGPT(config, tokenizer, weights);
}
