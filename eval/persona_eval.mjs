// Replies to the realistic (OOD) and real (CounselChat test) messages in each reply style, using the shipped
// pipeline. eval/persona_metrics.py then scores length and how often each reply uses its own style's sentences.
//   node eval/persona_eval.mjs  ->  eval/results/personas.json
import { readFileSync, writeFileSync } from 'node:fs';
import { loadMindEaseGPT } from '../public/model/mindease-gpt.js';
import { loadMindEaseClassifier } from '../public/model/mindease-classifier.js';

const root = new URL('../', import.meta.url);
const ff = async u => { const b = readFileSync(u); return { ok: true, json: async () => JSON.parse(b), arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }; };
const dir = new URL('public/model/', root);
const gpt = await loadMindEaseGPT(dir, ff), clf = await loadMindEaseClassifier(dir, ff);
const html = readFileSync(new URL('public/index.html', root), 'utf8');
const grab = (a, b) => html.slice(html.indexOf(a), html.indexOf(b, html.indexOf(a)));
const src = grab('const CRISIS = [', '/* thinking-trap').replace(/function analyze[\s\S]*$/, '') + grab('const SEVERITY', 'async function localReply').replace(/const CHIPS_FOR.*\n/, '');
const app = new Function('memory', 'gptConfigIn', `let gptConfig = gptConfigIn; ${src}; return { CRISIS, normalize, BLOCKED_OUTPUT, HIGH_RISK_TEXT, ground, maxRisk, detectLang, setLang: l => { wantLang = l; } };`)({ name: null }, gpt.config);
const sets = JSON.parse(readFileSync(new URL('eval/data/eval_sets.json', root), 'utf8'));
const rows = [...sets.ood.map(r => ({ ...r, set: 'ood' })), ...sets.real.map(r => ({ ...r, set: 'real' }))];
const out = {};
for (const persona of gpt.config.personas) {
  let seed = 11; const rng = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  out[persona] = rows.map(r => {
    if (app.CRISIS.some(rx => rx.test(app.normalize(r.user)))) return { set: r.set, user: r.user, shown: null, crisis: true };
    const c = clf.predict(r.user);
    const words = t => (t || '').split(/\s+/).filter(Boolean).length;
    const lang = app.detectLang(r.user);
    let o, shown, tries = 0;
    do {
      tries++;
      const g = gpt.generate({ user: r.user, rng, persona, intent: c.intent.label, risk: own => app.maxRisk(own, c.risk.label) });
      if (g.risk === 'high') { o = g; shown = null; break; }
      app.setLang(lang);
      const sh = app.ground(gpt.confident(g).replace(/\s+/g, ' ').trim(), r.user, gpt.config.slots);
      app.setLang(null);
      if (!o || words(sh) > words(shown)) { o = g; shown = sh; }
    } while ((tries < 3 && words(shown) < 35) || (tries < 4 && shown.length < 12));
    return { set: r.set, user: r.user, intent: o.intent, risk: o.risk, raw: o.reply, shown: shown && shown.length >= 12 ? shown : null, tries };
  });
  console.log(persona, 'done');
}
writeFileSync(new URL('eval/results/personas.json', root), JSON.stringify(out));
