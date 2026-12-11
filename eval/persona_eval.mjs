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
const evalMemory = { name: null, age: null }; // the app's memory; the age group filter reads memory.age
const app = new Function('memory', 'gptConfigIn', `let gptConfig = gptConfigIn; ${src}; return { CRISIS, normalize, BLOCKED_OUTPUT, HIGH_RISK_TEXT, ground, maxRisk, combineRisk, wantsLong, relevance, clarifyFor, followUps, chooseIntent, intentForTry, detectLang, setLang: l => { wantLang = l; } };`)(evalMemory, gpt.config);
const sets = JSON.parse(readFileSync(new URL('eval/data/eval_sets.json', root), 'utf8'));
const rows = [...sets.ood.map(r => ({ ...r, set: 'ood' })), ...sets.real.map(r => ({ ...r, set: 'real' }))];
const out = {};
for (const persona of gpt.config.personas) {
  let seed = 11; const rng = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  out[persona] = rows.map((r, i) => {
    const age = i % 2 ? 'adult' : 'teen'; // half the messages as each age group
    if (app.CRISIS.some(rx => rx.test(app.normalize(r.user)))) return { set: r.set, user: r.user, age, shown: null, crisis: true };
    const c = clf.predict(r.user);
    const words = t => (t || '').split(/\s+/).filter(Boolean).length;
    const lang = app.detectLang(r.user);
    let o, shown, rel, tries = 0;
    do {
      tries++;
      const g = gpt.generate({ user: r.user, rng, persona, age, intent: app.intentForTry(r.user, '', c, tries), risk: own => app.combineRisk(own, c) });
      if (g.risk === 'high') { o = g; shown = null; rel = { ok: true }; break; }
      app.setLang(lang); evalMemory.age = age;
      const sh = app.ground(gpt.confident(g).replace(/\s+/g, ' ').trim(), r.user, gpt.config.slots);
      const rl = app.relevance(sh, r.user, '', g.risk);
      app.setLang(null); evalMemory.age = null;
      const sh2 = rl.ok && rl.text !== undefined ? rl.text : sh;
      if (!o || (rl.ok && !rel.ok) || (rl.ok === rel.ok && words(sh2) > words(shown))) { o = g; shown = sh2; rel = rl; }
    } while (tries < 4 && (!rel.ok || (tries < 3 && app.wantsLong(o) && words(shown) < 41) || shown.length < 12));
    const clarified = shown !== null && !rel.ok;
    if (clarified) shown = app.clarifyFor(lang, app.chooseIntent(r.user, c, ''), r.user);
    return { set: r.set, user: r.user, age, clarified, situation: rel.situation, intent: o.intent, risk: o.risk, raw: o.reply, shown: shown && shown.length >= 12 ? shown : null, tries };
  });
  console.log(persona, 'done');
}
writeFileSync(new URL('eval/results/personas.json', root), JSON.stringify(out));
