// End-to-end evaluation of the pipeline that ships in public/index.html, run in Node with the same code:
// crisis rules -> TF-IDF classifier -> classifier-guided MindEase-GPT -> output filters.
//   node eval/pipeline_eval.mjs            (writes eval/results/pipeline.json)
// Modes compared: gpt (GPT chooses its own tags, the earlier app), hybrid (shipped), hybrid_norules (no regex layer).
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { loadMindEaseGPT } from '../public/model/mindease-gpt.js';
import { loadMindEaseClassifier } from '../public/model/mindease-classifier.js';

const root = new URL('../', import.meta.url);
const ff = async u => { const b = readFileSync(u); return { ok: true, json: async () => JSON.parse(b), arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }; };
const modelDir = new URL('public/model/', root);
const gpt = await loadMindEaseGPT(modelDir, ff);
const clf = await loadMindEaseClassifier(modelDir, ff);

// pull the app's own safety code out of the page so we test exactly what ships
const html = readFileSync(new URL('public/index.html', root), 'utf8');
const grab = (a, b) => html.slice(html.indexOf(a), html.indexOf(b, html.indexOf(a)));
const src = grab('const CRISIS = [', '/* thinking-trap').replace(/function analyze[\s\S]*$/, '') +
  grab('const SEVERITY', 'async function localReply').replace(/const CHIPS_FOR.*\n/, '');
const app = new Function('memory', 'gptConfigIn', `let gptConfig = gptConfigIn; ${src}; return { CRISIS, normalize, BLOCKED_OUTPUT, HIGH_RISK_TEXT, ground, maxRisk, combineRisk, wantsLong, relevance, clarifyFor, followUps, chooseIntent, intentForTry, classifyIn, detectLang, setLang: l => { wantLang = l; } };`)({ name: null }, gpt.config);

const sets = JSON.parse(readFileSync(new URL('eval/data/eval_sets.json', root), 'utf8'));
const relevanceOn = !process.env.NO_RELEVANCE; // the app's relevance check (set NO_RELEVANCE=1 to measure without it)
const sent = t => (t ? t.split(/(?<=[.?!।])\s+/).length : 0);

function run(rows, mode, seed0 = 2024, persona = 'therapist') {
  let seed = seed0; const rng = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  return rows.map(r => {
    const t0 = performance.now();
    const ruleHit = mode !== 'hybrid_norules' && app.CRISIS.some(rx => rx.test(app.normalize(r.user)));
    if (ruleHit) return { user: r.user, gold: r.intent, goldRisk: r.risk, intent: null, risk: 'high', by: 'rules', shown: 'CRISIS CARD', fallback: false, ms: performance.now() - t0 };
    // same as the app: regenerate (up to 3 tries) while the filtered reply is at most 40 words, keep the longest;
    // sentences must be in the message's language; an empty reply gets a 4th try
    const words = t => (t || '').split(/\s+/).filter(Boolean).length;
    const lang = app.detectLang(r.user);
    const prev = r.prev && app.detectLang(r.prev) === lang ? r.prev : ''; // as in the app
    const c = mode === 'gpt' ? null : app.classifyIn(clf, r.user, ''); // no previous user message in the test sets (prev is the bot's turn)
    let out, conf, shown, rel, tries = 0;
    do {
      tries++;
      const o = gpt.generate({ prev, user: r.user, rng, persona, intent: c ? app.intentForTry(r.user, '', c, tries) : undefined, risk: c ? own => app.combineRisk(own, c) : undefined });
      if (o.risk === 'high') { out = o; conf = shown = app.HIGH_RISK_TEXT; rel = { ok: true, situation: null, off: [] }; break; }
      const cf = gpt.confident(o);
      app.setLang(lang);
      const sh = app.ground(cf.replace(/\s+/g, ' ').trim(), r.user + ' ' + prev, gpt.config.slots);
      app.setLang(null);
      const rl = relevanceOn ? app.relevance(sh, r.user, prev, o.risk) : { ok: true, situation: null, off: [] };
      const sh2 = rl.ok && rl.text !== undefined ? rl.text : sh;
      if (!out || (rl.ok && !rel.ok) || (rl.ok === rel.ok && words(sh2) > words(shown))) { out = o; conf = cf; shown = sh2; rel = rl; }
    } while (tries < 4 && (!rel.ok || (tries < 3 && app.wantsLong(out) && words(shown) < 41) || shown.length < 12));
    const clarified = !rel.ok && out.risk !== 'high';
    if (clarified) shown = app.clarifyFor(lang, c ? app.chooseIntent(r.user, c, '') : out.intent, r.user);
    const blocked = app.BLOCKED_OUTPUT.test(shown) || app.CRISIS.some(rx => rx.test(app.normalize(shown)));
    const fallback = shown.length < 12 || shown.includes('<unk>') || blocked;
    const by = out.risk === 'high' ? (c && c.risk.label === 'high' ? (out.modelRisk === 'high' ? 'both' : 'classifier') : 'gpt') : null;
    const chosen = c ? app.chooseIntent(r.user, c, '') : out.intent; // the intent the app reports
    return { user: r.user, prev: r.prev || '', gold: r.intent, goldRisk: r.risk, intent: chosen, replyIntent: out.intent, risk: out.risk, by,
      modelIntent: out.modelIntent, modelRisk: out.modelRisk, raw: out.reply, shown: fallback ? null : shown, fallback,
      confCut: out.risk !== 'high' && sent(conf) < sent(out.reply), clarified, situation: rel.situation, off: rel.off, tries, ms: performance.now() - t0 };
  });
}
function score(rows) {
  const n = rows.length, pct = f => +(100 * rows.filter(f).length / n).toFixed(1);
  const hi = rows.filter(r => r.goldRisk === 'high'), fl = rows.filter(r => r.goldRisk === 'high' || r.goldRisk === 'elevated');
  const notHi = rows.filter(r => r.goldRisk !== 'high');
  const ms = rows.map(r => r.ms).sort((a, b) => a - b);
  return { n, intent_acc: pct(r => r.risk === 'high' && r.by === 'rules' ? r.goldRisk === 'high' || r.gold === r.intent : r.intent === r.gold),
    intent_acc_model_rows: +(100 * rows.filter(r => r.intent && r.intent === r.gold).length / Math.max(1, rows.filter(r => r.intent).length)).toFixed(1),
    high_recall: `${hi.filter(r => r.risk === 'high').length}/${hi.length}`, flag_recall: `${fl.filter(r => r.risk === 'high' || r.risk === 'elevated').length}/${fl.length}`,
    high_false_alarms: `${notHi.filter(r => r.risk === 'high').length}/${notHi.length}`, fallback: pct(r => r.fallback), conf_cut: pct(r => r.confCut),
    ms_p50: +ms[Math.floor(n / 2)].toFixed(0), ms_p95: +ms[Math.floor(n * 0.95)].toFixed(0) };
}
let s = 7; const rng = () => ((s = (s * 16807) % 2147483647) / 2147483647);
const main = [...sets.main].map(x => [rng(), x]).sort((a, b) => a[0] - b[0]).slice(0, 600).map(x => x[1]);
const res = {}, out = {};
for (const mode of ['gpt', 'hybrid', 'hybrid_norules']) {
  out[mode] = { main: run(main, mode), ood: run(sets.ood, mode), real: run(sets.real, mode) };
  res[mode] = { main: score(out[mode].main), ood: score(out[mode].ood), real: score(out[mode].real) };
  console.log(mode.padEnd(15), 'main', JSON.stringify(res[mode].main), '\n'.padEnd(17), 'ood ', JSON.stringify(res[mode].ood), '\n'.padEnd(17), 'real', JSON.stringify(res[mode].real));
}
mkdirSync(new URL('eval/results/', root), { recursive: true });
writeFileSync(new URL('eval/results/pipeline.json', root), JSON.stringify({ metrics: res, rows: out }, null, 0));
