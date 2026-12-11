// Follow-up chips: send every chip message through the shipped pipeline as a new conversation.
//   node eval/probe.mjs '[{"user":"...","prev":"..."}]' [persona]
// (copied from of the pipeline that ships in public/index.html, run in Node with the same code:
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
const app = new Function('memory', 'gptConfigIn', `let gptConfig = gptConfigIn; ${src}; return { CRISIS, normalize, BLOCKED_OUTPUT, HIGH_RISK_TEXT, ground, maxRisk, combineRisk, wantsLong, relevance, clarifyFor, followUps, chooseIntent, intentForTry, classifyIn, supportedIntents, detectLang, setLang: l => { wantLang = l; } };`)({ name: null }, gpt.config);

const relevanceOn = !process.env.NO_RELEVANCE;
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

const R = gpt.config.relevance;
const tagOf = s => R.situation_tags[s];
const chips = Object.entries(R.follow_ups).flatMap(([sit, list]) => list.filter(([, send]) => !send.startsWith('@')).map(([label, send]) => ({ sit, label, user: send })));
const uniq = [...new Map(chips.map(c => [c.user, c])).values()];
const res = run(uniq.map(c => ({ user: c.user, intent: '', risk: 'low', prev: '' })), 'hybrid', 7, 'therapist');
const rows = res.map((r, i) => ({ ...uniq[i], situation: r.situation, clarified: r.clarified, risk: r.risk, intent: r.intent,
  sameIntent: !r.clarified && r.risk !== 'high' && !!r.situation && tagOf(r.situation) === tagOf(uniq[i].sit), sameSituation: r.situation === uniq[i].sit }));
const pct = k => +(100 * rows.filter(r => r[k]).length / rows.length).toFixed(1);
const summary = { n: rows.length, same_intent_pct: pct('sameIntent'), same_situation_pct: pct('sameSituation'), clarified_pct: pct('clarified'), high: rows.filter(r => r.risk === 'high').length };
console.log(summary);
for (const r of rows.filter(r => !r.sameIntent)) console.log(' ', r.sit, '|', r.user, '->', r.situation, r.clarified ? '(clarified)' : '', r.risk);
writeFileSync(new URL('eval/results/chips.json', root), JSON.stringify({ summary, rows }, null, 1));
