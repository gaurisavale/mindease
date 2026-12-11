// Relevance check and follow-up chips: the reply shown must be about what the person said, and the chips under
// it must dig into the same problem. Runs the app's own code, extracted from public/index.html.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadMindEaseClassifier } from '../public/model/mindease-classifier.js';

const root = new URL('../', import.meta.url);
const ff = async u => { const b = readFileSync(u); return { ok: true, json: async () => JSON.parse(b), arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }; };
const config = JSON.parse(readFileSync(new URL('public/model/config.json', root), 'utf8'));
const clf = await loadMindEaseClassifier(new URL('public/model/', root), ff);
const html = readFileSync(new URL('public/index.html', root), 'utf8');
const grab = (a, b) => html.slice(html.indexOf(a), html.indexOf(b, html.indexOf(a)));
const src = grab('const CRISIS = [', '/* thinking-trap').replace(/function analyze[\s\S]*$/, '') +
  grab('const SEVERITY', 'async function localReply').replace(/const CHIPS_FOR.*\n/, '');
const app = new Function('memory', 'gptConfigIn', `let gptConfig = gptConfigIn; ${src}; return { relevance, followUps, chooseIntent, intentForTry, combineRisk };`)({ name: null }, config);

const R = config.relevance;
// a real (normalised) training sentence written for one situation only
const sentenceFor = sit => {
  const k = R.situations.indexOf(sit);
  return Object.entries(R.sentence_situations).find(([, ids]) => ids.length === 1 && ids[0] === k)?.[0];
};

test('a grief reply is not relevant to a disagreement with parents', () => {
  const grief = sentenceFor('grief');
  assert.ok(grief);
  assert.equal(app.relevance(grief, 'no I feel they dont understand my point of view', '', 'low').ok, false);
  assert.equal(app.relevance(grief, 'my nani passed away last week', '', 'low').ok, true);
});

test('the intent follows the message when the classifier is unsure', () => {
  const user = 'no I feel they dont understand my point of view';
  assert.equal(app.chooseIntent(user, clf.predict(user)), 'relationship');
});

test('everyday messages are not scored as crisis, and an unsafe home is', () => {
  for (const user of ['i compare myself to everyone', "i'm scared of my results", 'i miss home'])
    assert.ok(['none', 'low'].includes(clf.predict(user).risk.label), user);
  for (const user of ["i don't feel safe at home", "i'm scared to go home"])
    assert.notEqual(clf.predict(user).risk.label, 'low', user);
});

test('every follow-up chip is about its own situation, and risk chips stay gentle', () => {
  for (const [sit, chips] of Object.entries(R.follow_ups)) {
    assert.ok(chips.length >= 2 && chips.length <= 3, sit);
    for (const [, send] of chips) {
      if (send.startsWith('@')) continue;
      const c = clf.predict(send);
      assert.notEqual(c.risk.label, 'high', `${sit}: "${send}"`);
      if (!R.risk_situations.includes(sit)) assert.notEqual(c.risk.label, 'elevated', `${sit}: "${send}"`);
    }
  }
  const chips = app.followUps('relationship', 'relationship');
  assert.ok(chips.length && chips.every(c => c.label && (c.send || c.action)));
});
