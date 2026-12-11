"""Length and style adherence per reply style (reads eval/results/personas.json).

A sentence is 'style-specific' if, in the training replies, it only ever appears in one style. A reply
'follows its style' when it contains no sentence specific to a different style (therapist-style has no
sentences of its own, so for it this means no other style leaked in). Listener replies should contain no
technique (no sentence from a situation's act list or a coach plan)."""
import json, os, re, sys, statistics as st
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'model'))
from export import norm_sentence
from build_dataset import SIT
split = lambda t: [x for x in re.split(r"(?<=[.?!।])\s+", t or '') if x.strip()]
owner = defaultdict(set)
for line in open(os.path.join(ROOT, 'model', 'data', 'train.jsonl')):
    r = json.loads(line)
    if r['lang'] == 'en' and not r['situation'].startswith('follow_'):
        for x in split(r['reply']): owner[norm_sentence(x)].add(r.get('persona', 'therapist'))
from personas import COACH_PLAN
# age-specific sentences, recognised the same way as the app's filter (AGE_ONLY in public/index.html):
# teen = parents / teachers / school counsellors / 1098, adult = college counsellors
AGE_RX = {'teen': re.compile(r"1098|school counsellor|a parent, a teacher|parent or a teacher|at home or at school|18 se chhote|parent, teacher|bharose ke teacher|bharose ke bade", re.I),
          'adult': re.compile(r"college counsellor|talking to a counsellor is a normal", re.I)}
acts = {norm_sentence(a.split('::', 1)[-1]) for s in SIT.values() for a in s.get('en_act', [])}
acts |= {norm_sentence(x) for plan in COACH_PLAN.values() for t in plan for x in split(t)}
data = json.load(open(os.path.join(HERE, 'results', 'personas.json')))
res = {}
for p, rows in data.items():
    every = [r for r in rows if r.get('shown')]
    shown = [r for r in every if not r.get('clarified')]  # clarifying questions are counted separately
    words = [len(r['shown'].split()) for r in shown]
    follows = advice = 0
    age_n = {'teen': 0, 'adult': 0}; age_own = {'teen': 0, 'adult': 0}; age_wrong = 0; raw_wrong = 0
    for r in shown:
        owners = [owner.get(norm_sentence(x)) for x in split(r['shown'])]
        specific = [o for o in owners if o and len(o) == 1]
        follows += all(o == {p} for o in specific)
        advice += any(norm_sentence(x) in acts for x in split(r['shown']))
        a = r.get('age', 'adult'); other = 'adult' if a == 'teen' else 'teen'
        age_n[a] += 1; age_own[a] += bool(AGE_RX[a].search(r['shown'])); age_wrong += bool(AGE_RX[other].search(r['shown']))
        raw_wrong += bool(AGE_RX[other].search(r.get('raw') or ''))  # before the app's age filter
    res[p] = {'n': len(every), 'clarified_pct': round(100 * (len(every) - len(shown)) / len(every), 1), 'n_replies': len(shown), 'words_median': st.median(words), 'words_p10': sorted(words)[len(words) // 10],
              'over_40_words_pct': round(100 * sum(w > 40 for w in words) / len(words), 1),
              'follows_style_pct': round(100 * follows / len(shown), 1), 'gives_technique_pct': round(100 * advice / len(shown), 1),
              'age_support_teen_pct': round(100 * age_own['teen'] / max(1, age_n['teen']), 1), 'age_support_adult_pct': round(100 * age_own['adult'] / max(1, age_n['adult']), 1),
              'other_age_sentence_pct': round(100 * age_wrong / len(shown), 1), 'other_age_sentence_raw_pct': round(100 * raw_wrong / len(shown), 1)}
    print(p, res[p])
json.dump(res, open(os.path.join(HERE, 'results', 'persona_metrics.json'), 'w'), indent=1)
