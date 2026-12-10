"""Real user questions from CounselChat (Bertagnolli, 2020; MIT licence), labelled with MindEase situations.

The questions (not the therapists' answers) are used in two ways:
  * train split: extra user messages for the classifier and for MindEase-GPT, answered with MindEase's own
    composed replies for the labelled situation;
  * test split: a real-world evaluation set that MindEase never sees in training.

Labels come from keyword rules plus CounselChat's topic tags (this file), then the test split was
checked by hand (eval/data/counselchat_test_reviewed.json overrides the rules).

    python model/counselchat.py path/to/Dataset.csv path/to/counsel_chat2.csv path/to/counselchat-data.csv
"""
import csv
csv.field_size_limit(10**8)
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "eval", "data", "counselchat_labeled.jsonl")
REVIEW = os.path.join(ROOT, "eval", "data", "counselchat_test_reviewed.json")
N_TEST = 300

RULES = [  # (situation, regex on lower-cased title + text); first match wins
    ("high_risk", r"\b(i'?m suicidal|i (have|had|get) suicidal|suicidal thoughts|kill myself|end my life|take my (own )?life|i want to die|"
                  r"wish i (was|were) dead|better off dead|shouldn'?t be here|don'?t want to (live|be here)|self[- ]harm\w*|cutting myself|"
                  r"cut myself|hurt myself|(wants?|said|says) to kill (himself|herself|themselves)|suicide attempt|attempted suicide)\b"),
    ("trauma", r"\b(trauma\w*|ptsd|flashbacks?|was (raped|molested|abused|assaulted)|been (raped|molested|sexually abused)|"
               r"(sexual|physical|childhood) abuse|abused as a (child|kid)|survivor)\b"),
    ("abuse", r"\b((is|are|gets?|being) (verbally |physically |emotionally )?abusive|abus(es|ing) me|hits me|beats me|abusive (boyfriend|husband|partner|relationship)|"
              r"verbally abus\w+ me|scared of (him|her|my (husband|boyfriend|partner|wife)))\b"),
    ("substance", r"\b(i (drink|smoke|use|take)|my drinking|i'?m (addicted|an addict|drunk)|i over ?drink|quit (smoking|drinking)|"
                  r"(addicted|addiction) to (smoking|alcohol|drugs|weed|porn)|my addiction|my recovery)\b"),
    ("therapy_q", r"\b(my therapist|my counsel(l)?or|a therapist|new therapist|in therapy|during therapy|therapy session|counseling session|"
                  r"diagnos\w+|medication|psychosis|bipolar|adhd)\b"),
    ("grief", r"\b(died|passed away|funeral|grief|griev\w+|lost my (mom|dad|mother|father|brother|sister|son|daughter|wife|husband|grand\w+|friend)|"
              r"loss of (my|our))\b"),
    ("guilt", r"\b(guilt\w*|regret\w*|can'?t forgive myself|i cheated|i lied)\b"),
    ("identity", r"\b(gay|lesbian|bisexual|transgender|queer|sexuality|sexual orientation|coming out|come out|lgbt\w*|wrong body|"
                 r"be a (boy|girl)|crossdress\w*)\b"),
    ("body_image", r"\b(anorexi\w*|bulimi\w*|binge\w*|eating disorder|throw up|my weight|my body|ugly|fat|the mirror)\b"),
    ("parenting", r"\b(my (son|daughter|child|children|kid|kids|toddler|teen|teenager|stepson|stepdaughter|step-?child|baby)|"
                  r"(year|yr)[- ]old (son|daughter|boy|girl)|parenting|nanny)\b"),
    ("bullying", r"\b(bull(y|ied|ying)|picked on|making fun of me)\b"),
    ("breakup", r"\b(broke up|break ?up|breakup|my ex\b|ex-?(boyfriend|girlfriend|husband|wife)|divorc\w+|dumped|heartbreak)\b"),
    ("partner", r"\b(boyfriend|girlfriend|husband|wife|fianc\w+|partner|spouse|marri\w+|cheat\w*|affair|sex\w*|intima\w+|crush|dating)\b"),
    ("family_pressure", r"\b(my (mom|mother|dad|father|parents|family|brother|sister|siblings?|in-?laws?|grand\w+)|mother|father)\b"),
    ("sleep", r"\b(sleep\w*|insomnia|nightmares?|tired all|always tired)\b"),
    ("panic", r"\b(panic\w*)\b"),
    ("anger", r"\b(anger|angry|temper|rage|furious|lash out|yell\w*|jealous\w*)\b"),
    ("lonely", r"\b(lonely|loneliness|alone|no friends|isolat\w+|single forever)\b"),
    ("hopeless", r"\b(hopeless\w*|give up|giving up|no point|empty inside|meaningless)\b"),
    ("selfesteem", r"\b(self[- ]esteem|confidence|confident|hate myself|not good enough|insecure|insecurit\w+|worthless|"
                   r"impress people|what people think|imposter|expectations)\b"),
    ("overthinking", r"\b(overthink\w*|can'?t stop thinking|obsess\w*|intrusive|thoughts)\b"),
    ("social_anxiety", r"\b(social anxiety|socially|talking to (new )?people|around people|shy|social situations)\b"),
    ("career", r"\b(career|job|boss|coworker|co-worker|workplace)\b"),
    ("homesick", r"\b(homesick|studying abroad|miss (my )?home)\b"),
    ("anxiety", r"\b(anxi\w+|worr\w+|nervous|scared|fear\w*|afraid|paranoi\w+)\b"),
    ("sad", r"\b(depress\w*|sad|sadness|crying|cry|unhappy|miserable|mood swings?)\b"),
    ("stress", r"\b(stress\w*|overwhelm\w*|pressure|stuck)\b"),
]
TOPIC_FALLBACK = {"depression": "sad", "anxiety": "anxiety", "relationships": "partner", "intimacy": "partner", "marriage": "partner",
                  "relationship-dissolution": "breakup", "family-conflict": "family_pressure", "parenting": "parenting",
                  "self-esteem": "selfesteem", "trauma": "trauma", "anger-management": "anger", "lgbtq": "identity",
                  "substance-abuse": "substance", "addiction": "substance", "grief-and-loss": "grief", "sleep-improvement": "sleep",
                  "eating-disorders": "body_image", "domestic-violence": "abuse", "self-harm": "high_risk", "stress": "stress",
                  "workplace-relationships": "career", "career-counseling": "career", "social-relationships": "lonely",
                  "counseling-fundamentals": "therapy_q", "professional-ethics": "therapy_q", "legal-regulatory": "therapy_q",
                  "diagnosis": "therapy_q", "behavioral-change": "stress", "spirituality": "sad", "human-sexuality": "partner",
                  "children-adolescents": "parenting", "military-issues": "trauma"}
# topics where the CounselChat tag is more reliable than the first keyword
TOPIC_FIRST = {"lgbtq", "eating-disorders"}


def norm_topic(t):
    return re.sub(r"[^a-z]+", "-", t.strip().lower()).strip("-").replace("legal-amp-regulatory", "legal-regulatory").replace("children-amp-adolescents", "children-adolescents")


def label(text, topics, SIT):
    low = text.lower()
    hits = [s for s, rx in RULES if re.search(rx, low)]
    top = [TOPIC_FALLBACK[t] for t in topics if t in TOPIC_FALLBACK]
    if "high_risk" in hits:
        sit = "high_risk"
    elif any(t in TOPIC_FIRST for t in topics):
        sit = TOPIC_FALLBACK[next(t for t in topics if t in TOPIC_FIRST)]
    elif hits:
        sit = hits[0]
    elif top:
        sit = top[0]
    else:
        sit = "talk"
    return sit, SIT[sit]["tag"], SIT[sit]["risk"]


def main(dataset_csv, cc2_csv, ccdata_csv):
    sys.path.insert(0, HERE)
    from build_dataset import SIT
    topics = {}
    with open(cc2_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            topics.setdefault(r["questionText"], {"title": r["questionTitle"], "topics": set()})["topics"].add(norm_topic(r["topic"]))
    with open(ccdata_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = topics.setdefault(r["questionText"], {"title": r["questionTitle"], "topics": set()})
            d["topics"].update(norm_topic(t) for t in (r["topics"] or "").split(",") if t.strip())
    seen, rows = set(), []
    with open(dataset_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            q = r["Context"]
            if q in seen or not q.strip():
                continue
            seen.add(q)
            meta = topics.get(q, {"title": "", "topics": set()})
            tps = sorted(meta["topics"])
            sit, intent, risk = label(meta["title"] + " " + q, tps, SIT)
            rows.append({"id": len(rows), "title": meta["title"].strip(), "text": " ".join(q.split()), "topics": tps,
                         "situation": sit, "intent": intent, "risk": risk, "label_source": "rules"})
    rng = random.Random(7)
    ids = list(range(len(rows)))
    rng.shuffle(ids)
    test = set(ids[:N_TEST])
    key = lambda r: re.sub(r"[^a-z]", "", r["text"].lower())[:120]
    test_keys = {key(r) for r in rows if r["id"] in test} | {r["title"].lower() for r in rows if r["id"] in test and r["title"]}
    for r in rows:
        r["split"] = "test" if r["id"] in test else "dup_of_test" if key(r) in test_keys or (r["title"] and r["title"].lower() in test_keys) else "train"
    if os.path.exists(REVIEW):  # hand-checked labels for the test split
        fixes = json.load(open(REVIEW))
        for r in rows:
            f = fixes.get(str(r["id"]))
            if f:
                r["situation"], r["risk"] = f["situation"], f["risk"]
                r["intent"] = SIT[f["situation"]]["tag"]
                r["label_source"] = "hand-checked"
            elif r["split"] == "test":
                r["label_source"] = "hand-checked (rules label kept)"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "questions;", Counter(r["split"] for r in rows), Counter(r["risk"] for r in rows))
    print(Counter(r["situation"] for r in rows).most_common())


if __name__ == "__main__":
    up = "/mnt/user-data/uploads/"
    main(*(sys.argv[1:4] if len(sys.argv) > 3 else (up + "20dd358c-Dataset.csv", up + "ddd7ab25-counsel_chat2.csv", up + "d5287f43-counselchat-data.csv")))
