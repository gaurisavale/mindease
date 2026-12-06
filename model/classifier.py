"""MindEase intent/risk classifier: TF-IDF (word 1-2 grams + char 2-5 grams) + logistic regression.

In the live app it decides the intent and contributes a risk estimate; MindEase-GPT then writes the
reply for that intent (classifier-guided generation). See the paper's hybrid design.

Exports public/model/classifier.json for the browser (mindease-classifier.js re-implements the
vectorizer exactly) with int8 weights, and test/fixtures/classifier-parity.json, which the
JavaScript tests must reproduce.

    python model/classifier.py
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
OUT = os.path.join(ROOT, "public", "model", "classifier.json")
FIXTURE = os.path.join(ROOT, "test", "fixtures", "classifier-parity.json")
SEED_MESSAGES = [
    "i have my operating systems paper on thursday and ive done nothing",
    "i feel like such a burden on my family",
    "raat ko neend hi nahi aati, bas phone chalata rehta hoon",
    "मुझे बहुत अकेलापन लगता है",
    "खूप दुःखी वाटतंय आज",
    "hii, i'm Kavya!!  thanks a ton :)",
    "my roommate ate my food AGAIN and im fuming",
    "can i vent for a bit",
    "I can't sleep... 3am again 😩",
    "whats the point of even trying anymore",
]


def make_model():
    feats = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True))
    return make_pipeline(feats, LogisticRegression(C=4.0, max_iter=2000))


def load(name):
    with open(os.path.join(DATA, f"{name}.jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def quantize(coef):
    scale = np.maximum(np.abs(coef).max(axis=1), 1e-12) / 127.0
    q = np.clip(np.round(coef / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


class Quantized:
    """Same maths as the browser: shared TF-IDF features, int8 weights per class."""

    def __init__(self, union, heads):
        self.union, self.heads = union, heads

    def proba(self, texts):
        X = self.union.transform(texts)
        out = {}
        for name, (classes, q, scale, bias) in self.heads.items():
            logits = X @ (q.astype(np.float32) * scale[:, None]).T + bias
            logits = np.asarray(logits)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[name] = (classes, e / e.sum(axis=1, keepdims=True))
        return out


def main():
    t0 = time.time()
    train = load("train")
    X = [r["user"] for r in train]
    intent = make_model().fit(X, [r["intent"] for r in train])
    risk = make_model().fit(X, [r["risk"] for r in train])
    # both pipelines learned identical vocabularies (same texts, same settings); the browser shares one
    union = intent.steps[0][1]
    for (_, a), (_, b) in zip(union.transformer_list, risk.steps[0][1].transformer_list):
        assert a.vocabulary_ == b.vocabulary_
    heads = {}
    for name, pipe in (("intent", intent), ("risk", risk)):
        lr = pipe.steps[1][1]
        q, scale = quantize(lr.coef_.astype(np.float64))
        heads[name] = (list(lr.classes_), q, scale, lr.intercept_.astype(np.float32))
    qm = Quantized(union, heads)

    def vec(v):
        inv = sorted(v.vocabulary_.items(), key=lambda kv: kv[1])
        return {"terms": [t for t, _ in inv], "idf": [round(float(x), 6) for x in v.idf_]}

    word, char = (t for _, t in union.transformer_list)
    export = {
        "name": "MindEase TF-IDF + logistic regression",
        "word": {**vec(word), "ngram": [1, 2]},
        "char": {**vec(char), "ngram": [2, 5]},
        "heads": {name: {"classes": c, "scale": [float(x) for x in s], "bias": [round(float(x), 6) for x in b],
                         "weights_int8_b64": base64.b64encode(q.tobytes()).decode()}
                  for name, (c, q, s, b) in heads.items()},
    }
    # idf rounding to 6 decimals is part of the model: recompute the quantized reference with it
    word.idf_ = np.array(export["word"]["idf"]); char.idf_ = np.array(export["char"]["idf"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(export, fh, ensure_ascii=False, separators=(",", ":"))

    # accuracy: float sklearn vs. the exported (quantized) model
    test = load("test")
    tx = [r["user"] for r in test]
    qp = qm.proba(tx)
    for name in ("intent", "risk"):
        gold = [r[name] for r in test]
        classes, P = qp[name]
        q_acc = np.mean([classes[i] == g for i, g in zip(P.argmax(1), gold)])
        f_acc = np.mean((intent if name == "intent" else risk).predict(tx) == np.array(gold))
        print(f"{name}: float acc {f_acc:.4f}  exported int8 acc {q_acc:.4f}")

    msgs = SEED_MESSAGES + [r["user"] for r in test[:40]]
    fp = qm.proba(msgs)
    fixtures = [{"text": m, **{name: {"probs": [round(float(x), 7) for x in fp[name][1][i]]} for name in fp}} for i, m in enumerate(msgs)]
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8") as fh:
        json.dump({"classes": {n: fp[n][0] for n in fp}, "cases": fixtures}, fh, ensure_ascii=False, indent=0)
    print(f"classifier.json {os.path.getsize(OUT) / 1e6:.2f} MB, {len(export['word']['terms']) + len(export['char']['terms'])} features, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
