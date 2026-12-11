"""Export the trained model for the browser.

Writes public/model/:
  weights.bin     2-D matrices as int8 with one float32 scale per row; LayerNorm and biases as float32
  config.json     architecture, tensor table (offsets into weights.bin), labels, test metrics
  tokenizer.json  BPE vocabulary and merges

and test/fixtures/gpt-parity.json: greedy generations from the *quantized* weights in PyTorch,
which the JavaScript test must reproduce token for token.

    python model/export.py
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import torch

import re

from build_dataset import SIT
from build_dataset import S as SLOTS
from tokenizer import BPE, INTENTS, RISKS, PERSONAS, AGES
from train import ART, DATA, GPT, encode_row, evaluate, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "public", "model")
FIXTURE = os.path.join(ROOT, "test", "fixtures", "gpt-parity.json")

PARITY_PROMPTS = [
    {"user": "i have exams next week and i haven't started"},
    {"user": "I can't sleep, my mind keeps racing"},
    {"user": "my best friend is ignoring me"},
    {"user": "bahut stress hai yaar"},
    {"user": "hi, i'm Riya"},
    {"prev": "Want me to guide you through a slow breath?", "user": "yes please"},
    {"user": "i feel so lonely in my hostel", "persona": "friend"},
    {"user": "i have exams next week and i haven't started", "persona": "coach"},
    {"user": "my parents keep comparing me to my cousin", "persona": "elder"},
    {"user": "i can't stop overthinking everything", "persona": "sibling", "age": "teen"},
    {"user": "my partner hits me", "persona": "friend", "age": "teen"},
    {"user": "i feel guilty about what i said to my friend", "persona": "listener"},
]


def quantize_(model):
    """Round-trip every 2-D weight through int8 so PyTorch evaluates exactly what the browser runs."""
    tables = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            if p.dim() == 2:
                w = p.float().numpy()
                scale = np.maximum(np.abs(w).max(axis=1), 1e-8) / 127.0
                q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
                tables[name] = (q, scale.astype(np.float32))
                p.copy_(torch.from_numpy(q.astype(np.float32) * scale[:, None]))
    return tables


@torch.no_grad()
def greedy(model, tok, prompt, max_new=180):
    sp = tok.id
    seq, n = encode_row(tok, {**prompt, "intent": "greeting", "risk": "none", "reply": ""}, model.block)
    ids = seq[:n]  # up to and including <bot>
    intent_ids = [sp[f"<i:{i}>"] for i in INTENTS]
    risk_ids = [sp[f"<r:{r}>"] for r in RISKS]
    out = []
    for step in range(max_new):
        logits = model(torch.tensor([ids[-model.block:]]))[0, -1]
        if step == 0:
            nxt = intent_ids[int(logits[intent_ids].argmax())]
        elif step == 1:
            nxt = risk_ids[int(logits[risk_ids].argmax())]
        else:
            logits[: sp["<end>"]] = -1e9          # no specials except <end>
            logits[sp["<end>"] + 1: sp["<end>"] + 1 + len(INTENTS) + len(RISKS)] = -1e9  # no tags in the reply
            reply = out[2:]
            n = 4  # no repeated 4-grams, same rule as the browser
            if len(reply) >= n - 1:
                tail = reply[-(n - 1):]
                for i in range(len(reply) - n + 1):
                    if reply[i:i + n - 1] == tail:
                        logits[reply[i + n - 1]] = -1e9
            nxt = int(logits.argmax())
        ids.append(nxt)
        out.append(nxt)
        if nxt == sp["<end>"]:
            break
    return out



# ---- vetted sentences: (value, slot) pairs, longest first; the app applies them in exactly this order
NORM = sorted(([v, k] for k, vs in SLOTS.items() for v in vs), key=lambda x: (-len(x[0]), x[0], x[1]))


def norm_sentence(t):
    for v, k in NORM:
        t = re.sub(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", "{" + k + "}", t)
    return t.strip()


def vetted_bank():
    """Normalised sentence -> languages it was written for (en, hi = Hinglish, dev = Hindi, mr = Marathi)."""
    out = {}
    with open(os.path.join(DATA, "train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for x in re.split(r"(?<=[.?!।])\s+", r["reply"]):
                if x.strip():
                    out.setdefault(norm_sentence(x), set()).add(r["lang"])
    return out


def relevance_config():
    """Which situations each shown sentence was written for, plus the rules in relevance.py."""
    from relevance import TRIGGERS, RISK_SITUATIONS, CLARIFY, FOLLOW_UPS, GENERAL
    owners = {}
    with open(os.path.join(DATA, "train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            sit = "follow" if r["situation"].startswith("follow_") else r["situation"]
            for x in re.split(r"(?<=[.?!।])\s+", r["reply"]):
                if x.strip():
                    owners.setdefault(norm_sentence(x), set()).add(sit)
    names = sorted({s for v in owners.values() for s in v})
    idx = {n: i for i, n in enumerate(names)}
    from build_dataset import SIT
    tags = {n: (SIT[n]["tag"] if n in SIT else None) for n in names}
    return {"situations": names, "situation_tags": tags,
            "sentence_situations": {k: sorted(idx[s] for s in v) for k, v in owners.items()},
            "triggers": TRIGGERS, "general": GENERAL, "risk_situations": RISK_SITUATIONS, "clarify": CLARIFY,
            "follow_ups": {k: [[a, b] for a, b in v] for k, v in FOLLOW_UPS.items()}}


def vetted_sentences():
    return sorted(vetted_bank())


def vetted_langs():
    bank = vetted_bank()
    return [",".join(sorted(bank[k])) for k in sorted(bank)]


def main():
    ck = torch.load(os.path.join(ART, "mindease_gpt.pt"))
    cfg = ck["cfg"]
    model = GPT(**{**cfg, "dropout": 0.0})
    model.load_state_dict(ck["state"])
    model.eval()
    tok = BPE.load(os.path.join(ART, "tokenizer.json"))
    tables = quantize_(model)

    # tensor table in a fixed order the JS reads
    os.makedirs(OUT, exist_ok=True)
    blob = bytearray()
    entries = []
    for name, p in model.state_dict().items():
        if name in tables:
            q, scale = tables[name]
            entries.append({"name": name, "shape": list(q.shape), "dtype": "int8", "offset": len(blob)})
            blob += q.tobytes()
            while len(blob) % 4:
                blob += b"\0"
            entries[-1]["scale_offset"] = len(blob)
            blob += scale.tobytes()
        else:
            a = p.float().numpy().astype(np.float32)
            while len(blob) % 4:
                blob += b"\0"
            entries.append({"name": name, "shape": list(a.shape), "dtype": "float32", "offset": len(blob)})
            blob += a.tobytes()
    with open(os.path.join(OUT, "weights.bin"), "wb") as fh:
        fh.write(blob)

    # metrics of the quantized model on the held-out test set
    test = evaluate(model, tok, load("test"), cfg["block"])
    with open(os.path.join(ART, "metrics.json")) as fh:
        metrics = json.load(fh)
    metrics["test_quantized"] = test
    with open(os.path.join(ART, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)

    config = {"relevance": relevance_config(), "name": "MindEase-GPT", "params": metrics["params"], "cfg": cfg, "tensors": entries,
              "intents": INTENTS, "risks": RISKS, "personas": PERSONAS, "ages": AGES, "bytes": len(blob),
              "test": {k: round(test[k], 4) for k in ("loss", "ppl", "intent_acc", "risk_acc")},
              "train_examples": metrics["train_examples"],
              # specifics the model may mention; the app drops any it uses that the person never said
              "slots": {k: SLOTS[k] for k in ("name", "subject", "exam", "when", "person", "place")},
              # Devanagari sentences MindEase wrote in training; the app only shows Devanagari sentences from this list
              "devanagari_sentences": sorted({x.strip() for spec in SIT.values() for key in ("dev_r", "mr_r")
                                              for r in spec.get(key, []) for x in re.split(r"(?<=[.?!।])\s+", r) if x.strip()}),
              # every sentence written for the training replies, with specifics (names, subjects, exams...) replaced by
              # {slot}; the app shows a generated sentence only if its normalised form is in this list
              "norm_values": NORM,
              "vetted_sentences": vetted_sentences(),
              "vetted_langs": vetted_langs()}
    with open(os.path.join(OUT, "config.json"), "w") as fh:
        json.dump(config, fh, indent=1)
    shutil.copy(os.path.join(ART, "tokenizer.json"), os.path.join(OUT, "tokenizer.json"))

    fixtures = []
    for p in PARITY_PROMPTS:
        out = greedy(model, tok, p)
        fixtures.append({**p, "ids": out, "text": tok.decode(out), "intent": tok.vocab[out[0]], "risk": tok.vocab[out[1]]})
        print(f"{p.get('prev', '')[:30]:30s} | {p['user']:45s} -> {tok.vocab[out[0]]} {tok.vocab[out[1]]} {tok.decode(out)}")
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8") as fh:
        json.dump(fixtures, fh, ensure_ascii=False, indent=1)
    print(f"weights.bin {len(blob) / 1e6:.2f} MB; quantized test intent {test['intent_acc']:.3f} risk {test['risk_acc']:.3f} ppl {test['ppl']:.2f}")


if __name__ == "__main__":
    main()
