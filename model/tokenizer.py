"""Byte-pair-encoding tokenizer trained on the MindEase corpus.

Works on Unicode characters (not bytes), so Devanagari and Latin text share one
vocabulary. The browser re-implements `encode` exactly (public/model/mindease-gpt.js).
"""
from __future__ import annotations

import json
from collections import Counter

import regex

# Same pattern as the JavaScript side: words (with apostrophes), numbers, punctuation runs, spaces.
PRETOKEN = regex.compile(r" ?[\p{L}\p{M}']+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+")
SPECIAL = ["<pad>", "<unk>", "<prev>", "<user>", "<bot>", "<end>"]
INTENTS = ["greeting", "anxiety", "stress", "academic", "sleep", "sad", "lonely", "anger", "relationship",
           "selfesteem", "positive", "thanks", "bye", "help", "talk"]
RISKS = ["none", "low", "elevated", "high"]
PERSONAS = ["therapist", "friend", "sibling", "elder", "coach", "listener"]  # reply styles, see personas.py
AGES = ["teen", "adult"]  # age group chosen in the app
TAGS = [f"<i:{i}>" for i in INTENTS] + [f"<r:{r}>" for r in RISKS] + [f"<p:{p}>" for p in PERSONAS] + [f"<a:{a}>" for a in AGES]


class BPE:
    def __init__(self, vocab: list[str], merges: list[tuple[str, str]]):
        self.vocab = vocab
        self.id = {t: i for i, t in enumerate(vocab)}
        self.rank = {m: i for i, m in enumerate(merges)}
        self.merges = merges
        self.cache: dict[str, list[int]] = {}

    # ---------- training ----------
    @classmethod
    def train(cls, texts: list[str], vocab_size: int) -> "BPE":
        words = Counter()
        for t in texts:
            for w in PRETOKEN.findall(t):
                words[w] += 1
        chars = Counter()
        for w, n in words.items():  # weight by frequency: '-' is rare as a word but common as a character
            for c in w:
                chars[c] += n
        base = sorted(c for c, n in chars.items() if n >= 2)
        vocab = SPECIAL + TAGS + base
        seqs = {w: list(w) for w in words}
        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size:
            pairs = Counter()
            for w, n in words.items():
                s = seqs[w]
                for a, b in zip(s, s[1:]):
                    pairs[(a, b)] += n
            if not pairs:
                break
            (a, b), n = pairs.most_common(1)[0]
            if n < 2:
                break
            merges.append((a, b))
            vocab.append(a + b)
            for w in words:
                s = seqs[w]
                if len(s) < 2:
                    continue
                i, out = 0, []
                while i < len(s):
                    if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                seqs[w] = out
        return cls(vocab, merges)

    # ---------- use ----------
    def _word(self, w: str) -> list[int]:
        if w in self.cache:
            return self.cache[w]
        s = list(w)
        while len(s) > 1:
            best, bi = None, -1
            for i in range(len(s) - 1):
                r = self.rank.get((s[i], s[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            s = s[:bi] + [s[bi] + s[bi + 1]] + s[bi + 2:]
        ids = [self.id.get(p, 1) for p in s]
        self.cache[w] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for w in PRETOKEN.findall(text):
            out.extend(self._word(w))
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIAL) + len(TAGS))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"special": SPECIAL, "tags": TAGS, "vocab": self.vocab, "merges": [list(m) for m in self.merges]}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPE":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(d["vocab"], [tuple(m) for m in d["merges"]])
