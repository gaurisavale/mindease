"""Train MindEase-GPT: a small decoder-only transformer, from scratch, on the MindEase corpus.

    python model/build_dataset.py
    python model/train.py              # about 20-40 minutes on a laptop CPU
    python model/export.py             # writes public/model/ for the browser

Sequence layout (loss is computed only on the bot's part):
    <p:style> <a:age> [<prev> previous bot reply] <user> message <bot> <i:intent> <r:risk> reply <end>
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import BPE, INTENTS, RISKS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR") or os.path.join(HERE, "data")
ART = os.environ.get("ART_DIR") or os.path.join(HERE, "artifacts")
TEST_DATA = os.environ.get("TEST_DIR") or os.path.join(HERE, "data")  # ablations are all scored on the standard test set

CFG = dict(vocab_size=1400, block=320, n_layer=4, n_head=4, d=160, dropout=0.1)
TRAIN = dict(batch=48, steps=int(os.environ.get("STEPS", 4500)), lr=3e-3, min_lr=2e-4, warmup=150, wd=0.05, seed=1337,
             eval_every=500)


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        h = self.n_head
        q, k, v = (t.view(B, T, h, C // h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        x = x + self.drop(self.fc2(F.gelu(self.fc(self.ln2(x)), approximate="tanh")))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block, n_layer, n_head, d, dropout):
        super().__init__()
        self.block = block
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("fc2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.T  # weight tying


# ---------------------------------------------------------------- data
def encode_row(tok: BPE, r: dict, block: int):
    sp = tok.id
    ctx = []
    if r.get("prev"):
        ctx = [sp["<prev>"]] + tok.encode(" " + r["prev"])
    user = [sp["<user>"]] + tok.encode(" " + r["user"])[:48]
    target = [sp["<bot>"], sp[f"<i:{r['intent']}>"], sp[f"<r:{r['risk']}>"]] + tok.encode(" " + r["reply"]) + [sp["<end>"]]
    style = [sp[f"<p:{r.get('persona') or 'therapist'}>"], sp[f"<a:{r.get('age') or 'adult'}>"]]  # style and age group chosen in the app
    room = block - len(style) - len(user) - len(target)
    if room < 0:
        target = target[: block - len(style) - len(user) - 1] + [sp["<end>"]]
        room = 0
    ctx = ctx[-room:] if room else []
    seq = style + ctx + user + target
    n_prompt = len(style) + len(ctx) + len(user) + 1  # predictions start after <bot>
    return seq, n_prompt


def batches(rows, bs, pad, rng):
    while True:
        rng.shuffle(rows)
        for i in range(0, len(rows) - bs + 1, bs):
            chunk = rows[i:i + bs]
            T = max(len(s) for s, _ in chunk)
            x = torch.full((bs, T), pad, dtype=torch.long)
            y = torch.full((bs, T), -100, dtype=torch.long)
            for j, (s, n_prompt) in enumerate(chunk):
                t = torch.tensor(s)
                x[j, :len(s)] = t
                y[j, n_prompt - 1:len(s) - 1] = t[n_prompt:]
            yield x, y


def load(name):
    with open(os.path.join(TEST_DATA if name == "test" else DATA, f"{name}.jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


@torch.no_grad()
def evaluate(model, tok, rows, block, limit=None):
    """Loss on replies, plus intent and risk accuracy from the model's first two generated tokens."""
    model.eval()
    sp = tok.id
    intent_ids = torch.tensor([sp[f"<i:{i}>"] for i in INTENTS])
    risk_ids = torch.tensor([sp[f"<r:{r}>"] for r in RISKS])
    rows = rows[:limit] if limit else rows
    tot_loss = tot_tok = ok_i = ok_r = 0
    per_intent, uniq = {}, {}
    for i in range(0, len(rows), 128):
        chunk = [encode_row(tok, r, block) for r in rows[i:i + 128]]
        T = max(len(s) for s, _ in chunk)
        x = torch.full((len(chunk), T), sp["<pad>"], dtype=torch.long)
        y = torch.full((len(chunk), T), -100, dtype=torch.long)
        for j, (s, n) in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s)
            y[j, n - 1:len(s) - 1] = torch.tensor(s[n:])
        logits = model(x)
        tot_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        tot_tok += (y != -100).sum().item()
        for j, (s, n) in enumerate(chunk):
            r = rows[i + j]
            pi = INTENTS[logits[j, n - 1, intent_ids].argmax().item()]
            pr = RISKS[logits[j, n, risk_ids].argmax().item()]  # teacher-forced on the true intent
            ok_i += pi == r["intent"]
            ok_r += pr == r["risk"]
            uniq[(r["user"].lower().strip(" .!?"), r.get("prev", ""))] = pi == r["intent"]
            d = per_intent.setdefault(r["intent"], [0, 0])
            d[0] += pi == r["intent"]
            d[1] += 1
    model.train()
    n = len(rows)
    return {"loss": tot_loss / tot_tok, "ppl": math.exp(tot_loss / tot_tok), "intent_acc": ok_i / n, "risk_acc": ok_r / n,
            "intent_acc_unique": sum(uniq.values()) / len(uniq), "unique_messages": len(uniq),
            "per_intent": {k: round(a / b, 3) for k, (a, b) in sorted(per_intent.items())}}


def main():
    torch.manual_seed(TRAIN["seed"])
    rng = random.Random(TRAIN["seed"])
    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs(ART, exist_ok=True)
    train_rows, val_rows, test_rows = load("train"), load("val"), load("test")

    texts = [r["user"] for r in train_rows] + [r["reply"] for r in train_rows] + [r.get("prev", "") for r in train_rows]
    tok = BPE.train([" " + t for t in texts], CFG["vocab_size"])
    tok.save(os.path.join(ART, "tokenizer.json"))
    CFG["vocab_size"] = len(tok.vocab)
    enc = [encode_row(tok, r, CFG["block"]) for r in train_rows]
    print(f"tokenizer: {len(tok.vocab)} tokens; mean sequence {sum(len(s) for s, _ in enc) / len(enc):.0f} tokens")

    model = GPT(**CFG)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params / 1e6:.2f}M parameters, {CFG}")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": TRAIN["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=TRAIN["lr"], betas=(0.9, 0.98))
    it = batches(enc, TRAIN["batch"], tok.id["<pad>"], rng)
    t0 = time.time()
    log = []
    for step in range(1, TRAIN["steps"] + 1):
        if step < TRAIN["warmup"]:
            lr = TRAIN["lr"] * step / TRAIN["warmup"]
        else:
            p = (step - TRAIN["warmup"]) / max(1, TRAIN["steps"] - TRAIN["warmup"])
            lr = TRAIN["min_lr"] + 0.5 * (TRAIN["lr"] - TRAIN["min_lr"]) * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = next(it)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}  lr {lr:.2e}  {time.time() - t0:.0f}s", flush=True)
        if step % TRAIN["eval_every"] == 0 or step == TRAIN["steps"]:
            v = evaluate(model, tok, val_rows, CFG["block"], limit=800)
            log.append({"step": step, "train_loss": loss.item(), **{k: v[k] for k in ("loss", "intent_acc", "risk_acc")}})
            print(f"  val loss {v['loss']:.3f}  intent {v['intent_acc']:.3f}  risk {v['risk_acc']:.3f}", flush=True)
            torch.save({"cfg": CFG, "state": model.state_dict()}, os.path.join(ART, "mindease_gpt.pt"))

    test = evaluate(model, tok, test_rows, CFG["block"])
    print(f"TEST (held-out phrasings): loss {test['loss']:.3f} ppl {test['ppl']:.2f} intent {test['intent_acc']:.3f} "
          f"(unique messages {test['intent_acc_unique']:.3f} of {test['unique_messages']}) risk {test['risk_acc']:.3f}")
    with open(os.path.join(ART, "metrics.json"), "w") as fh:
        json.dump({"params": n_params, "config": CFG, "train": TRAIN, "train_examples": len(train_rows), "test_examples": len(test_rows),
                   "test": test, "curve": log, "minutes": round((time.time() - t0) / 60, 1)}, fh, indent=1)


if __name__ == "__main__":
    main()
