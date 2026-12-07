# MindEase

🔗 **Live app: [mindease-xqbz.vercel.app](https://mindease-xqbz.vercel.app)**

An AI mental wellness companion for teens and young adults. Replies come from **MindEase-GPT**, a small transformer language model trained from scratch for this project, which runs entirely in the browser: no server, no API key, and messages never leave the device. A deterministic safety layer runs before the model, every time.

**[Live demo →](https://mindease-xqbz.vercel.app/#chat)** · [On-device benchmark](https://mindease-xqbz.vercel.app/bench.html)

![MindEase demo: English, Hinglish and Marathi messages, airplane mode, crisis escalation and the pipeline inspector](docs/demo.gif)

*46-second demo ([MP4](docs/demo.mp4)). English, Hinglish and Marathi replies; then the network is switched off and the page reloaded, and the chat keeps working; then a crisis message goes straight to helplines. The dark badge is added by the recording script (`eval/demo/record_demo.py`): it counts every request the page makes to another server, from the browser's Resource Timing API. It stays at 0.*

## What it does

- **Its own language model, guided by a classifier.** MindEase-GPT (about 1.5M parameters) writes each reply. A TF-IDF + logistic-regression classifier (0.9 MB) picks the intent first and MindEase-GPT writes for that intent; the risk level is the higher of the two models' votes. This hybrid raised intent accuracy on unseen, real-style messages from 64% to 75%. Replies run about 40 words: what you said, why it happens, one technique, one question. Works in English, Hinglish, Hindi and Marathi. See [MindEase-GPT](#mindease-gpt-the-trained-model) below.
- **Works offline.** After the first visit, a service worker keeps the app and both models on the device, so the chat works in airplane mode. Fonts are self-hosted: the page makes no requests to other servers.
- **Crisis detection that doesn't depend on the model.** Regex rules for self-harm and suicide phrases, including indirect ones ("nobody would care if I disappeared", "I'm just a burden"), in English, Devanagari and Hinglish. They run in the browser (and again on the server for the API path). A match skips the model entirely and shows helplines.
- **Model as a second safety net.** Every reply carries a `risk` label. `elevated` attaches a helpline line; `high` replaces the generated text with a fixed message and the full helpline card, catching phrasing the rules miss.
- **Checks on generated text.** Only complete sentences the model was confident about are shown; details the person never mentioned (a different subject, "your mom" when they said dad, a made-up name) are removed; unsafe words are blocked. If nothing passes, the chat uses the rule-based reply.
- **Inspect pipeline.** A side panel shows each stage for the last message: tokens and sentiment, which crisis rule matched and on what words, the classifier's intent and risk probabilities, the tags MindEase-GPT would have chosen on its own, its raw output, and the pass/fail result of every output filter, with timings.
- **Guided CBT thought record.** A deterministic six-step flow with thinking-trap detection (catastrophising, labelling, all-or-nothing...) and a before/after belief score.
- **Six self-check assessments**, including the validated PHQ-9 and GAD-7, with severity bands and tailored suggestions. PHQ-9 item 9 triggers crisis resources.
- **Tools:** paced breathing (box, 4-7-8, 4-6), affirmations, and a journal stored only in the browser.

## Architecture

```mermaid
flowchart LR
  U[User message] --> B{Crisis rules}
  B -- match --> H[Helplines card]
  B -- no match --> R{Local router}
  R -- tool intent --> T[Breathing / thought record / journal]
  R -- conversation --> K[TF-IDF + LR classifier: intent, risk]
  K --> M[MindEase-GPT writes for that intent]
  M --> L{Risk = max of classifier, GPT}
  L -- high --> HR[Fixed safe message + helplines]
  L -- none/low/elevated --> C[Output checks: confidence, grounding, blocked words]
  C -- pass --> OK[Reply + suggestion chips]
  C -- fail --> F[Rule-based reply]
```

| Layer | File | Notes |
|---|---|---|
| Frontend | `public/index.html` | Single file, no build step. Router, chat, assessments, tools, inspector. |
| Model (browser) | `public/model/` | `mindease-gpt.js` (transformer inference in plain JavaScript), `weights.bin` (1.5 MB, int8), `tokenizer.json`, `config.json`; `mindease-classifier.js` + `classifier.json` (TF-IDF + LR, int8, 0.9 MB). |
| Model (training) | `model/` | Dataset builder, BPE tokenizer, PyTorch training, export, `classifier.py`. |
| Evaluation | `eval/` | `pipeline_eval.mjs` (end-to-end, held-out + out-of-distribution), `bench/` (browser benchmarks, hosted cost), `demo/` (records the demo). |
| Offline | `public/sw.js` | Service worker: app and models cached on the device. |
| Safety | `lib/safety.js` | Crisis patterns and helplines. Same rules as the browser copy. |
| Optional LLM API | `api/chat.js`, `lib/llm.js`, `lib/prompt.js` | The earlier hosted-LLM path, kept as an option (see below). |
| Dev server | `scripts/dev.js` | Serves `public/` and the API handler locally. |
| Tests | `test/` | Crisis true/false positives, API paths, and model tests: the JavaScript model must reproduce PyTorch token for token, the JavaScript classifier must match scikit-learn's probabilities to within 1e-5, and output must pass the safety checks. |

## MindEase-GPT: the trained model

A decoder-only transformer (the GPT architecture), trained from scratch on a corpus built for MindEase.

**Data.** `model/build_dataset.py` writes 78,857 training conversations (46,305 distinct message/reply pairs) in the voice MindEase uses: a kind, grounded older friend who knows some CBT. A reply has four parts: it reflects what the person said, briefly explains why the feeling is common or what is going on ("Lying awake trying to sleep often trains your brain to link the bed with being awake and frustrated"), gives one concrete technique, and asks one question. Median 43 words. They cover 30 situations students bring up (exam stress, panic, overthinking, sleep, loneliness, homesickness, breakups, family pressure, bullying, self-esteem, grief, burnout, careers, hopelessness, follow-ups like "yes, guide me"...) in English, Hinglish, Hindi and Marathi. Messages are built from key phrases in many sentence frames, with typing noise (lowercase, fillers, typos), so the model learns which words carry meaning rather than memorising sentences. Half the examples include an earlier bot message, as in a real chat.

**Format.** `[<prev> earlier bot message] <user> message <bot> <i:intent> <r:risk> reply <end>`. The loss is computed only on the bot's part.

**Model.** 4 layers, 4 attention heads, width 160, context 256 tokens, 1,400-token BPE vocabulary trained on the corpus (works on Unicode characters, so Devanagari and Latin share one vocabulary). About 1.50M parameters. Trained for 4,500 steps with AdamW and a cosine schedule on a two-core CPU (74 minutes).

**Results** on the held-out test set. These phrasings were never seen in training: about 20% of the sentence frames, key-phrase combinations and templates are reserved for testing.

| Metric | Result |
|---|---|
| Intent accuracy, 4,793 unseen (message, context) pairs | 90.5% |
| Risk-level accuracy (labels generated free-running, as in the app) | 98.3% |
| Reply perplexity | 1.17 |

**Out-of-distribution.** The held-out set shares the corpus's style, so we also wrote 128 messages the way students actually type, none built from the corpus's phrases. MindEase-GPT on its own drops to 62.5% intent accuracy there, while the TF-IDF classifier holds 74.2%, which is why the app now uses the hybrid. Measured on the shipped pipeline (`node eval/pipeline_eval.mjs`):

| Pipeline | Held-out intent (600) | OOD intent (128) | OOD high-risk caught | OOD flagged (high + elevated) | OOD false high alarms |
|---|---|---|---|---|---|
| MindEase-GPT alone | 91.7% | 64.1% | 7/7 | 12/13 | 1/121 |
| **Classifier-guided hybrid (shipped)** | 90.8% | **75.0%** | 7/7 | 12/13 | 1/121 |
| Hybrid without crisis rules | 90.8% | 74.2% | 5/7 | 11/13 | 1/121 |

The crisis rules were broadened after we saw which OOD messages they missed, so the 7/7 rows are optimistic; the last row (5/7) is the fair estimate of what the models catch on their own. The one false alarm is "i cried in the washroom again today", which MindEase-GPT rates high risk, so the app shows the fixed safe message and helplines: over-cautious rather than harmful. We rated every OOD reply (single rater, the authors, not blinded): of the 116 replies the model wrote in both versions, the hybrid gave 71 relevant, 22 generic and 23 off-topic, against 65, 23 and 28 for MindEase-GPT alone (`eval/results/ood_ratings_v2.json`).

**In the browser.** `public/model/mindease-gpt.js` re-implements the tokenizer and the transformer in plain JavaScript with a KV cache. Weights are stored as int8 with a scale per row (1.5 MB) and the accuracy above is measured on those quantized weights. Intent and risk are chosen only among valid labels, or forced by the classifier; MindEase-GPT's own risk vote is read under its own intent choice (one extra step that reuses the KV cache) so forcing the intent can't bias it. Reply tokens are sampled at temperature 0.4 from the top 8, with repeated 4-grams blocked. Before a sentence is shown it is checked against the 532 sentences written for the training replies, with names, subjects and other specifics allowed to vary; this removes the occasional blend ("Ghar ki yaad rakhota rakho"), so every sentence a user sees is one the authors wrote and reviewed. `public/model/mindease-classifier.js` re-implements scikit-learn's `TfidfVectorizer` (word 1-2 grams, char 2-5 grams, Python's Unicode `\w` rules) and the logistic regression.

## Benchmarks: on-device vs hosted

Open [`/bench.html`](https://mindease-xqbz.vercel.app/bench.html) on any device and press Run: it measures a cold start (cache bypassed), a warm start, 24 replies, and the network round trip to the site, and gives you the numbers to copy. `python eval/bench/run_bench.py` runs the same page in headless Chromium under three profiles. The mobile rows are **emulated** (Chrome DevTools CPU slowdown and Lighthouse's "Slow 4G" network on a cloud Xeon), not measured on a phone:

| Profile | Cold: download (1.77 MB gzip) | Cold: page to first token | Warm: page to first token | First token, median / p95 | Full reply, median | Tokens/s | JS heap |
|---|---|---|---|---|---|---|---|
| Desktop Chromium, no throttling | 0.1 s | 0.21 s | 0.09 s | 32 / 48 ms | 170 ms | ~490 | 9.5 MB |
| Mid-range Android (emulated: 4x CPU, Slow 4G) | 9.1 s | 9.53 s | 0.38 s | 138 / 242 ms | 765 ms | ~110 | 9.5 MB |
| Low-end Android (emulated: 6x CPU, Slow 4G) | 9.1 s | 9.76 s | 0.62 s | 238 / 359 ms | 1289 ms | ~70 | 9.5 MB |

The cold download happens once; after that the models load from the device. Real Safari, iPhone and Android numbers: run `/bench.html` on the device (the results include the device's user agent).

**Hosted baseline.** The earlier LLM path sends the system prompt, the reply tool schema and up to 16 previous messages with every turn. For an 8-message session that is about 13,500 input and 720 output tokens (`python eval/bench/hosted_cost.py`, assumptions in the file). Each reply also pays a network round trip before any model compute: about 160 ms on the Slow 4G profile, plus the provider's own latency.

| | Cost per 10,000 sessions | Messages leaving the device |
|---|---|---|
| Gemini 3.1 Flash-Lite ($0.25 / $1.50 per 1M tokens) | ~$44 | every message + recent history |
| OpenAI GPT-5 nano ($0.05 / $0.40; reasoning tokens extra) | ~$10 | every message + recent history |
| Groq Llama 3.1 8B Instant ($0.05 / $0.08, last public price) | ~$7 | every message + recent history |
| **MindEase on-device** | **$0** (static hosting) | **none** |

Prices checked December 2026 on the providers' pricing pages. The hosted models write better open-ended replies; the point is that MindEase costs nothing per conversation and keeps messages private by construction.

## Reproduce everything

```bash
npm run reproduce          # = ./scripts/reproduce.sh, about 45 minutes on a laptop CPU
npm run reproduce:quick    # ~8-minute smoke test in a scratch copy (200 training steps); your files are untouched
```

One command runs: `build_dataset.py` → tokenizer + MindEase-GPT training → int8 export (with PyTorch reference generations) → classifier training and export → `npm test` (JavaScript vs PyTorch token-for-token, JavaScript vs scikit-learn probabilities, safety) → `eval/pipeline_eval.mjs` (held-out + OOD) → browser benchmark → hosted cost model. The dataset and training are seeded; the classifier and evaluation are deterministic.

**Honest limits.** It's a small model trained on a corpus written for it, so it recombines and adapts the sentences it learned rather than writing freely. Because of the vetted-sentence check it never says anything new: it chooses, orders and personalises reviewed sentences. Even with the classifier, about one OOD reply in five is off-topic. It's strongest in English and Hinglish; Hindi and Marathi have less data. It doesn't remember earlier turns beyond the last bot message.

**Retrain step by step.**

```bash
pip install -r model/requirements.txt
python model/build_dataset.py     # writes model/data/
python model/train.py             # trains, writes model/artifacts/ (tokenizer, checkpoint, metrics.json)
python model/export.py            # writes public/model/ and the parity fixture for the tests
python model/classifier.py        # trains the classifier, writes public/model/classifier.json + its parity fixture
npm test
```

## Run locally

```bash
npm run dev                 # http://localhost:3000, chat uses MindEase-GPT in the browser
npm test
npm run eval                # end-to-end evaluation
npm run bench               # browser benchmark (needs: pip install playwright && playwright install chromium)
```

### Optional: hosted LLM instead of MindEase-GPT

The earlier LLM path still works. Add `<meta name="mindease-engine" content="llm">` to the page head and run with an API key:

```bash
cp .env.example .env        # add LLM_API_KEY (free at aistudio.google.com/apikey)
npm run dev                 # or npm run dev:mock for canned replies
```

### Switching providers

Any OpenAI-compatible endpoint works. Set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`:

| Provider | `LLM_BASE_URL` | Cost |
|---|---|---|
| Gemini (default, `gemini-3.8-flash`) | `https://generativelanguage.googleapis.com/v1beta/openai` | Free tier, Google account |
| Cerebras (`gpt-oss-120b`) | `https://api.cerebras.ai/v1` | Account setup may ask for a card |
| Groq (`openai/gpt-oss-120b`) | `https://api.groq.com/openai/v1` | Paid per token |
| Ollama | `http://localhost:11434/v1` | Free, local only |

The model must support tool calling.

## Deploy

**Vercel (the live demo):** import the repo at [vercel.com/new](https://vercel.com/new) (framework preset **Other**, no build command). Static files are served from `public/`; `vercel.json` lets browsers keep the model files for an hour and revalidate in the background.

**GitHub Pages:** Settings → Pages → Source: Deploy from a branch → `main` / root. `index.html` and `sw.js` in the repo root are copies of the ones in `public/` that load the models and fonts from `public/`. To use the hosted LLM there, set `LLM_API_KEY` and the `mindease-engine` meta tag as above; the API accepts cross-origin calls from origins in `ALLOWED_ORIGINS` (default `https://gaurisavale.github.io`), and a static copy can point at it with `<meta name="mindease-api" content="https://YOUR-APP.vercel.app/api/chat">`.

## Safety and limits

MindEase is a supportive tool, not a medical device. It does not diagnose, and it is not a substitute for professional care. No accounts, and the app stores no conversations. With MindEase-GPT, messages never leave the browser; with the optional LLM path, they are sent to the model provider only to generate a reply. The rate limiter is in-memory per function instance, which is fine for a demo but not for production abuse protection.

## Credits

Based on the B.Tech CSE capstone *MindEase: A Mental Health Chatbot* by Gauri Savale, Purva Thakare and Tanumay Chatterjee, guided by Dr. Sandeep Kumar, Symbiosis Institute of Technology, Nagpur (AY 2025–26).
