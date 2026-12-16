# MindEase

🔗 **Live app: [mindease-xqbz.vercel.app](https://mindease-xqbz.vercel.app)**

An AI mental wellness companion for teens and young adults. Replies come from **MindEase-GPT**, a small transformer language model trained from scratch for this project, which runs entirely in the browser: no server, no API key, and messages never leave the device. A deterministic safety layer runs before the model, every time.

**[Live demo →](https://mindease-xqbz.vercel.app/#chat)** · [On-device benchmark](https://mindease-xqbz.vercel.app/bench.html)

![MindEase demo: English, Hinglish and Marathi messages, airplane mode, crisis escalation and the pipeline inspector](docs/demo.gif)

*51-second demo ([MP4](docs/demo.mp4)). The user picks who to talk to (a friend their age), then English, Hinglish and Marathi replies; then the network is switched off and the page reloaded, the user picks the coach style, and the chat keeps working; then a crisis message goes straight to helplines. The dark badge is added by the recording script (`eval/demo/record_demo.py`): it counts every request the page makes to another server, from the browser's Resource Timing API. It stays at 0.*

## What it does

- **Choose who you talk to.** Before the chat starts you pick a reply style (a friend your age, an older sibling (didi / bhaiya), a therapy-style guide, a wise elder, a coach, or someone who just listens) and your age group (13–17 or 18–25). The age group changes who replies point you to: a parent, teacher or school counsellor and the Child Helpline (1098) for 13–17, a college counsellor or someone you trust for 18–25. The picker is in English, Hindi and Marathi. Every style is direct and honest and says *why* a suggestion helps; the coach turns it into small steps, the listener gives no advice unless asked. You can change it any time from the chat header. For abuse, trauma, substance use, hopelessness and grief, every style uses the same careful wording (for abuse: it is not your fault, 112 and Tele-MANAS, "Are you safe right now?").
- **Its own language model, guided by a classifier.** MindEase-GPT (about 1.5M parameters) writes each reply. A TF-IDF + logistic-regression classifier (2.3 MB) picks the intent first and MindEase-GPT writes for that intent; the risk level is the higher of the two models' votes (see below for one exception). Before it is used, the classifier's intent is checked against words in the message ("my nani passed away" is grief even if the classifier says anxiety). This raises intent accuracy on unseen, real-style messages from 62% to 88%, and on real questions people asked therapists from 54% to 67%. Replies run 41 to 73 words (median, by style); if the filters leave 40 words or fewer the app regenerates, up to three times, and keeps the longest (greetings, thanks and goodbyes stay short). Works in English, Hinglish, Hindi and Marathi, and replies in the language you write in (or say "english" / "hindi mein" to switch). See [MindEase-GPT](#mindease-gpt-the-trained-model) below.
- **Replies stay on topic, or it asks.** Every sentence MindEase can show was written for known situations, so the app checks each one against the message: a sentence about grief needs a sign of a loss, one about exams needs a sign of studying. Off-topic sentences are dropped, the reply is regenerated (up to 4 times, the last two for the next intent the message supports), and if nothing fits the app asks a short clarifying question instead of guessing. The Inspect panel shows which situation each reply was written for.
- **Quick responses that follow you.** While you type, the quick-response row above the box changes to ways of saying more about what you are typing (type "i cant sleep at night" and it offers "My mind races at night", "I keep waking up"); after a reply it offers the tools for that topic.
- **Follow-ups that dig into the same problem.** The suggestion chips under a reply are chosen for the reply's situation (after a family-pressure reply: "They compare me", "They expect too much", "They shout over marks"), not just its broad intent; chips after risky topics stay gentle ("I just need someone to listen", a breathing break).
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
  K --> M[MindEase-GPT writes for that intent, in the chosen style]
  M --> L{Risk = max of classifier, GPT}
  L -- high --> HR[Fixed safe message + helplines]
  L -- none/low/elevated --> C[Output checks: confidence, vetted sentences, language, grounding, age, blocked words]
  C --> V{Relevance: each sentence fits the message?}
  V -- yes --> OK[Reply + follow-up chips for its situation]
  V -- no, 4 tries --> Q[Clarifying question]
```

| Layer | File | Notes |
|---|---|---|
| Frontend | `public/index.html` | Single file, no build step. Router, chat, assessments, tools, inspector. |
| Model (browser) | `public/model/` | `mindease-gpt.js` (transformer inference in plain JavaScript), `weights.bin` (1.6 MB, int8), `tokenizer.json`, `config.json`; `mindease-classifier.js` + `classifier.json` (TF-IDF + LR, int8, 2.3 MB). |
| Model (training) | `model/` | `relevance.py` (situation triggers, clarifying questions, follow-up chips), dataset builder, `personas.py` (reply styles), `counselchat.py` (labels the CounselChat questions), BPE tokenizer, PyTorch training, export, `classifier.py`. |
| Evaluation | `eval/` | `pipeline_eval.mjs` (end-to-end: held-out, out-of-distribution, real questions), `chips_eval.mjs` (follow-up chips), `probe.mjs` (try messages from the command line), `persona_eval.mjs` + `persona_metrics.py` (reply styles), `bench/` (browser benchmarks, hosted cost), `demo/` (records the demo). |
| Offline | `public/sw.js` | Service worker: app and models cached on the device. |
| Safety | `lib/safety.js` | Crisis patterns and helplines. Same rules as the browser copy. |
| Optional LLM API | `api/chat.js`, `lib/llm.js`, `lib/prompt.js` | The earlier hosted-LLM path, kept as an option (see below). |
| Dev server | `scripts/dev.js` | Serves `public/` and the API handler locally. |
| Tests | `test/` | Crisis true/false positives, API paths, and model tests: the JavaScript model must reproduce PyTorch token for token, the JavaScript classifier must match scikit-learn's probabilities to within 1e-5, and output must pass the safety checks. |

## MindEase-GPT: the trained model

A decoder-only transformer (the GPT architecture), trained from scratch on a corpus built for MindEase.

**Data.** `model/build_dataset.py` writes 103,391 training conversations (79,948 distinct message/reply pairs). A reply reflects what the person said, explains why the feeling is common or what is going on ("Lying awake trying to sleep often trains your brain to link the bed with being awake and frustrated"), gives one concrete technique and asks one question; median 54 words. Each example has one of six reply styles and one of two age groups (`model/personas.py`): style openers, perspectives and coach plans are written per topic and used only where they fit. They cover 41 situations (exam stress, panic, overthinking, sleep, loneliness, homesickness, breakups, family pressure, bullying, self-esteem, grief, burnout, careers, hopelessness, and, added after reading real questions, guilt, trauma, substance use, partner conflict, abuse, parenting, identity, questions about therapy, and messages that only name a topic like "my frinds" or "exams", which get a question back) plus follow-ups like "yes, guide me", in English, Hinglish, Hindi and Marathi. Messages are built from key phrases in many sentence frames, with typing noise and texting shorthand ("frnds", "smthg", "bcoz"), so the model learns which words carry meaning; half the examples include an earlier bot message, as in a real chat.

**Real questions.** [CounselChat](https://github.com/nbertagnolli/counsel-chat) (Bertagnolli, MIT licence) has 995 unique questions people posted to licensed therapists. 300 were labelled by hand as a test set; 78 near-duplicates of them were removed; the other 617 were labelled by keyword rules (`model/counselchat.py`, 67% situation / 78% intent agreement with the hand labels) and added to training (title and first 40 words) with MindEase's own replies. The therapists' answers are not used.

**Format.** `<p:style> <a:age> [<prev> earlier bot message] <user> message <bot> <i:intent> <r:risk> reply <end>`. The loss is computed only on the bot's part.

**Model.** 4 layers, 4 attention heads, width 160, context 320 tokens, 1,400-token BPE vocabulary trained on the corpus (Devanagari and Latin share one vocabulary). About 1.51M parameters. Trained for 4,500 steps with AdamW and a cosine schedule on a two-core CPU (123 minutes).

**Results.** Three test sets: held-out phrasings (6,067 unseen message/context pairs; about 20% of frames, key-phrase combinations and templates are reserved), 128 messages we wrote the way students type, and the 300 hand-labelled CounselChat questions. Measured on the shipped pipeline, therapist style (`node eval/pipeline_eval.mjs`):

| Pipeline | Held-out intent (600) | OOD intent (128) | OOD high-risk caught | OOD false high alarms | Real intent (300) | Real flagged (high + elevated) | Real false high alarms |
|---|---|---|---|---|---|---|---|
| MindEase-GPT alone | 87.8% | 62.5% | 7/7 | 3/121 | 54.3% | 6/36 | 7/294 |
| **Shipped (checked intent + relevance)** | 95.2% | **88.3%** | 7/7 | 0/121 | **66.7%** | 11/36 | 6/294 |
| Shipped without crisis rules | 95.2% | 87.5% | 4/7 | 0/121 | 67.3% | 7/36 | 1/294 |

The crisis rules were broadened after we saw which OOD messages they missed, so the OOD 7/7 rows are optimistic; the "without crisis rules" row is the fair estimate for the models alone. **Risk flagging on real questions is weak**: they are long stories in which risk is one clause among many, and the pipeline flags only about a third of elevated or high-risk ones. The real-question false alarms are mostly questions about someone else's death, overdose or suicide attempt, where the app shows the fixed safe message and helplines (over-cautious, not harmful). When MindEase-GPT flags risk on its own, the app checks it against the classifier: if the classifier puts elevated and high risk together under 1%, the flag is ignored, and a lone "high" with classifier high risk under 1% becomes "elevated" (the reply plus a helpline line) instead of the full crisis message. This removed false alarms such as "i have my operating systems paper on thursday and ive done nothing" without losing any of the 59 true flags in the test sets; the thresholds were chosen after looking at these sets, so it is not an independent result. We rated every OOD reply (single rater, not blinded, `eval/results/ood_ratings_v5.json`): 80 relevant, 32 generic or a clarifying question (16 were questions) and 9 off-topic of 121, mean 1.59 on a 0–2 scale, against 76 / 15 / 29 of 120 (mean 1.39) before the relevance check. The previous release would have failed the relevance check on 31% of its OOD replies. The OOD gains are optimistic: the word triggers were refined while testing the app by people who also wrote the OOD messages; the real questions were not used for this.

**Compared with the previous release** (classifier intent forced without checking it, no relevance check): held-out 91.5% → 95.2%, OOD 76.6% → 88.3%, real questions about level (66.0% → 66.7%), real risky questions flagged 10/36 → 11/36. About 13% of OOD replies and 21% of real questions now get a clarifying question instead of a guess. 93% of the 71 follow-up chip messages are answered within the same topic (`node eval/chips_eval.mjs`).

**Reply styles** (`node eval/persona_eval.mjs && python eval/persona_metrics.py`, OOD + real messages, about 400 replies per style):

| Style | Median words | Over 40 words | Follows its style | Gives a technique | Clarifying question |
|---|---|---|---|---|---|
| Therapy-style | 62 | 82% | 99.1% | 73% | 20% |
| Friend | 64 | 88% | 99.5% | 68% | 10% |
| Older sibling | 73 | 91% | 99.7% | 70% | 10% |
| Wise elder | 71 | 89% | 99.7% | 68% | 10% |
| Coach | 41 | 55% | 100% | 87% | 7% |
| Just listen | 52 | 71% | 99.7% | 6%* | 10% |

*The listener's 6% are the safety suggestions (a helpline, telling someone you trust) that abuse, trauma, grief and hopelessness keep in every style. Length, style and technique are measured on replies that are not clarifying questions. "Follows its style" means no sentence that, in the corpus, only another style uses. Coach replies are the shortest (a short plan replaces the explanation). MindEase-GPT follows its age token only partly, so the app removes sentences meant for the other age group (0% shown) and always lists Child Helpline 1098 for 13–17.

**In the browser.** `public/model/mindease-gpt.js` re-implements the tokenizer and the transformer in plain JavaScript with a KV cache. Weights are stored as int8 with a scale per row (1.6 MB) and the accuracy above is measured on those quantized weights. Intent and risk are chosen only among valid labels, or forced by the classifier; MindEase-GPT's own risk vote is read under its own intent choice (one extra step that reuses the KV cache) so forcing the intent can't bias it. Reply tokens are sampled at temperature 0.4 from the top 8, with repeated 4-grams blocked. Before a sentence is shown it is checked against the 864 sentences written for the training replies, with names, subjects and other specifics allowed to vary; this removes the occasional blend ("Ghar ki yaad rakhota rakho"), so every sentence a user sees is one the authors wrote and reviewed. Each sentence also carries the languages it was written for, and only sentences in the person's language are shown. `public/model/mindease-classifier.js` re-implements scikit-learn's `TfidfVectorizer` (word 1-2 grams, char 2-5 grams, Python's Unicode `\w` rules) and the logistic regression.

## Benchmarks: on-device vs hosted

Open [`/bench.html`](https://mindease-xqbz.vercel.app/bench.html) on any device and press Run: it measures a cold start (cache bypassed), a warm start, 24 replies, and the network round trip to the site, and gives you the numbers to copy. `python eval/bench/run_bench.py` runs the same page in headless Chromium under three profiles. The mobile rows are **emulated** (Chrome DevTools CPU slowdown and Lighthouse's "Slow 4G" network on a cloud Xeon), not measured on a phone:

| Profile | Cold: download (2.17 MB compressed) | Cold: page to first token | Warm: page to first token | First token, median / p95 | Full reply, median | Tokens/s | JS heap |
|---|---|---|---|---|---|---|---|
| Desktop Chromium, no throttling | 0.2 s | 0.35 s | 0.14 s | 37 / 57 ms | 223 ms | ~470 | 9.5 MB |
| Mid-range Android (emulated: 4x CPU, Slow 4G) | 11.0 s | 11.60 s | 0.52 s | 187 / 297 ms | 1034 ms | ~100 | 9.5 MB |
| Low-end Android (emulated: 6x CPU, Slow 4G) | 11.1 s | 11.85 s | 0.77 s | 240 / 381 ms | 1465 ms | ~70 | 9.5 MB |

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
npm run reproduce          # = ./scripts/reproduce.sh, about 2.5 hours on a two-core CPU (training is about 2 hours)
npm run reproduce:quick    # ~8-minute smoke test in a scratch copy (200 training steps); your files are untouched
```

One command runs: `build_dataset.py` → tokenizer + MindEase-GPT training → int8 export (with PyTorch reference generations) → classifier training and export → `npm test` (JavaScript vs PyTorch token-for-token, JavaScript vs scikit-learn probabilities, safety) → `eval/pipeline_eval.mjs` (held-out, OOD, real questions) → reply-style evaluation → browser benchmark → hosted cost model. The dataset and training are seeded; the classifier and evaluation are deterministic.

**Honest limits.** It's a small model trained on a corpus written for it, so it recombines and adapts the sentences it learned rather than writing freely. Because of the vetted-sentence check it never says anything new: it chooses, orders and personalises reviewed sentences. Even with the relevance check, about one OOD reply in twelve is off-topic, and the check relies on hand-written word triggers, so it sometimes asks a question when a reply would have been fine. On real questions risk flagging is weak. The model follows the age group only partly (the app enforces it), and coach replies are often under 40 words. If someone changes topic right after a clarifying question ("my frinds" then "my parnts"), it can stay on the first topic. Ablations in the paper were run on the previous corpus. It's strongest in English and Hinglish; Hindi and Marathi have less data. It doesn't remember earlier turns beyond the last bot message.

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

Real help-seeking questions in `eval/data/counselchat_labeled.jsonl` come from [CounselChat](https://github.com/nbertagnolli/counsel-chat) by Nicolas Bertagnolli (MIT licence); only the questions are used, with our own labels.
