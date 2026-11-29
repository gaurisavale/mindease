# MindEase

An AI mental wellness companion for teens and young adults. Replies come from **MindEase-GPT**, a small transformer language model trained from scratch for this project, which runs entirely in the browser: no server, no API key, and messages never leave the device. A deterministic safety layer runs before the model, every time.

**[Live demo →](https://gaurisavale.github.io/mindease/#chat)**

## What it does

- **Its own language model.** MindEase-GPT (about 1.5M parameters) writes each reply and labels it with an intent and a risk level, the same structured output an LLM would return. Works in English, Hinglish, Hindi and Marathi. See [MindEase-GPT](#mindease-gpt-the-trained-model) below.
- **Crisis detection that doesn't depend on the model.** Regex rules for self-harm and suicide phrases, including indirect ones ("nobody would care if I disappeared", "I'm just a burden"), in English, Devanagari and Hinglish. They run in the browser (and again on the server for the API path). A match skips the model entirely and shows helplines.
- **Model as a second safety net.** Every reply carries a `risk` label. `elevated` attaches a helpline line; `high` replaces the generated text with a fixed message and the full helpline card, catching phrasing the rules miss.
- **Checks on generated text.** Only complete sentences the model was confident about are shown; details the person never mentioned (a different subject, "your mom" when they said dad, a made-up name) are removed; unsafe words are blocked. If nothing passes, the chat uses the rule-based reply.
- **Live NLP inspector.** A side panel shows each stage for the last message: tokens, lemmas, lexicon sentiment, crisis check, route, model output, latency and token counts.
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
  R -- conversation --> M[MindEase-GPT in the browser]
  M --> L{Risk label}
  L -- high --> HR[Fixed safe message + helplines]
  L -- none/low/elevated --> C[Output checks: confidence, grounding, blocked words]
  C -- pass --> OK[Reply + suggestion chips]
  C -- fail --> F[Rule-based reply]
```

| Layer | File | Notes |
|---|---|---|
| Frontend | `public/index.html` | Single file, no build step. Router, chat, assessments, tools, inspector. |
| Model (browser) | `public/model/` | `mindease-gpt.js` (transformer inference in plain JavaScript), `weights.bin` (1.5 MB, int8), `tokenizer.json`, `config.json`. |
| Model (training) | `model/` | Dataset builder, BPE tokenizer, PyTorch training, export. |
| Safety | `lib/safety.js` | Crisis patterns and helplines. Same rules as the browser copy. |
| Optional LLM API | `api/chat.js`, `lib/llm.js`, `lib/prompt.js` | The earlier hosted-LLM path, kept as an option (see below). |
| Dev server | `scripts/dev.js` | Serves `public/` and the API handler locally. |
| Tests | `test/` | Crisis true/false positives, API paths, and model tests: the JavaScript model must reproduce PyTorch token for token, and its output must pass the safety checks. |

## MindEase-GPT: the trained model

A decoder-only transformer (the GPT architecture), trained from scratch on a corpus built for MindEase.

**Data.** `model/build_dataset.py` writes 78,857 training conversations (40,253 distinct message/reply pairs) in the voice MindEase uses: a kind, grounded older friend who knows some CBT. Short replies, specific to what the person said, at most one technique and one question. They cover 30 situations students bring up (exam stress, panic, overthinking, sleep, loneliness, homesickness, breakups, family pressure, bullying, self-esteem, grief, burnout, careers, hopelessness, follow-ups like "yes, guide me"...) in English, Hinglish, Hindi and Marathi. Messages are built from key phrases in many sentence frames, with typing noise (lowercase, fillers, typos), so the model learns which words carry meaning rather than memorising sentences. Half the examples include an earlier bot message, as in a real chat.

**Format.** `[<prev> earlier bot message] <user> message <bot> <i:intent> <r:risk> reply <end>`. The loss is computed only on the bot's part.

**Model.** 4 layers, 4 attention heads, width 160, context 160 tokens, 1,400-token BPE vocabulary trained on the corpus (works on Unicode characters, so Devanagari and Latin share one vocabulary). About 1.49M parameters. Trained for 4,500 steps with AdamW and a cosine schedule on a laptop-class CPU (41 minutes).

**Results** on the held-out test set. These phrasings were never seen in training: about 20% of the sentence frames, key-phrase combinations and templates are reserved for testing.

| Metric | Result |
|---|---|
| Intent accuracy, 4,661 unseen messages | 90.4% |
| Risk-level accuracy | 99.2% |
| Reply perplexity | 1.28 |

**In the browser.** `public/model/mindease-gpt.js` re-implements the tokenizer and the transformer in plain JavaScript with a KV cache. Weights are stored as int8 with a scale per row (1.5 MB) and the accuracy above is measured on those quantized weights. A reply takes around 100 ms. Intent and risk are chosen only among valid labels; reply tokens are sampled at temperature 0.4 from the top 8, with repeated 4-grams blocked.

**Honest limits.** It's a small model trained on a corpus written for it, so it recombines and adapts the sentences it learned rather than writing freely. It's strongest in English and Hinglish; Hindi and Marathi have less data, so Devanagari replies are only shown when every sentence is one MindEase wrote in training. It doesn't remember earlier turns beyond the last bot message.

**Retrain.**

```bash
pip install -r model/requirements.txt
python model/build_dataset.py     # writes model/data/
python model/train.py             # trains, writes model/artifacts/ (tokenizer, checkpoint, metrics.json)
python model/export.py            # writes public/model/ and the parity fixture for the tests
npm test
```

## Run locally

```bash
npm run dev                 # http://localhost:3000, chat uses MindEase-GPT in the browser
npm test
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

**GitHub Pages (the live demo):** Settings → Pages → Source: Deploy from a branch → `main` / root. `index.html` in the repo root is a copy of `public/index.html` (keep them in sync); it loads the model from `public/model/`.

**Vercel:** import the repo at [vercel.com/new](https://vercel.com/new) (framework preset **Other**, no build command). Static files are served from `public/`. To use the hosted LLM there, set `LLM_API_KEY` and the `mindease-engine` meta tag as above; the API accepts cross-origin calls from origins in `ALLOWED_ORIGINS` (default `https://gaurisavale.github.io`), and a static copy can point at it with `<meta name="mindease-api" content="https://YOUR-APP.vercel.app/api/chat">`.

## Safety and limits

MindEase is a supportive tool, not a medical device. It does not diagnose, and it is not a substitute for professional care. No accounts, and the app stores no conversations. With MindEase-GPT, messages never leave the browser; with the optional LLM path, they are sent to the model provider only to generate a reply. The rate limiter is in-memory per function instance, which is fine for a demo but not for production abuse protection.

## Credits

Based on the B.Tech CSE capstone *MindEase: A Mental Health Chatbot* by Gauri Savale, Purva Thakare and Tanumay Chatterjee, guided by Dr. Sandeep Kumar, Symbiosis Institute of Technology, Nagpur (AY 2025–26). Full-stack AI rebuild by [Nileet Savale](https://nileetsavale.com).
