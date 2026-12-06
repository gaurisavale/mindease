"""Token cost of serving MindEase sessions with a small hosted LLM instead of on-device models.

The hosted path (api/chat.js) sends the system prompt + reply tool schema + up to 16 previous messages
on every turn. On-device MindEase sends nothing: its marginal cost per session is the static download
(1.74 MB gzip, once per device, then cached), served from a free static host.

    python eval/bench/hosted_cost.py
"""
import json, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CHARS_PER_TOKEN = 4.0       # English rule of thumb; Hinglish/Devanagari tokenise worse, so this is a low estimate
TURNS = 8                   # user messages per session (assumption)
USER_TOK, BOT_TOK = 20, 90  # user message; assistant reply + suggestions as tool-call JSON
MAX_HISTORY = 16            # messages of history api/chat.js sends
SESSIONS = 10_000
# USD per 1M tokens, checked 2026-12-06 (sources in the README)
PRICES = {
    "Gemini 3.1 Flash-Lite (paid tier)": (0.25, 1.50),
    "OpenAI GPT-5 nano": (0.05, 0.40),
    "Groq Llama 3.1 8B Instant (last public list price)": (0.05, 0.08),
}

prompt = subprocess.run(["node", "-e", "import('./lib/prompt.js').then(m=>process.stdout.write(String(m.systemPrompt('en').length+JSON.stringify(m.RESPOND_TOOL).length)))"],
                        cwd=ROOT, capture_output=True, text=True, check=True).stdout
fixed = int(prompt) / CHARS_PER_TOKEN
inp = out = 0
history = []
for t in range(TURNS):
    history.append(USER_TOK)
    inp += fixed + sum(history[-MAX_HISTORY:])
    out += BOT_TOK
    history.append(BOT_TOK)
res = {"assumptions": dict(chars_per_token=CHARS_PER_TOKEN, turns=TURNS, user_tokens=USER_TOK, bot_tokens=BOT_TOK, system_and_tool_tokens=round(fixed)),
       "per_session_tokens": {"input": round(inp), "output": out}, "per_10k_sessions_usd": {}}
for name, (pi, po) in PRICES.items():
    usd = SESSIONS * (inp * pi + out * po) / 1e6
    res["per_10k_sessions_usd"][name] = round(usd, 2)
res["per_10k_sessions_usd"]["MindEase on-device"] = 0.0
res["message_egress"] = {"hosted": f"every message and the last {MAX_HISTORY} turns leave the device", "on-device": "none"}
json.dump(res, open(os.path.join(HERE, "hosted_cost.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
