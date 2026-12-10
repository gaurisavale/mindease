#!/usr/bin/env bash
# Rebuilds everything from source and checks it, in one command:
#   dataset -> tokenizer + MindEase-GPT training -> int8 export -> classifier -> PyTorch/sklearn <-> JS parity
#   tests -> end-to-end pipeline evaluation (held-out + out-of-distribution) -> browser benchmark.
#
#   ./scripts/reproduce.sh            full run (~45 min on a laptop CPU; training is 40 of them)
#   QUICK=1 ./scripts/reproduce.sh    ~8-minute smoke test in a scratch copy (200 training steps); your files are untouched
#
# Needs Python 3.10+, Node 18+. Benchmark step also needs: pip install playwright && playwright install chromium
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${QUICK:-0}" == "1" ]]; then
  SCRATCH="$(mktemp -d)"
  echo "QUICK mode: working in $SCRATCH"
  tar --exclude=node_modules --exclude=.git --exclude=model/data -cf - . | tar -xf - -C "$SCRATCH"
  cd "$SCRATCH"
  export STEPS=200
fi

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "0/7 Python dependencies"
python3 -m pip install -q -r model/requirements.txt 2>/dev/null || python3 -m pip install -q --break-system-packages -r model/requirements.txt

step "1/7 Build the dataset (model/build_dataset.py)"
python3 model/build_dataset.py

step "2/7 Train tokenizer + MindEase-GPT (model/train.py, ${STEPS:-4500} steps)"
python3 model/train.py

step "3/7 Export int8 weights + PyTorch reference generations (model/export.py)"
python3 model/export.py

step "4/7 Train + export the TF-IDF classifier (model/classifier.py)"
python3 model/classifier.py

step "5/7 Parity + safety tests: JS engine vs PyTorch, JS classifier vs scikit-learn (npm test)"
if [[ "${QUICK:-0}" == "1" ]]; then
  # a 200-step model can't pass the quality tests (intent/risk labelling); every parity and code test must
  node --test --test-skip-pattern="labels the intent|what the app shows|indirect high-risk" test/*.test.js
else
  npm test
fi

step "6/7 End-to-end evaluation of the shipped pipeline (eval/pipeline_eval.mjs)"
node eval/pipeline_eval.mjs
node eval/persona_eval.mjs && python3 eval/persona_metrics.py

step "7/7 Browser benchmark (eval/bench/run_bench.py)"
if python3 -c "import playwright" 2>/dev/null; then
  PORT=3917 MINDEASE_MOCK=1 node scripts/dev.js >/dev/null 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null' EXIT
  sleep 1
  BENCH_URL="http://localhost:3917/bench.html?auto" python3 eval/bench/run_bench.py
else
  echo "skipped: pip install playwright && playwright install chromium"
fi
python3 eval/bench/hosted_cost.py >/dev/null && echo "hosted cost model -> eval/bench/hosted_cost.json"

step "Done"
[[ "${QUICK:-0}" == "1" ]] && echo "Smoke test passed (a 200-step model is not expected to match the reported numbers). Scratch copy: $SCRATCH"
