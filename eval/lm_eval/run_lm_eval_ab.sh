#!/usr/bin/env bash
# Reproducible A/B Benchmark Runner using EleutherAI/lm-evaluation-harness
# Compares Raw Ollama vs. Chamfer Eval Proxy (`chamfer serve`) on HumanEval / MBPP
# while exporting Chamfer's exact Tokenomics sidecar JSONL scorecard.
set -euo pipefail

MODEL="${1:-qwen3.5:4b}"
TASKS="${2:-mbpp}"
LIMIT="${3:-25}"
PORT="${4:-8787}"
RESULTS_DIR="eval/results/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"

echo "==> Building release chamfer binary..."
cargo build --release --bin chamfer

echo "==> Starting chamfer serve --eval-proxy on 127.0.0.1:${PORT} for ollama/${MODEL}..."
./target/release/chamfer serve \
  --bind "127.0.0.1:${PORT}" \
  --model "ollama/${MODEL}" \
  --sidecar-out "${RESULTS_DIR}/chamfer_tokenomics.jsonl" &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
sleep 1

if ! command -v lm_eval >/dev/null 2>&1; then
  echo "NOTE: 'lm_eval' CLI not found on PATH. Install via:"
  echo "  uv venv eval/.venv && uv pip install --python eval/.venv 'lm-eval[api]'"
  echo "Running built-in Python OpenAI-compat A/B benchmark instead..."
  python3 eval/lm_eval/live_ab_eval.py \
    --proxy-url "http://127.0.0.1:${PORT}/v1" \
    --model "ollama/${MODEL}" \
    --out "${RESULTS_DIR}/ab_summary.json"
  exit 0
fi

echo "==> Running EleutherAI lm-evaluation-harness against Chamfer Proxy..."
HF_ALLOW_CODE_EVAL=1 lm_eval \
  --model local-chat-completions \
  --model_args "model=ollama/${MODEL},base_url=http://127.0.0.1:${PORT}/v1/chat/completions,num_concurrent=2,tokenized_requests=False" \
  --tasks "${TASKS}" \
  --apply_chat_template \
  --limit "${LIMIT}" \
  --confirm_run_unsafe_code \
  --output_path "${RESULTS_DIR}/chamfer_assisted"

curl -s "http://127.0.0.1:${PORT}/v1/chamfer/scorecard" > "${RESULTS_DIR}/chamfer_scorecard.json"
echo "==> Done! Tokenomics scorecard written to ${RESULTS_DIR}/chamfer_scorecard.json"
cat "${RESULTS_DIR}/chamfer_scorecard.json"
