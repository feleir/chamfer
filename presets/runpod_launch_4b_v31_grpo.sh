#!/usr/bin/env bash
# Chamfer Assistant 4B v3.1 — Fast 1-Command RunPod A100 80GB Bootstrap & Launch
# Pre-installs transformers>=5, fla, bitsandbytes, and prebuilt causal-conv1d 1.7.0,
# downloads Feleir/chamfer-assistant-4b-v2-bf16, and runs KL-anchored GRPO + STE-4bit GRPO
# (~35 min total, automatic 60-prompt 4-bit STE direct-mode dev gate & best-checkpoint upload).
set -euo pipefail

BASE_REPO="${BASE_REPO:-Feleir/chamfer-assistant-4b-v2-bf16}"
BASE_DIR="${BASE_DIR:-/workspace/base_4b_v2}"
WORK_DIR="${WORK_DIR:-/workspace/chamfer_v31}"
OUT_DIR="${OUT_DIR:-/workspace/chamfer-assistant-4b-v31-bf16}"
HF_REPO="${HF_REPO:-Feleir/chamfer-assistant-4b-v31-grpo-bf16}"
LOG_FILE="${WORK_DIR}/train_4b_v31.log"

mkdir -p "$WORK_DIR"

echo "[v3.1-launch] Installing fast Qwen3.5 kernels (fla + prebuilt causal-conv1d 1.7.0)..."
pip install -q --break-system-packages "transformers>=5.0.0" accelerate huggingface_hub safetensors bitsandbytes flash-linear-attention
pip install -q --break-system-packages --no-build-isolation --no-deps \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

python3 -c "import transformers, bitsandbytes, fla, causal_conv1d; print('KERNELS_OK:', transformers.__version__, fla.__version__, causal_conv1d.__version__)"

if [ ! -f "${BASE_DIR}/config.json" ]; then
  echo "[v3.1-launch] Downloading ${BASE_REPO} -> ${BASE_DIR}..."
  python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('${BASE_REPO}', local_dir='${BASE_DIR}', token=os.environ.get('HF_TOKEN') or None)
print('BASE_DOWNLOADED_OK')
"
fi

echo "[v3.1-launch] Starting nohup KL-anchored GRPO (140 steps) + STE-4bit GRPO (40 steps)..."
nohup python3 -u "${WORK_DIR}/train_runpod_qwen35_grpo_qat.py" \
  --base-model "${BASE_DIR}" \
  --rlvr-jsonl "${WORK_DIR}/chamfer_assistant_v31_rlvr_prompts.jsonl" \
  --anchor-jsonl "${WORK_DIR}/chamfer_assistant_v31_anchor_sft.jsonl" \
  --dev-jsonl "${WORK_DIR}/chamfer_assistant_v31_dev_gate.jsonl" \
  --output-dir "${OUT_DIR}" \
  --hf-repo "${HF_REPO}" \
  --grpo-steps 140 \
  --ste-grpo-steps 40 \
  --batch-prompts 8 \
  --group-size 6 \
  --temperature 0.95 \
  --top-p 0.98 \
  --max-new-tokens 200 \
  --grpo-lr 2.0e-6 \
  --ste-lr 1.0e-6 \
  --kl-beta 0.05 \
  --ste-kl-beta 0.06 \
  --anchor-weight 0.06 \
  > "${LOG_FILE}" 2>&1 &

TPID=$!
echo "TRAIN_PID=${TPID}"
echo "LOG_FILE=${LOG_FILE}"
