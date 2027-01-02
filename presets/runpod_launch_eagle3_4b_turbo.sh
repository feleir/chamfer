#!/usr/bin/env bash
# RunPod 1-Command Launcher: Trains the custom 1-layer EAGLE-3 draft head for
# `Feleir/chamfer-assistant-4b-turbo-bf16` (~45-65 min on 1x A100 80GB / H100 / L40S!).
#
# Usage on pod:
#   export HF_TOKEN="hf_..."
#   bash /workspace/runpod_launch_eagle3_4b_turbo.sh
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
HF_ORG="${HF_ORG:-Feleir}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: Set HF_TOKEN before launching so the trained EAGLE-3 head uploads automatically." >&2
  exit 1
fi

echo "=== [1/2] Checking PyTorch deps (pure GQA SDPA, zero custom CUDA builds!) ==="
python3 -c 'import transformers, accelerate, datasets, huggingface_hub, safetensors, sentencepiece' 2>/dev/null || \
  pip install --break-system-packages -q --upgrade "transformers>=4.51.0" accelerate datasets huggingface_hub safetensors sentencepiece

VRAM_GB=$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))' 2>/dev/null || echo 48)
GPU_NAME=$(python3 -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null || echo "unknown")
echo "Detected GPU: ${GPU_NAME} (${VRAM_GB} GB VRAM)"

if (( VRAM_GB >= 70 )); then
  GEN_BS=128; TRAIN_BS=16
elif (( VRAM_GB >= 40 )); then
  GEN_BS=48; TRAIN_BS=12
else
  GEN_BS=32; TRAIN_BS=8
fi

echo "=== [2/2] Running On-Policy Gen + 2-Stage Exact 5-Step EAGLE-3 TTT (gen_bs=${GEN_BS}, train_bs=${TRAIN_BS}) ==="
python3 /workspace/train_runpod_eagle3_4b_turbo.py \
  --target-model "${HF_ORG}/chamfer-assistant-4b-turbo-bf16" \
  --base-eagle "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3" \
  --dataset-repo "${HF_ORG}/chamfer-assistant-4b-dataset" \
  --output-dir "/workspace/chamfer-assistant-4b-turbo-eagle3" \
  --hf-upload-repo "${HF_ORG}/chamfer-assistant-4b-turbo-eagle3" \
  --n-assistant-gen 2400 \
  --n-ultrachat-gen 2400 \
  --n-gold-sft 1600 \
  --max-prompt-len 896 \
  --max-seq-len 1024 \
  --gen-batch-size "${GEN_BS}" \
  --train-batch-size "${TRAIN_BS}" \
  --stage-a-steps 250 \
  --stage-b-epochs 3 \
  --ttt-steps 5 \
  --top-k 32

echo "=== EAGLE-3 TRAINING & UPLOAD COMPLETE — SAFE TO TERMINATE POD! ==="
