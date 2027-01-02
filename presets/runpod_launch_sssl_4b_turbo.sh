#!/usr/bin/env bash
# RunPod 1-Command Launcher: Option 4 (`SSSL` 9L Full + 27S Sliding W=512 + 8 Sinks)
# Architectural Conversion + `nanochat` Split Muon/AdamW + BOS Best-Fit Packing + Gated RL.
#
# Expected runtime on 1x A100 80GB PCIe: ~45-52 min (~$1.60-$1.85 total).
# Expected runtime on 1x H100 80GB PCIe: ~30-35 min (~$1.65 total).
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
HF_ORG="${HF_ORG:-Feleir}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: Set HF_TOKEN before launching so the trained SSSL model uploads automatically." >&2
  exit 1
fi

echo "=== [1/2] Checking PyTorch deps ==="
python3 -c 'import transformers, accelerate, datasets, huggingface_hub, safetensors, sentencepiece' 2>/dev/null || \
  pip install --break-system-packages -q --upgrade "transformers>=4.51.0" accelerate datasets huggingface_hub safetensors sentencepiece

VRAM_GB=$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))' 2>/dev/null || echo 80)
GPU_NAME=$(python3 -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null || echo "unknown")
echo "Detected GPU: ${GPU_NAME} (${VRAM_GB} GB VRAM)"

if (( VRAM_GB >= 70 )); then
  MBS=2; GA=4
else
  MBS=1; GA=8
fi

echo "=== [2/2] Running Option 4: SSSL Conversion + Muon + Best-Fit Packing + Gated RL (mbs=${MBS}, ga=${GA}) ==="
python3 /workspace/train_runpod_sssl_4b_turbo.py \
  --base-model "${HF_ORG}/chamfer-assistant-4b-turbo-bf16" \
  --dataset-repo "${HF_ORG}/chamfer-assistant-4b-dataset" \
  --output-dir "/workspace/chamfer-assistant-4b-turbo-sssl-bf16" \
  --hf-upload-repo "${HF_ORG}/chamfer-assistant-4b-turbo-sssl-bf16" \
  --window-size 512 \
  --keep-sinks 8 \
  --max-seq-len 2560 \
  --n-synth-long 1200 \
  --n-sft-rows 1400 \
  --n-ultrachat 600 \
  --epochs 2 \
  --micro-batch-size "${MBS}" \
  --grad-accum "${GA}" \
  --matrix-lr 4.0e-5 \
  --scalar-lr 1.5e-5 \
  --top-k 64 \
  --rl-prompts 180 \
  --rl-group-size 8 \
  --rl-lr 8.0e-6

echo "=== OPTION 4 SSSL TRAINING & UPLOAD COMPLETE — SAFE TO TERMINATE POD! ==="
