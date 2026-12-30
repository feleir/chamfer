#!/usr/bin/env bash
set -euo pipefail

# RunPod 1x H100 / A100 80GB one-shot launcher for Chamfer Assistant 4B (BF16 full SFT + ORPO)
# Usage on pod: HF_TOKEN=hf_xxx bash presets/runpod_launch_4b_assistant.sh

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

echo "=== [1/3] Checking GPU & installing transformers>=5.0 + hf_transfer ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m pip install --break-system-packages -q --upgrade "transformers>=5.0.0" accelerate safetensors huggingface_hub hf_transfer flash-linear-attention
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== [2/3] Launching full-parameter BF16 SFT + ORPO training ==="
python3 presets/train_runpod_qwen35_4b_assistant.py \
  --base-model Qwen/Qwen3.5-4B \
  --dataset-repo Feleir/chamfer-assistant-4b-dataset \
  --output-dir /workspace/chamfer-assistant-4b-bf16 \
  --hf-upload-repo Feleir/chamfer-assistant-4b-bf16 \
  --max-seq-len 3072 \
  --sft-lr 1.5e-5 --sft-epochs 1 \
  --orpo-lr 6.0e-6 --orpo-lambda 0.15 --orpo-epochs 1 \
  --grad-accum 16 "$@"

echo "=== [3/3] ALL DONE — YOU CAN TERMINATE THIS RUNPOD INSTANCE NOW ==="
