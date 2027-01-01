#!/usr/bin/env bash
# RunPod 1-Command Launcher: Trains BOTH pure-GQA Chamfer Assistant Turbo models
# (`chamfer-assistant-4b-turbo` from Qwen3-4B-Instruct-2507 AND `chamfer-assistant-1.7b-turbo`
# from Qwen3-1.7B) back-to-back in BF16 (~1.0-1.5 hr total on 1x L40S/A100/5090/A6000/A40!).
#
# Usage on pod:
#   export HF_TOKEN="hf_..."
#   bash /workspace/runpod_launch_turbo_both.sh
#
# Optional env overrides:
#   MODELS="4b 1.7b"   (default: trains both; set MODELS="4b" for 4B only)
#   HF_ORG="Feleir"    (default: Feleir)
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
HF_ORG="${HF_ORG:-Feleir}"
DATASET_REPO="${DATASET_REPO:-${HF_ORG}/chamfer-assistant-4b-dataset}"
MODELS="${MODELS:-4b 1.7b}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: Set HF_TOKEN before launching so BF16 checkpoints upload automatically." >&2
  exit 1
fi

echo "=== [1/3] Installing pure-GQA PyTorch deps (zero custom CUDA kernels needed!) ==="
pip install --break-system-packages -q --upgrade "transformers>=4.51.0" accelerate bitsandbytes huggingface_hub safetensors sentencepiece

VRAM_GB=$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))' 2>/dev/null || echo 40)
GPU_NAME=$(python3 -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null || echo "unknown")
echo "Detected GPU: ${GPU_NAME} (${VRAM_GB} GB VRAM)"

if (( VRAM_GB >= 70 )); then
  MB_4B=4; GA_4B=4; OPT_4B="adamw"
  MB_17B=8; GA_17B=2; OPT_17B="adamw"
elif (( VRAM_GB >= 40 )); then
  MB_4B=2; GA_4B=8; OPT_4B="adamw8bit"
  MB_17B=4; GA_17B=4; OPT_17B="adamw8bit"
else
  # 32 GB (e.g. RTX 5090): tight micro-batch=1 + adamw8bit keeps 4B peak ~27-28 GB
  MB_4B=1; GA_4B=16; OPT_4B="adamw8bit"
  MB_17B=4; GA_17B=4; OPT_17B="adamw8bit"
fi

SCRIPT_PATH="${SCRIPT_PATH:-/workspace/train_runpod_qwen3_turbo_assistant.py}"

for M in ${MODELS}; do
  if [[ "$M" == "4b" ]]; then
    echo "=== [2/3] Training chamfer-assistant-4b-turbo (Qwen/Qwen3-4B-Instruct-2507, mb=${MB_4B}x${GA_4B}, opt=${OPT_4B}) ==="
    python3 "${SCRIPT_PATH}" \
      --base-model "Qwen/Qwen3-4B-Instruct-2507" \
      --dataset-repo "${DATASET_REPO}" \
      --sft-file "chamfer_assistant_turbo_sft.jsonl" \
      --orpo-file "chamfer_assistant_turbo_orpo.jsonl" \
      --output-dir "/workspace/chamfer-assistant-4b-turbo-bf16" \
      --hf-upload-repo "${HF_ORG}/chamfer-assistant-4b-turbo-bf16" \
      --max-seq-len 2048 \
      --sft-lr 2.0e-5 \
      --orpo-lr 8.0e-6 \
      --orpo-lambda 0.15 \
      --micro-batch "${MB_4B}" \
      --grad-accum "${GA_4B}" \
      --optimizer "${OPT_4B}"
    rm -rf /workspace/chamfer-assistant-4b-turbo-bf16
  elif [[ "$M" == "1.7b" ]]; then
    echo "=== [3/3] Training chamfer-assistant-1.7b-turbo (Qwen/Qwen3-1.7B, mb=${MB_17B}x${GA_17B}, opt=${OPT_17B}) ==="
    python3 "${SCRIPT_PATH}" \
      --base-model "Qwen/Qwen3-1.7B" \
      --dataset-repo "${DATASET_REPO}" \
      --sft-file "chamfer_assistant_turbo_sft.jsonl" \
      --orpo-file "chamfer_assistant_turbo_orpo.jsonl" \
      --output-dir "/workspace/chamfer-assistant-1.7b-turbo-bf16" \
      --hf-upload-repo "${HF_ORG}/chamfer-assistant-1.7b-turbo-bf16" \
      --max-seq-len 2048 \
      --sft-lr 2.5e-5 \
      --orpo-lr 1.0e-5 \
      --orpo-lambda 0.15 \
      --micro-batch "${MB_17B}" \
      --grad-accum "${GA_17B}" \
      --optimizer "${OPT_17B}"
    rm -rf /workspace/chamfer-assistant-1.7b-turbo-bf16
  else
    echo "Unknown model tag: $M (expected '4b' or '1.7b')" >&2
    exit 1
  fi
done

echo "=== ALL TURBO RUNS COMPLETE & UPLOADED — SAFE TO TERMINATE POD! ==="
