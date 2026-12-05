#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B-AWQ on 1x Tesla V100 32GB (TP=1, native 1M context + DFlash2 k=7, text-only)
# Note: AWQ g32 4-byte scale/zero adds ~1.89 GiB vs NVFP4A16 on TP=1, so DFlash2 k=7 + 1M uses --language-model-only.
# For multimodal Vision at 1M on TP=1 with AWQ, omit --language-model-only and --speculative-config (plain decode).
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-AWQ}"
DRAFT_DIR="${DRAFT_DIR:-RadixArk/Qwen4-35B-A3B-Dflash2}"
VENV="${VENV:-.venv}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_SM70_QWEN4_EXP_ONLINE_QPN8=0
export VLLM_PLE_CPU_OFFLOAD=0
export VLLM_QWEN4EXP_PLE_HOST_GIB="${VLLM_QWEN4EXP_PLE_HOST_GIB:-20}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --dtype float16 \
  --host "$HOST" --port "$PORT" \
  --language-model-only \
  --max-model-len 1048576 \
  --kv-cache-dtype int8_per_token_head \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.97 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --chat-template "$MODEL_DIR/tokenizer-compat/chat_template.jinja" \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7}" \
  --kernel-config '{"qsa_host_kv": true, "qsa_host_kv_dtype": "int8_per_token_head", "qsa_host_kv_hot_tokens": 32768, "qsa_host_kv_hot_dtype": "int8_per_token_head", "qsa_host_kv_prefill_stage_tokens": 32768, "qsa_host_kv_state_blocks": 22, "qsa_host_kv_history_blocks": 345, "ple_disk_cascade": false}'
