#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B-NVFP4A16 on 2x Tesla V100 32GB (TP=2 NVLink, pure-GPU 1M KV + Vision + DFlash2 k=7)
# On 8-GPU V100 servers with two NV2 bridges per quad, pick a directly NVLinked pair (e.g. CUDA_VISIBLE_DEVICES=0,3).
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-NVFP4A16}"
DRAFT_DIR="${DRAFT_DIR:-RadixArk/Qwen4-35B-A3B-Dflash2}"
VENV="${VENV:-.venv}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_SM70_QWEN4_EXP_ONLINE_QPN8=0
export VLLM_SM70_QWEN4_H2048_INT8_QPN8="${VLLM_SM70_QWEN4_H2048_INT8_QPN8:-1}"
export VLLM_SM70_DFLASH2_DRAFT_HOT_VOCAB="${VLLM_SM70_DFLASH2_DRAFT_HOT_VOCAB:-131072}"
export VLLM_SM70_QSA_INDEXER_INT8="${VLLM_SM70_QSA_INDEXER_INT8:-1}"
export VLLM_PLE_CPU_OFFLOAD=0
export VLLM_QWEN4EXP_PLE_HOST_GIB="${VLLM_QWEN4EXP_PLE_HOST_GIB:-10}"

exec "$VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --dtype float16 \
  --host "$HOST" --port "$PORT" \
  --tensor-parallel-size 2 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8_per_token_head \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --chat-template "$MODEL_DIR/tokenizer-compat/chat_template.jinja" \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7}" \
  --kernel-config '{"qsa_host_kv": false, "ple_disk_cascade": false}'
