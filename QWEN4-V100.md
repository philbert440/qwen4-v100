# Qwen4-35B-A3B on Tesla V100 (SM70) — Engineering Recipe & Hill-Climb Notes

## 1. Model & Quantization Recipe

- **Base model**: `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, Apache 2.0, pinned revision `849378c8db0d4537b7c6731738147378729d8920`)
- **Speculative drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (rev `cb9d9b21`, `k=7`)
- **Native 1M context**: `max_model_len = 1,048,576`, `rope_type = "default"`, `rope_theta = 10,000,000` (zero YaRN / RoPE scaling)
- **Calibration corpus**: `1,024 × 2,048` (`2,097,152` tokens): `512` `open-thoughts/OpenThoughts3-1.2M` + `256` `Magpie-Align/Magpie-Reasoning-V1-150K` + `256` `Salesforce/wikitext` (`wikitext-2-raw-v1`), streamed layer-by-layer GPTQ with diagonal-Hessian clipping search from BF16.
- **Preserved source-precision modules**: embeddings (`embed_tokens`), `lm_head`, self-attention, GDN linear attention, shared experts (`shared_expert` / `shared_expert_gate`), router gates (`mlp.gate`), hyper-connections, `mtp`, and vision tower (`visual.*`), plus globally quantized FP8 PLE n-gram tables (`160,003,584` rows across `4` shards = `19.074 GiB`).

## 2. Building from Source (`1Cat-vLLM` 1.6.1)

Base commit: [`1CatAI/1Cat-vLLM`](https://github.com/1CatAI/1Cat-vLLM) `v1.6.1` (`99a9369032d3522ceec5e4e0b89fa22b9fa1dc6a`).
The patch [`patches/1cat-vllm-1.6.1-qwen4-sm70.patch`](./patches/1cat-vllm-1.6.1-qwen4-sm70.patch) (SHA256 `056a277acd085aad04e8f65ecf2c7ed9afba3cda73bf757bc1251cd61dbfdf2f`) modifies `32` files across CUDA/C++ kernels, `flash-attention-v100`, and Python runtime modules:

```bash
git clone https://github.com/1CatAI/1Cat-vLLM.git
cd 1Cat-vLLM
git checkout 99a9369032d3522ceec5e4e0b89fa22b9fa1dc6a
git apply /path/to/1cat-vllm-1.6.1-qwen4-sm70.patch
# Build with CUDA 12.8 and g++-14 targeting SM70
```

Alternatively, install the prebuilt debug-stripped wheel (`sha256: 96280d2fcd35784df56573ae48d428f1bc1fba89e5d3e466b885975df6839754`, `105.43 MB`) from release `qwen4-sm70-20261205-v2` — `.nv_fatbin` device code is preserved intact.

## 3. Hill-Climb Optimizations (Rounds 1–2.5 + Final Long-Context & KLD Rounds)

1. **Rounds 1–2.5 — SM70 Kernels, Replicated `H=2048` MMA HC & Single-Copy Ownership**:
   - `sm70_hc_prefill_peer.py`, `sm70_dflash2_fp16.py`, `qwen3_dflash2.py`, and `flash-attention-v100` (`launch_num_partitions` `1024 -> 9`) eliminated wasted SWA split-K launches and enabled SM70 FP16 DFlash2 paths.
   - Added `csrc/sm70_qwen38_hc_batch.cuh` + `csrc/sm70_turbomind/ops/qwen38_gdn_input_batch_sm70.cu` (`qwen38_sm70_packed_linear` custom op): replicated `H=2048` MMA hyper-connections, split-K4 GDN/QSA input projections, and 80-CTA `shared_up` kernels across `TP=1/2/4`.
   - Fixed single-copy packed weight cleanup in `_release_raw_weight_for_packed`, reclaiming `169.08 MB` on `TP=1` so full `1M` Host-KV + DFlash2 `k=7` + Vision fit cleanly in `32 GB`.
   - Kept `VLLM_SM70_QWEN4_EXP_ONLINE_QPN8=0` mandatory so online QPN8 quantization does not distort activations globally.

2. **`H=2048` Signed-INT8 QPN8 (`VLLM_SM70_QWEN4_H2048_INT8_QPN8=1`)**:
   - Compresses `H=2048, K=128` GDN (`30` layers), QSA (`10` layers), and `out_proj` (`40` layers) weights in single-copy storage while keeping exact FP16 for GDN `b/a` projections (`tp1_single_copy=True`), freeing VRAM on `TP=1` so the hot cache expands from `131,072` to **`262,144` tokens** (`VLM`) or **`393,216` tokens** (`--language-model-only`), and cutting decode HBM2 traffic (`221.42 tok/s` C1 T=0, `154.47 tok/s` C1 T=1 on `1× V100`).

3. **Bounded DFlash2 Draft Hot Vocabulary (`VLLM_SM70_DFLASH2_DRAFT_HOT_VOCAB=131072`)**:
   - Keeps a `131,072`-token hot draft vocabulary (`260.0 MiB` including `33` Qwen4 special tokens) in GPU memory for DFlash2, paired with `qsa_host_kv_draft_hot_tokens=16384` and `--max-num-batched-tokens 8192` on `TP=1`.

4. **`INT8` Compressed QSA Shared-Key Indexer + `FastDivmod` (`VLLM_SM70_QSA_INDEXER_INT8=1`)**:
   - Compresses the QSA shared-key history to `int8_per_token_head` (`[page_size, 128]` int8 + per-token FP16 scales packed as `page_size=768`), cutting KV footprint in half so `262K` hot cache (`256K` prefill staging) fits in VLM mode and `393K` fits in `--language-model-only` on a single `32 GB` V100.
   - Built custom CUDA kernel `csrc/sm70_turbomind/ops/qsa_indexer_sm70.cu` (`_sm70_qsa_indexer_C`) with fused histogram + multi-CTA exact Top-512, lossless `FastDivmod` (`page_size=768`), `0x64806480u` packing, `kv[2]` double-buffering, and early next-tile prefetch (`328.6 -> 289.4 µs` at `M=8 @ 1M`, beating FP16 `320.6 µs`).
   - **Negative finding (abandoned): Phase 2 Hierarchical `G=16` QSA (`VLLM_SM70_QSA_HIER_INDEXER=1`)**. Passed unit and CUDA-graph tests (`>=99%` match) but lost to exact INT8 `run_topk` below `524K` (`0.86x–0.98x`) and only netted `1.15x–1.26x` at `1M` while costing ~95 MiB VRAM; omitted from defaults in favor of lossless `FastDivmod` exact Top-512.

## 4. Long-Context Throughput (`bench_long_context.py`) & V100 Scaling

Measured unthrottled on V100-SXM2-32GB (`DFlash2 k=7`, `8,192` prefill batch on `TP=1`, `4,096` on `TP=4`):

| Context | `1× V100` Baseline (`hot=131K`) | `1× V100` Final VLM (`hot=262K`) | `1× V100` LM-Only (`hot=393K`) | `4× V100` Final (`TP=4`) |
|---:|---:|---:|---:|---:|
| `4,096` | — | `3,783.8 / 161.4 tok/s` (`64.1 steps/s`) | — | — |
| `32,768` | `4,747.6 / 147.6 tok/s` (`ttft 6.90s`) | `4,862.0 / 146.6 tok/s` (`ttft 6.74s`) | `4,958.8 / 131.9 tok/s` (`ttft 6.61s`) | `6,953.7 / 264.4 tok/s` (`ttft 4.71s`) |
| `131,072` | `4,025.1 / 149.6 tok/s` (`ttft 32.56s`) | `4,608.0 / 146.9 tok/s` (`ttft 28.44s`) | `4,716.6 / 142.1 tok/s` (`ttft 27.79s`) | — |
| `262,144` | `3,044.5 / 123.8 tok/s` (`ttft 86.10s`) | `4,196.0 / 114.6 tok/s` (`ttft 62.47s`) | `4,281.9 / 130.1 tok/s` (`ttft 61.22s`) | — |
| `524,288` | `2,039.8 / 113.7 tok/s` (`ttft 257.02s`) | `3,337.2 / 129.4 tok/s` (`ttft 157.10s`, **`+63.6%` pre**) | `3,392.9 / 114.9 tok/s` (`ttft 154.52s`) | `7,039.4 / 211.5 tok/s` (`ttft 74.48s`) |
| `1,048,000` | — | **`2,397.3 / 111.9 tok/s`** (`115.1` e2e, `AL=2.45`, `ttft 437.15s`) | **`2,429.8 / 120.6 tok/s`** (`122.4` e2e, `AL=2.52`, `ttft 431.31s`) | **`6,290.7 / 184.9 tok/s`** (`193.9` e2e, `AL=2.25`, `ttft 166.59s`) |

## 5. BF16 Reference KLD & Top-1 Agreement Verification

Measured against exact `Qwen/Qwen4-35B-A3B` BF16 logits (`score_logits_kld.py`, `eval_kld_vllm.py`, `eval_kld_long.py`):

| Build | Slice | Tokens | KLD Mean | KLD Median | KLD p99 | KLD Max | Top-1 Agree | Ref Top-1 in Top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NVFP4A16` Final INT8 QSA (`QPN8=1`) | `decode8` (`WT2+CR`) | `2,040` | `0.062409` | `0.003660` | `0.8425` | `7.371` | `93.235%` | `99.755%` |
| `NVFP4A16` Final INT8 QSA (`short8`) | `WT2` prefill | `2,040` | `0.064424` | `0.021447` | `0.7387` | `2.409` | `89.804%` | `99.608%` |
| `NVFP4A16` Round B (`H2048 QPN8=1`) | `decode8` (`WT2+CR`) | `2,040` | `0.060341` | `0.003573` | `0.7765` | `8.463` | `93.431%` | `99.559%` |
| `NVFP4A16` Baseline (`QPN8=0`) | `decode8` (`WT2+CR`) | `2,040` | `0.062475` | `0.003541` | `0.9197` | `7.215` | `92.892%` | `99.657%` |
| `NVFP4A16` Round B (`H2048 QPN8=1`) | Prefill (`WT2+CR`) | `8,160` | `0.051476` | `0.008196` | `0.7443` | `8.182` | `92.892%` | `99.804%` |
| `NVFP4A16` Baseline (`QPN8=0`) | Prefill (`WT2+CR`) | `8,160` | `0.049861` | `0.008216` | `0.6916` | `7.761` | `92.855%` | `99.779%` |
| `W4A16-AWQ` | Prefill (`WT2+CR`) | `8,160` | **`0.042714`** | `0.007319` | `0.5787` | `3.625` | `93.284%` | `99.669%` |
| `GGUF IQ4_XS` (`31.73 GB`) | Prefill (`WT2+CR`) | `8,160` | `0.058736` | `0.009218` | `0.8989` | `4.231` | `92.745%` | `99.645%` |
| `GGUF Q4_K_M` (`34.12 GB`) | Prefill (`WT2+CR`) | `8,160` | `0.050277` | `0.007853` | `0.7956` | `4.156` | `93.419%` | `99.755%` |
| `GGUF Q4_K_M bf16prot` | Prefill (`WT2+CR`) | `8,160` | `0.048115` | `0.007885` | `0.7536` | `4.829` | `93.113%` | `99.804%` |
| `GGUF Q5_K_M` (`40.03 GB`) | Prefill (`WT2+CR`) | `8,160` | `0.028123` | `0.004590` | `0.3921` | `2.910` | `94.522%` | `99.877%` |
| `GGUF Q6_K` (`51.28 GB`) | Prefill (`WT2+CR`) | `8,160` | `0.019736` | `0.003252` | `0.2580` | `2.546` | `95.368%` | `99.902%` |
| `GGUF Q8_0` (`59.08 GB`) | Prefill (`WT2+CR`) | `8,160` | **`0.017330`** | `0.002920` | `0.2198` | `3.877` | **`95.686%`** | **`99.914%`** |

- **GGUF BF16-protection audit**: Published GGUFs already keep hyper-connection gates (`hc.*`), GDN `alpha`/`beta`, and PLE conv weights out of 4-bit (in F32/BF16); also protecting `shortconv` + `exp_gate` lowered `Q4_K_M` KLD only slightly (`0.050277 -> 0.048115`, `-4.3%`).
- **Long-context `INT8` QSA KLD**: vs `FP16 bs=3072` (`kld_long_lc3_int8.json`), `65,600`-token tail KLD is `0.013034` (`94.824%` top-1, `99.902%` top5-in) and `131,136`-token tail KLD is `0.011578` (`96.777%` top-1, `99.902%` top5-in), comparable to the FP16 self-repeat floor (`0.011614` at `65.6K`).

## 6. Additional Unthrottled Needle & Script Inventory

### `1M` Native Context Needle-in-a-Haystack (`eval_needle.py`, Final `1× V100` vs `TP=4`)

| Context | Needles | `1× V100` Final Prefill | `1× V100` Final Decode | `4× V100` NVFP4A16 Pre / Dec | `4× V100` AWQ Pre / Dec |
|---|---:|---:|---:|---:|---:|
| `4,096` | PASS | `3,017–4,726 tok/s` | `160.9–205.3 tok/s` | `4,922 / 305.0 tok/s` | `4,557 / 223.2 tok/s` |
| `32,768` | PASS | `4,874–4,963 tok/s` | `113.3–196.8 tok/s` | `7,913 / 341.2 tok/s` | `7,422 / 206.8 tok/s` |
| `131,072` | PASS | `4,576–4,604 tok/s` | `122.6–134.3 tok/s` | `7,777 / 206.0 tok/s` | `7,283 / 145.9 tok/s` |
| `262,144` | PASS | `4,151–4,193 tok/s` | `97.9–122.7 tok/s` | — | — |
| `524,288` | PASS | `3,304 tok/s` | `84.0–93.5 tok/s` | `4,931 / 189.4 tok/s` | `4,782 / 142.1 tok/s` |
| `1,000,000` (5 depths `0.10–0.90`) | PASS | `2,404–2,430 tok/s` | `71.4–92.7 tok/s` (`115.8` gen) | `3,259–3,355 / 142.3 tok/s` | `3,174–3,418 / 137.8 tok/s` |

### Scripts in `scripts/`

- **Launchers**: `serve_nvfp4_tp1.sh`, `serve_nvfp4_tp1_lmonly.sh`, `serve_nvfp4_tp2.sh`, `serve_nvfp4_tp4.sh`, `serve_awq_tp1.sh`, `serve_awq_tp2.sh`, `serve_awq_tp4.sh`
- **Benchmarks & Evals**: `bench_steady.py`, `bench_long_context.py`, `eval_mm_tool.py`, `eval_needle.py`, `eval_ppl.py`, `run_gpqa.py`, `parse_trace.py`, `eval_kld_vllm.py`, `eval_kld_long.py`, `score_logits_kld.py`
