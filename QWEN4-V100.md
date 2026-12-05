# Qwen4-35B-A3B on Tesla V100 (SM70) — Engineering Recipe & Hill-Climb Notes

## 1. Model & Quantization Recipe

- **Base model**: `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, Apache 2.0, pinned revision `849378c8db0d4537b7c6731738147378729d8920`)
- **Speculative drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (rev `cb9d9b21`, `k=7`)
- **Native 1M context**: `max_model_len = 1,048,576`, `rope_type = "default"`, `rope_theta = 10,000,000` (zero YaRN / RoPE scaling)
- **Calibration corpus**: `1,024 × 2,048` (`2,097,152` tokens): `512` `open-thoughts/OpenThoughts3-1.2M` + `256` `Magpie-Align/Magpie-Reasoning-V1-150K` + `256` `Salesforce/wikitext` (`wikitext-2-raw-v1`), streamed layer-by-layer GPTQ with diagonal-Hessian clipping search from BF16.
- **Preserved source-precision modules**: embeddings (`embed_tokens`), `lm_head`, self-attention, GDN linear attention, shared experts (`shared_expert` / `shared_expert_gate`), router gates (`mlp.gate`), hyper-connections, `mtp`, and vision tower (`visual.*`), plus globally quantized FP8 PLE n-gram tables (`160,003,584` rows across `4` shards = `19.074 GiB`).

## 2. Building from Source (`1Cat-vLLM` 1.6.1)

Base commit: [`1CatAI/1Cat-vLLM`](https://github.com/1CatAI/1Cat-vLLM) `v1.6.1` (`99a9369032d3522ceec5e4e0b89fa22b9fa1dc6a`).
The patch [`patches/1cat-vllm-1.6.1-qwen4-sm70.patch`](./patches/1cat-vllm-1.6.1-qwen4-sm70.patch) modifies 23 files across CUDA/C++ kernels, `flash-attention-v100`, and Python runtime modules:

```bash
git clone https://github.com/1CatAI/1Cat-vLLM.git
cd 1Cat-vLLM
git checkout 99a9369032d3522ceec5e4e0b89fa22b9fa1dc6a
git apply /path/to/1cat-vllm-1.6.1-qwen4-sm70.patch
# Build with CUDA 12.8 and g++-14 targeting SM70
```

Alternatively, install the prebuilt debug-stripped wheel (`sha256: 4413b4fac01a14b70f72d16c7ab23d1d118c1192164c64319ca5e17055d1035f`) from release `qwen4-sm70-20261205` — `.nv_fatbin` device code is preserved intact.

## 3. Hill-Climb Optimizations (Rounds 1 → 2 → 2.5)

1. **Round 1 — Prefill, Draft & SWA Paged Decode Fixes**:
   - `sm70_hc_prefill_peer.py`: fixed `_load_libcudart` resolution and added `hidden_size != 2560` guard so `H=2048` Qwen4 avoids the wrong prefill path.
   - `sm70_dflash2_fp16.py` & `qwen3_dflash2.py`: enabled SM70 FP16 DFlash2 paths and restricted multi-rank draft weight sharding while keeping `TP=1` single-copy.
   - `flash-attention-v100` (`flash_decode_paged.cu` & `flash_attn_interface.py`): fixed SWA `launch_num_partitions` (`1024 -> 9`), eliminating wasted split-K launches on sliding-window layers.
   - Note: `VLLM_SM70_QWEN4_EXP_ONLINE_QPN8=0` is kept mandatory so online QPN8 quantization does not distort Qwen4-Exp activations.

2. **Round 2 — Replicated `H=2048` MMA Hyper-Connections & Packed GDN/QSA/`shared_up` Kernels**:
   - Added `csrc/sm70_qwen38_hc_batch.cuh` + `vllm/models/qwen4_exp/nvidia/sm70_fp16_hc.py`: replicated `H=2048` FP32-accumulate MMA hyper-connections without TP communication.
   - Added `csrc/sm70_turbomind/ops/qwen38_gdn_input_batch_sm70.cu` + `vllm/models/qwen4_exp/nvidia/sm70_fp16_gemv.py`: split-K4 packed input projections for GDN and QSA and 80-CTA `shared_up` kernels across `TP=1`, `TP=2`, and `TP=4`.
   - Result on `TP=1`: `cuBLAS/GEMM` kernel time dropped from `6.269` to `1.091 ms/step` (`-82.6%`), total summed kernel time `20.126 -> 17.177 ms/step` (`-14.6%`), median step span `20.393 -> 17.575 ms/step`, `T=1.0` decode jumped `103.86 -> 187.96 tok/s`.
   - Result on `TP=2`: `cuBLAS/GEMM` kernel time dropped from `4.445` to `0.203 ms/step` (`-95.4%`), total summed kernel time `14.473 -> 11.401 ms/step` (`-21.2%`), `C1 T=0` jumped `157.66 -> 253.95 tok/s` (`+61.1%`).

3. **Round 2.5 — `M=1` Dispatch, Graph Safety & `169.08 MB` VRAM Recovery**:
   - Enabled `M >= 1` for `H=2048` packed kernels and guarded with `is_offload_process()`.
   - Registered an opaque `direct_register_custom_op("qwen38_sm70_packed_linear")` operator for clean `torch.compile` / CUDA graph capture.
   - Fixed single-copy packed weight ownership on `TP=1`: cleared `eg_proj._sm70_dense_state` in `_release_raw_weight_for_packed` (`sm70_fp16_gemv.py`), freeing `169.08 MB` of pinned raw FP16 weights so full `1M` Host-KV (`1,148,874` tokens) fits alongside DFlash2 `k=7` and the vision tower in one `32 GB` V100.

4. **Round 3 Boundary Probes (Why These Defaults Are Locked)**:
   - **`TP=1` Host-KV hot cache `262144` vs `131072`**: `262144` needs `1.53 + 1.75 = 3.28 GiB > 2.52 GiB` available on `TP=1` and is rejected cleanly. `131072` is the maximum fitting hot cache on `TP=1` NVFP4A16.
   - **DFlash2 `k=5` vs `k=7`**: `k=5` fails `sm70_dflash2_verifier_qualified` (`num_speculative_tokens in (7, 15)`), which disables `sm70_gdn_spec_replay` and doubles active state blocks (`21 -> 41`). `k=7` is locked across all `TP` configs.
   - **PLE placement on `TP=1/2` (`ple_disk_cascade=false`)**: Explicitly set `VLLM_QWEN4EXP_PLE_HOST_GIB=20` (`TP=1`) or `10` (`TP=2`) with `VLLM_PLE_CPU_OFFLOAD=0` so all `19.07 GiB` (`9.54 GiB`/rank on `TP=2`) stays in pinned host RAM rather than consuming GPU VRAM. Without `VLLM_QWEN4EXP_PLE_HOST_GIB=10`, auto-placement kept `8.48 GiB`/rank on GPU for `AWQ TP=2` and starved KV admission (`3.75 < 8.63 GiB`).

## 4. V100 Theoretical Ceiling & Bottleneck Analysis

- On 4× V100-SXM2-32GB (`~813 GB/s` sustained HBM2 copy ceiling per card; NVLink 300 GB/s total bidirectional):
  - At `TP=4` with `DFlash2 k=7`, `NVFP4A16` achieves `~7.85 ms/step` (`302–397 tok/s` C1, up to `784 tok/s` C8) with `~7.9 ms/step` of multi-rank synchronization / host-launch gaps visible in CUPTI (`10.02 ms` kernel time vs `17.2 ms` profiled step span).
  - Going from `TP=1` (`17.18 ms/step` kernel sum) → `TP=2` (`11.40 ms/step`) → `TP=4` (`10.02 ms/step` kernel sum, `7.85 ms` unprofiled) tracks active weight + KV bandwidth scaling while NVLink barriers (`~1.57 ms/step` collective time in baseline profile) set the per-step floor on `TP=4`.
  - Moving from `NVFP4A16` to `W4A16-AWQ` costs `~20–40%` decode throughput (`253` vs `302–397` C1, `609` vs `762–784` C8) because AWQ uses 4-byte g32 scale/bias metadata (`+1.89 GiB` on TP=1, higher HBM2 weight traffic), while scoring virtually identically on quality (`85.35%` vs `84.85%` GPQA Diamond; `6.7083` vs `6.7006` WikiText-2 PPL).

## 5. Full Unthrottled Measurements

### `1M` Native Context Needle-in-a-Haystack (`eval_needle.py`, `TP=4`)

| Context | Needles | NVFP4A16 Prefill | NVFP4A16 Decode | AWQ Prefill | AWQ Decode |
|---|---:|---:|---:|---:|---:|
| `4,096` | `1/1` | `4,922 tok/s` | `304.98 tok/s` | `4,557 tok/s` | `223.23 tok/s` |
| `32,768` | `1/1` | `7,913 tok/s` | `341.18 tok/s` | `7,422 tok/s` | `206.79 tok/s` |
| `131,072` | `1/1` | `7,777 tok/s` | `206.00 tok/s` | `7,283 tok/s` | `145.88 tok/s` |
| `524,288` | `1/1` | `4,931 tok/s` | `189.41 tok/s` | `4,782 tok/s` | `142.08 tok/s` |
| `1,000,000` (5 depths `0.10–0.90`) | `5/5` | `3,259–3,355 tok/s` | **`142.33 tok/s`** | `3,174–3,418 tok/s` | **`137.82 tok/s`** |

On `1× V100` (`TP=1` NVFP4A16 Host-KV `131K`), all `9/9` needles also pass up to `1M` with `73.0 tok/s` decode (`2,409 tok/s` prefill at `1M`).
