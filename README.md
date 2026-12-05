# qwen4-v100

Hill-climbed SM70 (Tesla V100 32GB) inference engine patch, prebuilt Python 3.12 CUDA 12.8 wheel (`1cat-vllm 1.6.1+cu128.qwen4sm70`), launch recipes, and reproducible benchmark/evaluation harness for **`Qwen/Qwen4-35B-A3B`** across **1×, 2×, and 4× V100-SXM2-32GB** at full native **1,048,576-token** context with `DFlash2` (`k=7`) speculative decoding.

> **Important hardware finding:** Early runs on a hot quad thermal-throttled GPUs from `1530 MHz` down to `~1245 MHz` at `83°C` (`SW Thermal Slowdown: Active`). All final results here were measured unthrottled at `1530 MHz` SM / `1026 MHz` HBM2 (`28–48°C`, `0 µs` thermal slowdown, `0` uncorrected volatile ECC errors).

## Published Artifacts

- **GitHub Release (`qwen4-sm70-20261205`)**: [`1cat_vllm-1.6.1+cu128.qwen4sm70-cp312-cp312-linux_x86_64.whl`](https://github.com/philbert440/qwen4-v100/releases/tag/qwen4-sm70-20261205) (`105.24 MB`, debug-stripped with `.nv_fatbin` preserved), `1cat-vllm-1.6.1-qwen4-sm70.patch`, and `SHA256SUMS`
- **Hugging Face Checkpoints (`Qwen/Qwen4-35B-A3B` rev `849378c8db0d4537b7c6731738147378729d8920`)**:
  - [`philbert440/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/philbert440/Qwen4-35B-A3B-NVFP4A16) (`46.91 GB` — GPTQ E2M1 g16, fits 1×/2×/4× V100 with Vision + DFlash2 + 1M)
  - [`philbert440/Qwen4-35B-A3B-AWQ`](https://huggingface.co/philbert440/Qwen4-35B-A3B-AWQ) (`47.42 GB` — GPTQ W4A16-AWQ g32, fits 1× `--language-model-only` and 2×/4× V100 with Vision + DFlash2 + 1M)
  - [`philbert440/Qwen4-35B-A3B-GGUF`](https://huggingface.co/philbert440/Qwen4-35B-A3B-GGUF) (`220.04 GB` — `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `MTP-Q8_0`, `mmproj-{BF16,F16}`)
  - [`philbert440/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/philbert440/Qwen4-35B-A3B-MLX-4bit) (`34.91 GB` — `4.986` bpw mixed 4/5/8-bit g64 affine)
  - [`philbert440/Qwen4-35B-A3B-MLX-6bit`](https://huggingface.co/philbert440/Qwen4-35B-A3B-MLX-6bit) (`46.74 GB` — `6.677` bpw mixed 6/8-bit g64 affine)

## Summary Benchmarks (Unthrottled 32 GB V100-SXM2, Native 1M Context + DFlash2 `k=7`)

| Format | Config | `C1 T=0` (tok/s) | `C1 T=1` (tok/s) | Multi-Stream (`C2 / C4 / C8`) | `1M` Decode / Needle | GPQA Diamond (`198`) | WikiText-2 PPL |
|---|---|---:|---:|---:|---:|---:|---:|
| **NVFP4A16** | **1× V100 (TP=1, Host-KV)** | `142.3–179.4` | `188.0` | — | `73.0 tok/s` · **9/9** | — | **`6.7006`** |
| **NVFP4A16** | **2× V100 (TP=2 NV2)** | **`254.0`** | `174.1` | `338.2 / 487.8 / —` | — | — | `6.7006` |
| **NVFP4A16** | **4× V100 (TP=4)** | `302.0–396.7` | `250.8–289.4` | `419.2–435.4 / 598.0–608.6 / 761.8–784.1` | **`142.3 tok/s`** · **9/9** | **`168/198 (84.85%)`** | `6.7006` |
| **W4A16-AWQ** | **1× V100 (TP=1, text-only)** | `119.8–124.5` | `99.1` | — | `9/9` (plain+ViT v1.6.0) | — | `6.7083` |
| **W4A16-AWQ** | **2× V100 (TP=2 NV2)** | `165.7–166.4` | `129.8` | `235.9 / 342.7 / —` | — | — | `6.7083` |
| **W4A16-AWQ** | **4× V100 (TP=4)** | `252.5–253.2` | `198.9` | `324.3 / 429.3 / 608.9` | **`137.8 tok/s`** · **9/9** | **`169/198 (85.35%)`** | `6.7083` |

## Quick Start

```bash
TAG=qwen4-sm70-20261205
WHEEL=1cat_vllm-1.6.1+cu128.qwen4sm70-cp312-cp312-linux_x86_64.whl
gh release download "$TAG" -R philbert440/qwen4-v100 -D qwen4-release -p "$WHEEL" -p SHA256SUMS
(cd qwen4-release && sha256sum -c --ignore-missing SHA256SUMS)

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "./qwen4-release/$WHEEL" ninja

hf download philbert440/Qwen4-35B-A3B-NVFP4A16 --local-dir ./Qwen4-35B-A3B-NVFP4A16
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21 --local-dir ./Qwen4-35B-A3B-Dflash2

./scripts/serve_nvfp4_tp4.sh
```

See [QWEN4-V100.md](./QWEN4-V100.md) for the full SM70 hill-climb breakdown, Round 3 boundary probes, V100 theoretical ceiling analysis, source build instructions, and `TP=1/2/4` flags.
