# qwen4-v100

Hill-climbed SM70 (Tesla V100 32GB) inference engine patch, prebuilt Python 3.12 CUDA 12.8 wheel (`1cat-vllm 1.6.1+cu128.qwen4sm70`), launch recipes, and reproducible benchmark/KLD evaluation harness for **`Qwen/Qwen4-35B-A3B`** across **1×, 2×, and 4× V100-SXM2-32GB** at full native **1,048,576-token** context with `DFlash2` (`k=7`) speculative decoding.

> **Important hardware finding:** Early runs on a hot quad thermal-throttled GPUs from `1530 MHz` down to `~1245 MHz` at `83°C` (`SW Thermal Slowdown: Active`). All final results here were measured unthrottled at `1530 MHz` SM / `1026 MHz` HBM2 (`28–51°C`, `0 µs` thermal slowdown, `0` uncorrected volatile ECC errors).

## Published Artifacts

- **GitHub Release (`qwen4-sm70-20261205-v2`)**: [`1cat_vllm-1.6.1+cu128.qwen4sm70-cp312-cp312-linux_x86_64.whl`](https://github.com/philbert440/qwen4-v100/releases/tag/qwen4-sm70-20261205-v2) (`105.43 MB`, debug-stripped with `.nv_fatbin` preserved; SHA256 `96280d2fcd35784df56573ae48d428f1bc1fba89e5d3e466b885975df6839754`), [`1cat-vllm-1.6.1-qwen4-sm70.patch`](./patches/1cat-vllm-1.6.1-qwen4-sm70.patch) (`32` files, `251 KB`; SHA256 `056a277acd085aad04e8f65ecf2c7ed9afba3cda73bf757bc1251cd61dbfdf2f`), and [`SHA256SUMS`](./SHA256SUMS)
- **Hugging Face Checkpoints (`Qwen/Qwen4-35B-A3B` rev `849378c8db0d4537b7c6731738147378729d8920`)**:
  - [`philbert440/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/philbert440/Qwen4-35B-A3B-NVFP4A16) (`46.91 GB` — GPTQ E2M1 g16, fits 1×/2×/4× V100 with Vision + DFlash2 + 1M)
  - [`philbert440/Qwen4-35B-A3B-AWQ`](https://huggingface.co/philbert440/Qwen4-35B-A3B-AWQ) (`47.42 GB` — GPTQ W4A16-AWQ g32, fits 1× `--language-model-only` and 2×/4× V100 with Vision + DFlash2 + 1M)
  - [`philbert440/Qwen4-35B-A3B-GGUF`](https://huggingface.co/philbert440/Qwen4-35B-A3B-GGUF) (`220.04 GB` — `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `MTP-Q8_0`, `mmproj-{BF16,F16}`)
  - [`philbert440/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/philbert440/Qwen4-35B-A3B-MLX-4bit) (`34.91 GB` — `4.986` bpw mixed 4/5/8-bit g64 affine)
  - [`philbert440/Qwen4-35B-A3B-MLX-6bit`](https://huggingface.co/philbert440/Qwen4-35B-A3B-MLX-6bit) (`46.74 GB` — `6.677` bpw mixed 6/8-bit g64 affine)

## Summary Benchmarks (Unthrottled 32 GB V100-SXM2, Native 1M Context + DFlash2 `k=7`)

| Format | Config | `C1 T=0` (tok/s) | `C1 T=1` (tok/s) | Multi-Stream (`C2 / C4 / C8`) | `1M` Decode / Needle | GPQA Diamond (`198`) | WikiText-2 PPL | KLD vs BF16 (`8,160` tok) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **NVFP4A16** | **1× V100 (TP=1, VLM + Host-KV `262K`)** | **`221.4`** (`AL=3.28`) | **`154.5`** (`AL=2.78`) | — | **`115.8 tok/s`** (`111.9` LC) · **10/10** | **`168/198 (84.85%)`** (`85.35%` len.) | **`6.6919`** (`578` win) | `0.0515` prefill · `0.0624` dec8 |
| **NVFP4A16** | **1× V100 (TP=1, LM-only + Host-KV `393K`)** | — | — | — | **`120.6 tok/s`** (`122.4` e2e @ `1M`) | — | — | — |
| **NVFP4A16** | **2× V100 (TP=2 NV2)** | **`254.0`** | `174.1` | `338.2 / 487.8 / —` | `3/3` mm+tool PASS | — | — | — |
| **NVFP4A16** | **4× V100 (TP=4)** | **`302.0`** | **`250.8`** | `419.2 / 608.6 / 761.8` | **`184.9 tok/s`** (`193.9` e2e @ `1M`) · **9/9** | **`168/198 (84.85%)`** | `6.6919` | `0.0499` baseline |
| **W4A16-AWQ** | **1× V100 (TP=1, text-only)** | `119.8` | `99.1` | — | `9/9` (plain+ViT v1.6.0) | — | `6.7083` | **`0.0427`** (`93.28%` top-1) |
| **W4A16-AWQ** | **2× V100 (TP=2 NV2)** | `166.4` | `129.8` | `235.9 / 342.7 / —` | — | — | `6.7083` | `0.0427` |
| **W4A16-AWQ** | **4× V100 (TP=4)** | `252.7` | `198.9` | `324.3 / 429.3 / 608.9` | **`137.8 tok/s`** · **9/9** | **`169/198 (85.35%)`** | `6.7083` | `0.0427` |

## Long-Context Scaling (`bench_long_context.py`, Unthrottled V100 + `INT8` QSA + `H2048 INT8 QPN8` + `DFlash2`)

| Context | `1× V100` Baseline (`hot=131K`) Pre / Dec | `1× V100` Final VLM (`hot=262K`) Pre / Dec | `1× V100` LM-Only (`hot=393K`) Pre / Dec | `4× V100` Final (`TP=4`) Pre / Dec |
|---:|---:|---:|---:|---:|
| `4,096` | — | `3,784 / 161.4 tok/s` | — | — |
| `32,768` | `4,748 / 147.6 tok/s` | `4,862 / 146.6 tok/s` | `4,959 / 131.9 tok/s` | `6,954 / 264.4 tok/s` |
| `131,072` | `4,025 / 149.6 tok/s` | `4,608 / 146.9 tok/s` (`+14.5%` pre) | `4,717 / 142.1 tok/s` | — |
| `262,144` | `3,044 / 123.8 tok/s` | `4,196 / 114.6 tok/s` (`+37.8%` pre) | `4,282 / 130.1 tok/s` | — |
| `524,288` | `2,040 / 113.7 tok/s` | `3,337 / 129.4 tok/s` (**`+63.6%` prefill**) | `3,393 / 114.9 tok/s` | `7,039 / 211.5 tok/s` |
| `1,048,000` | — | **`2,397 / 111.9 tok/s`** (`115.1` e2e) | **`2,430 / 120.6 tok/s`** (`122.4` e2e) | **`6,291 / 184.9 tok/s`** (`193.9` e2e) |

## BF16 Reference KLD & Top-1 Agreement Gate

All builds verified against `Qwen/Qwen4-35B-A3B` BF16 reference logits across `8,160` fixed tokens (`4,080` WikiText-2 + `4,080` Code/Reasoning, or `2,040` tokens for `decode8`), plus long-context `INT8` QSA KLD (`eval_kld_long.py`):

| Build / Quant | Tokens | KLD Mean | KLD Median | KLD p99 | Top-1 Agree | Ref Top-1 in Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| `NVFP4A16` Final INT8 QSA (`decode8`) | `2,040` | `0.062409` | `0.003660` | `0.8425` | `93.235%` | `99.755%` |
| `NVFP4A16` Round B (`H2048 QPN8`, `decode8`) | `2,040` | `0.060341` | `0.003573` | `0.7765` | `93.431%` | `99.559%` |
| `NVFP4A16` Baseline prefill | `8,160` | `0.049861` | `0.008216` | `0.6916` | `92.855%` | `99.779%` |
| `W4A16-AWQ` prefill | `8,160` | **`0.042714`** | `0.007319` | `0.5787` | `93.284%` | `99.669%` |
| `GGUF IQ4_XS` (`31.73 GB`) | `8,160` | `0.058736` | `0.009218` | `0.8989` | `92.745%` | `99.645%` |
| `GGUF Q4_K_M` (`34.12 GB`) | `8,160` | `0.050277` | `0.007853` | `0.7956` | `93.419%` | `99.755%` |
| `GGUF Q4_K_M` (`bf16prot` test) | `8,160` | `0.048115` | `0.007885` | `0.7536` | `93.113%` | `99.804%` |
| `GGUF Q5_K_M` (`40.03 GB`) | `8,160` | `0.028123` | `0.004590` | `0.3921` | `94.522%` | `99.877%` |
| `GGUF Q6_K` (`51.28 GB`) | `8,160` | `0.019736` | `0.003252` | `0.2580` | `95.368%` | `99.902%` |
| `GGUF Q8_0` (`59.08 GB`) | `8,160` | **`0.017330`** | `0.002920` | `0.2198` | **`95.686%`** | **`99.914%`** |

Long-context `INT8` QSA indexer vs `FP16 bs=3072` reference (`eval_kld_long.py`): `0.013034` KLD (`94.824%` top-1) at `65,600` tokens and `0.011578` KLD (`96.777%` top-1) at `131,136` tokens — essentially at the non-deterministic FP16 self-repeat floor (`0.011614` KLD at `65.6K`).

## Quick Start

```bash
TAG=qwen4-sm70-20261205-v2
WHEEL=1cat_vllm-1.6.1+cu128.qwen4sm70-cp312-cp312-linux_x86_64.whl
gh release download "$TAG" -R philbert440/qwen4-v100 -D qwen4-release -p "$WHEEL" -p SHA256SUMS
(cd qwen4-release && sha256sum -c --ignore-missing SHA256SUMS)

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "./qwen4-release/$WHEEL" ninja

hf download philbert440/Qwen4-35B-A3B-NVFP4A16 --local-dir ./Qwen4-35B-A3B-NVFP4A16
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21 --local-dir ./Qwen4-35B-A3B-Dflash2

# 1x V100 (VLM + 1M context, hot_tokens=262144) or use serve_nvfp4_tp1_lmonly.sh (hot=393216)
./scripts/serve_nvfp4_tp1.sh
```

See [QWEN4-V100.md](./QWEN4-V100.md) for the full SM70 hill-climb & long-context architecture notes, KLD gate breakdown, script inventory, and `TP=1/2/4` flags.
