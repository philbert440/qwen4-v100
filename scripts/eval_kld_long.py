#!/usr/bin/env python3
"""Long-context (65K/131K) KLD & Top-1 agreement gate against FP16 QSA reference logits."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_long_context import build_haystack_blocks, make_speed_prompt
from score_logits_kld import summarize_metrics


def exact_prompt_ids(tok, blocks, length: int, seed: int) -> list[int]:
    text, _ = make_speed_prompt(tok, blocks, length + 256, seed=seed)
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < length:
        ids = ids + ids
    return ids[:length]


def eval_pair_metrics(cand_f16: torch.Tensor, ref_f16: torch.Tensor, targets: np.ndarray, device: torch.device) -> dict:
    # Compute in 256-row slices to stay under ~250 MiB transient VRAM
    n_pos = cand_f16.shape[0]
    all_kld, all_top1, all_r5, all_t5ov, all_nllq, all_nllb, all_dp = [], [], [], [], [], [], []
    for s in range(0, n_pos, 256):
        e = min(s + 256, n_pos)
        logp_b = F.log_softmax(ref_f16[s:e].to(device=device, dtype=torch.float32), dim=-1)
        logp_c = F.log_softmax(cand_f16[s:e].to(device=device, dtype=torch.float32), dim=-1)
        mask = logp_b > -16.0
        p_b = torch.where(mask, torch.exp(logp_b), torch.zeros_like(logp_b))
        kld = torch.sum(torch.where(mask, p_b * (logp_b - logp_c), torch.zeros_like(logp_b)), dim=-1)

        top5_b = torch.topk(logp_b, 5, dim=-1).indices
        top5_c = torch.topk(logp_c, 5, dim=-1).indices
        top1 = top5_b[:, 0] == top5_c[:, 0]
        ref_in_top5 = (top5_c == top5_b[:, :1]).any(dim=-1)
        matches = (top5_b.unsqueeze(-1) == top5_c.unsqueeze(-2)).any(dim=-1)
        top5_ov = matches.float().mean(dim=-1)

        tgt = torch.from_numpy(targets[s:e].astype(np.int64)).to(device)
        idx = torch.arange(e - s, device=device)
        nll_b = -logp_b[idx, tgt]
        nll_c = -logp_c[idx, tgt]
        dp = torch.exp(-nll_c) - torch.exp(-nll_b)

        all_kld.append(kld.cpu().numpy())
        all_top1.append(top1.cpu().numpy())
        all_r5.append(ref_in_top5.cpu().numpy())
        all_t5ov.append(top5_ov.cpu().numpy())
        all_nllq.append(nll_c.cpu().numpy())
        all_nllb.append(nll_b.cpu().numpy())
        all_dp.append(dp.cpu().numpy())
        del logp_b, logp_c, p_b, mask

    return summarize_metrics(
        np.concatenate(all_kld),
        np.concatenate(all_top1),
        np.concatenate(all_r5),
        np.concatenate(all_t5ov),
        np.concatenate(all_nllq),
        np.concatenate(all_nllb),
        np.concatenate(all_dp),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/qwen4-models/Qwen4-35B-A3B-NVFP4A16")
    ap.add_argument("--lengths", default="65600,131136")
    ap.add_argument("--tail-pos", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=131200)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--hot-tokens", type=int, default=131072)
    ap.add_argument("--stage-tokens", type=int, default=131072)
    ap.add_argument("--save-ref", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--label", default="cand")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-kld-mean", type=float, default=0.002)
    ap.add_argument("--min-top1-pct", type=float, default=99.0)
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    assert args.save_ref or args.ref, "Must specify --save-ref or --ref"

    ref_data = torch.load(args.ref, map_location="cpu", weights_only=False) if args.ref else None

    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    capture = {"chunks": [], "total_rows": 0, "keep": args.tail_pos}
    orig_compute = PromptLogprobsWorker.compute_prompt_logprobs

    def wrapped_compute(self, logits_fn, *p_args, **p_kwargs):
        def wrapped_logits_fn(hidden_states):
            out = logits_fn(hidden_states)
            if out is not None and out.shape[0] > 0:
                capture["chunks"].append(out.detach().half().cpu())
                capture["total_rows"] += int(out.shape[0])
                while len(capture["chunks"]) > 1:
                    first_len = capture["chunks"][0].shape[0]
                    rem = sum(c.shape[0] for c in capture["chunks"]) - first_len
                    if rem >= capture["keep"]:
                        capture["chunks"].pop(0)
                    else:
                        break
            return out
        return orig_compute(self, wrapped_logits_fn, *p_args, **p_kwargs)

    PromptLogprobsWorker.compute_prompt_logprobs = wrapped_compute

    kc = {
        "qsa_host_kv": True,
        "qsa_host_kv_dtype": "int8_per_token_head",
        "qsa_host_kv_hot_tokens": args.hot_tokens,
        "qsa_host_kv_hot_dtype": "int8_per_token_head",
        "qsa_host_kv_prefill_stage_tokens": args.stage_tokens,
        "qsa_host_kv_state_blocks": 24,
        "qsa_host_kv_history_blocks": 384,
        "ple_disk_cascade": False,
    }

    t0 = time.time()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="float16",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=1,
        block_size=3072,
        mamba_block_size=3072,
        mamba_cache_mode="align",
        kv_cache_dtype="int8_per_token_head",
        gpu_memory_utilization=0.94,
        enable_prefix_caching=True,
        kernel_config=kc,
    )
    sp = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0)
    device = torch.device("cuda:0")

    tok = None
    blocks = None
    if not ref_data:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        blocks = build_haystack_blocks(tok)

    saved = {}
    results = {"label": args.label, "int8_idx": os.environ.get("VLLM_SM70_QSA_INDEXER_INT8", "0"), "hier_idx": os.environ.get("VLLM_SM70_QSA_HIER_INDEXER", "0"), "by_length": {}}

    gate_ok = True
    for L in lengths:
        if ref_data is not None:
            entry = ref_data[str(L)]
            prompt_ids = entry["tokens"]
        else:
            prompt_ids = exact_prompt_ids(tok, blocks, L, seed=L * 131 + 7)
        capture["chunks"].clear()
        capture["total_rows"] = 0
        llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp, use_tqdm=False)
        assert capture["total_rows"] == len(prompt_ids) - 1, f"L={L}: got {capture['total_rows']} vs {len(prompt_ids)-1}"
        tail_f16 = torch.cat(capture["chunks"], dim=0)[-args.tail_pos:].contiguous()
        capture["chunks"].clear()

        if args.save_ref:
            saved[str(L)] = {"tokens": prompt_ids, "logits_f16": tail_f16}
            print(f"[save_ref] L={L} captured tail shape={tuple(tail_f16.shape)}", flush=True)
        if ref_data is not None:
            ref_f16 = entry["logits_f16"]
            targets = np.array(prompt_ids[-tail_f16.shape[0]:], dtype=np.int32)
            overall = eval_pair_metrics(tail_f16, ref_f16, targets, device)
            last64 = eval_pair_metrics(tail_f16[-64:], ref_f16[-64:], targets[-64:], device)
            results["by_length"][str(L)] = {"tail_all": overall, "last_64": last64}
            print(f"[kld_long {args.label} L={L}] tail_all: KLD={overall['kld_mean']:.6f} p99={overall['kld_p99']:.6f} max={overall['kld_max']:.6f} top1={overall['top1_agree_pct']:.3f}% | last_64 (decode kernel): KLD={last64['kld_mean']:.6f} top1={last64['top1_agree_pct']:.3f}%", flush=True)
            if overall["kld_mean"] > args.max_kld_mean or overall["top1_agree_pct"] < args.min_top1_pct or last64["kld_mean"] > args.max_kld_mean or last64["top1_agree_pct"] < args.min_top1_pct:
                gate_ok = False

    if args.save_ref:
        Path(args.save_ref).parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.save_ref)
        print(f"[save_ref] Wrote {args.save_ref}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 2)
    results["gate_passed"] = gate_ok
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    if ref_data is not None and not gate_ok:
        print("[GATE] FAILED!", file=sys.stderr, flush=True)
        sys.exit(2)
    print("[kld_long] DONE OK", flush=True)


if __name__ == "__main__":
    main()
