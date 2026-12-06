#!/usr/bin/env python3
"""Measure BF16-referenced KL divergence, Top-1, and Top-5 agreement on Qwen4 vLLM models."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_logits_kld import read_logits_header, summarize_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="/data/qwen4-eval/kld/bf16_base.logits")
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--chunk-indices", default="")
    ap.add_argument("--split-chunk", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--force-decode-kernels", action="store_true")
    ap.add_argument("--hot-tokens", type=int, default=131072)
    ap.add_argument("--stage-tokens", type=int, default=131072)
    ap.add_argument("--state-blocks", type=int, default=24)
    ap.add_argument("--history-blocks", type=int, default=384)
    ap.add_argument("--label", default="vllm")
    ap.add_argument("--out", default="")
    ap.add_argument("--gate-baseline", default="")
    ap.add_argument("--max-kld-delta", type=float, default=0.003)
    ap.add_argument("--max-top1-drop", type=float, default=0.30)
    args = ap.parse_args()

    with open(args.base, "rb") as fb:
        n_ctx, n_vocab, n_chunk_b, toks_b = read_logits_header(fb)
        base_header_end = fb.tell()
    if args.chunk_indices:
        chunk_list = [int(x) for x in args.chunk_indices.split(",") if x.strip()]
    else:
        chunk_list = list(range(min(args.chunks, n_chunk_b)))
    n_chunk = len(chunk_list)
    first = n_ctx // 2
    n_pos = n_ctx - 1 - first
    nv = 2 * ((n_vocab + 1) // 2) + 4

    # Install MRv2 prompt-logprobs hook before creating LLM
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    if args.force_decode_kernels:
        import vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv as sg
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qgdn
        def _force_decode_semantics(*args, **kwargs) -> bool:
            return True

        sg.use_sm70_decode_graph_semantics = _force_decode_semantics
        qgdn.use_sm70_decode_graph_semantics = _force_decode_semantics
        print("[eval_kld_vllm] Forced decode kernel semantics ON (sg+qgdn; dg untouched)", flush=True)

    capture_state = {"chunks": []}
    orig_compute_prompt_logprobs = PromptLogprobsWorker.compute_prompt_logprobs

    def wrapped_compute_prompt_logprobs(self, logits_fn, *p_args, **p_kwargs):
        def wrapped_logits_fn(hidden_states):
            out = logits_fn(hidden_states)
            if out is not None:
                capture_state["chunks"].append(out.detach())
            return out

        return orig_compute_prompt_logprobs(self, wrapped_logits_fn, *p_args, **p_kwargs)

    PromptLogprobsWorker.compute_prompt_logprobs = wrapped_compute_prompt_logprobs

    kc = {
        "qsa_host_kv": True,
        "qsa_host_kv_dtype": "int8_per_token_head",
        "qsa_host_kv_hot_tokens": args.hot_tokens,
        "qsa_host_kv_hot_dtype": "int8_per_token_head",
        "qsa_host_kv_prefill_stage_tokens": args.stage_tokens,
        "qsa_host_kv_state_blocks": args.state_blocks,
        "qsa_host_kv_history_blocks": args.history_blocks,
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
        kv_cache_dtype="int8_per_token_head",
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        language_model_only=args.language_model_only,
        enforce_eager=args.enforce_eager,
        kernel_config=kc,
    )

    sp = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0)
    device = torch.device("cuda:0")

    all_kld, all_top1, all_r5, all_t5ov, all_nllq, all_nllb, all_dp = [], [], [], [], [], [], []
    with open(args.base, "rb") as fb:
        for idx_c, c in enumerate(chunk_list):
            fb.seek(base_header_end + c * n_pos * nv * 2)
            raw_b = np.fromfile(fb, dtype=np.uint16, count=n_pos * nv).reshape(n_pos, nv)
            capture_state["chunks"].clear()
            prompt_ids = toks_b[c].tolist()
            llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp, use_tqdm=False)

            cat_logits = torch.cat(capture_state["chunks"], dim=0)
            capture_state["chunks"].clear()
            assert cat_logits.shape == (n_ctx - 1, n_vocab), (
                f"chunk {c}: expected {(n_ctx - 1, n_vocab)}, got {tuple(cat_logits.shape)}"
            )
            cand_logits = cat_logits[first : n_ctx - 1].to(device=device, dtype=torch.float32)
            del cat_logits

            logp_c = F.log_softmax(cand_logits, dim=-1)
            del cand_logits

            hb = torch.from_numpy(raw_b[:, :4].view(np.float32)).to(device)
            ub = torch.from_numpy(raw_b[:, 4 : 4 + n_vocab]).to(device)
            logp_b = hb[:, 0:1] * ub.float() + hb[:, 1:2]
            del hb, ub

            mask = logp_b > -16.0
            p_b = torch.where(mask, torch.exp(logp_b), torch.zeros_like(logp_b))
            kld = torch.sum(torch.where(mask, p_b * (logp_b - logp_c), torch.zeros_like(logp_b)), dim=-1)

            top5_b = torch.topk(logp_b, 5, dim=-1).indices
            top5_c = torch.topk(logp_c, 5, dim=-1).indices
            top1 = top5_b[:, 0] == top5_c[:, 0]
            ref_in_top5 = (top5_c == top5_b[:, :1]).any(dim=-1)
            matches = (top5_b.unsqueeze(-1) == top5_c.unsqueeze(-2)).any(dim=-1)
            top5_ov = matches.float().mean(dim=-1)

            targets = torch.from_numpy(toks_b[c, first + 1 : n_ctx].astype(np.int64)).to(device)
            idx = torch.arange(n_pos, device=device)
            nll_b = -logp_b[idx, targets]
            nll_c = -logp_c[idx, targets]
            dp = torch.exp(-nll_c) - torch.exp(-nll_b)

            all_kld.append(kld.cpu().numpy())
            all_top1.append(top1.cpu().numpy())
            all_r5.append(ref_in_top5.cpu().numpy())
            all_t5ov.append(top5_ov.cpu().numpy())
            all_nllq.append(nll_c.cpu().numpy())
            all_nllb.append(nll_b.cpu().numpy())
            all_dp.append(dp.cpu().numpy())
            del logp_b, logp_c, p_b, mask

            if (idx_c + 1) % 4 == 0 or (idx_c + 1) == n_chunk:
                cur_kld = float(np.concatenate(all_kld).mean())
                cur_top1 = 100.0 * float(np.concatenate(all_top1).mean())
                print(
                    f"[kld {args.label}] chunk {idx_c+1}/{n_chunk} (orig={c}): "
                    f"KLD_mean={cur_kld:.6f}, top1={cur_top1:.3f}%",
                    flush=True,
                )

    kld_arr = np.concatenate(all_kld)
    top1_arr = np.concatenate(all_top1)
    r5_arr = np.concatenate(all_r5)
    t5ov_arr = np.concatenate(all_t5ov)
    nllq_arr = np.concatenate(all_nllq)
    nllb_arr = np.concatenate(all_nllb)
    dp_arr = np.concatenate(all_dp)

    split_idx = min(args.split_chunk, n_chunk) * n_pos
    res = {
        "label": args.label,
        "model": args.model,
        "base": args.base,
        "chunks": n_chunk,
        "split_chunk": args.split_chunk,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "force_decode_kernels": args.force_decode_kernels,
        "h2048_int8_qpn8": os.environ.get("VLLM_SM70_QWEN4_H2048_INT8_QPN8", "0"),
        "elapsed_s": round(time.time() - t0, 2),
        "overall": summarize_metrics(kld_arr, top1_arr, r5_arr, t5ov_arr, nllq_arr, nllb_arr, dp_arr),
        "wikitext2": summarize_metrics(
            kld_arr[:split_idx], top1_arr[:split_idx], r5_arr[:split_idx],
            t5ov_arr[:split_idx], nllq_arr[:split_idx], nllb_arr[:split_idx], dp_arr[:split_idx],
        ),
        "code_reasoning": summarize_metrics(
            kld_arr[split_idx:], top1_arr[split_idx:], r5_arr[split_idx:],
            t5ov_arr[split_idx:], nllq_arr[split_idx:], nllb_arr[split_idx:], dp_arr[split_idx:],
        ),
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")

    if args.gate_baseline:
        base_res = json.loads(Path(args.gate_baseline).read_text())
        b_kld = base_res["overall"]["kld_mean"]
        b_top1 = base_res["overall"]["top1_agree_pct"]
        kld_delta = res["overall"]["kld_mean"] - b_kld
        top1_drop = b_top1 - res["overall"]["top1_agree_pct"]
        print(
            f"[GATE] kld_delta={kld_delta:+.6f} (limit +{args.max_kld_delta:.6f}), "
            f"top1_drop={top1_drop:+.3f}% (limit +{args.max_top1_drop:.3f}%)",
            flush=True,
        )
        if kld_delta > args.max_kld_delta or top1_drop > args.max_top1_drop:
            print("[GATE] FAILED!", file=sys.stderr, flush=True)
            sys.exit(2)
        print("[GATE] PASSED!", flush=True)


if __name__ == "__main__":
    main()
