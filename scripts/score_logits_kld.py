#!/usr/bin/env python3
"""Score candidate llama-perplexity --save-all-logits binary against BF16 reference logits."""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch


def read_logits_header(f):
    magic = f.read(8)
    if magic != b"_logits_":
        raise ValueError(f"Bad magic: {magic!r}")
    n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
    tokens = np.fromfile(f, dtype=np.int32, count=n_chunk * n_ctx)
    if tokens.size != n_chunk * n_ctx:
        raise EOFError("Truncated token array in logits file")
    return int(n_ctx), int(n_vocab), int(n_chunk), tokens.reshape(n_chunk, n_ctx)


def summarize_metrics(
    kld: np.ndarray,
    top1: np.ndarray,
    ref_in_top5: np.ndarray,
    top5_ov: np.ndarray,
    nll_q: np.ndarray,
    nll_b: np.ndarray,
    dp: np.ndarray,
) -> dict:
    n = int(kld.size)
    if n == 0:
        return {"count": 0}
    kld_mean = float(kld.mean())
    kld_se = float(kld.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    nll_q_m = float(nll_q.mean())
    nll_b_m = float(nll_b.mean())
    top1_p = float(top1.mean())
    top1_se = float(math.sqrt(max(0.0, top1_p * (1.0 - top1_p) / max(1, n - 1))))
    return {
        "count": n,
        "ppl_q": round(math.exp(nll_q_m), 6),
        "ppl_base": round(math.exp(nll_b_m), 6),
        "ln_ppl_ratio": round(nll_q_m - nll_b_m, 6),
        "kld_mean": round(kld_mean, 6),
        "kld_se": round(kld_se, 6),
        "kld_median": round(float(np.median(kld)), 6),
        "kld_p95": round(float(np.percentile(kld, 95.0)), 6),
        "kld_p99": round(float(np.percentile(kld, 99.0)), 6),
        "kld_max": round(float(kld.max()), 6),
        "top1_agree_pct": round(100.0 * top1_p, 3),
        "top1_agree_se_pct": round(100.0 * top1_se, 3),
        "ref_top1_in_top5_pct": round(100.0 * float(ref_in_top5.mean()), 3),
        "top5_overlap_pct": round(100.0 * float(top5_ov.mean()), 3),
        "rms_dp_pct": round(100.0 * float(math.sqrt(np.mean(dp * dp))), 4),
        "max_abs_dp_pct": round(100.0 * float(np.max(np.abs(dp))), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--split-chunk", type=int, default=16)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(args.base, "rb") as fb, open(args.cand, "rb") as fc:
        n_ctx, n_vocab, n_chunk_b, toks_b = read_logits_header(fb)
        n_ctx_c, n_vocab_c, n_chunk_c, toks_c = read_logits_header(fc)
        assert (n_ctx, n_vocab) == (n_ctx_c, n_vocab_c), (n_ctx, n_vocab, n_ctx_c, n_vocab_c)
        n_chunk = min(args.chunks, n_chunk_b, n_chunk_c)
        assert np.array_equal(toks_b[:n_chunk], toks_c[:n_chunk]), "Token mismatch!"

        first = n_ctx // 2
        n_pos = n_ctx - 1 - first
        nv = 2 * ((n_vocab + 1) // 2) + 4
        row_bytes = nv * 2

        all_kld, all_top1, all_r5, all_t5ov, all_nllq, all_nllb, all_dp = [], [], [], [], [], [], []
        for c in range(n_chunk):
            raw_b = np.fromfile(fb, dtype=np.uint16, count=n_pos * nv).reshape(n_pos, nv)
            raw_c = np.fromfile(fc, dtype=np.uint16, count=n_pos * nv).reshape(n_pos, nv)
            assert raw_b.shape == (n_pos, nv) and raw_c.shape == (n_pos, nv)

            hb = torch.from_numpy(raw_b[:, :4].view(np.float32)).to(device)
            hc = torch.from_numpy(raw_c[:, :4].view(np.float32)).to(device)
            ub = torch.from_numpy(raw_b[:, 4 : 4 + n_vocab]).to(device)
            uc = torch.from_numpy(raw_c[:, 4 : 4 + n_vocab]).to(device)

            logp_b = hb[:, 0:1] * ub.float() + hb[:, 1:2]
            logp_c = hc[:, 0:1] * uc.float() + hc[:, 1:2]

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

    kld_arr = np.concatenate(all_kld)
    top1_arr = np.concatenate(all_top1)
    r5_arr = np.concatenate(all_r5)
    t5ov_arr = np.concatenate(all_t5ov)
    nllq_arr = np.concatenate(all_nllq)
    nllb_arr = np.concatenate(all_nllb)
    dp_arr = np.concatenate(all_dp)

    split_idx = min(args.split_chunk, n_chunk) * n_pos
    res = {
        "base": args.base,
        "cand": args.cand,
        "chunks": n_chunk,
        "split_chunk": args.split_chunk,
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
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
