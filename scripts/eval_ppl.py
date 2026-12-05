#!/usr/bin/env python3
"""Evaluate WikiText-2 test perplexity against a running OpenAI-compatible 1Cat-vLLM server."""
import argparse
import json
import math
import time
from pathlib import Path
from urllib import request as urlreq

from datasets import load_dataset
from transformers import AutoTokenizer


def score_tokens(base_url: str, model: str, token_ids: list[int], timeout: float = 300.0) -> list[float | None]:
    payload = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": 0,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 1,
    }
    req = urlreq.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlreq.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    if "logprobs" in choice and choice["logprobs"] and choice["logprobs"].get("token_logprobs") is not None:
        return choice["logprobs"]["token_logprobs"]
    raise RuntimeError(f"Missing token_logprobs in response keys={list(choice.keys())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8055")
    ap.add_argument("--model", default="cyber")
    ap.add_argument("--tokenizer", default="/data/qwen4-quants/bf16-master")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = full WikiText-2 test split; e.g. 131072 = 64x2048 chunks")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if args.max_tokens > 0:
        ids = ids[: args.max_tokens]
    n_total = len(ids)

    t0 = time.time()
    nll_sum = 0.0
    n_scored = 0
    prev_end = 0
    windows = 0
    for begin in range(0, n_total, args.stride):
        end = min(begin + args.seq_len, n_total)
        chunk = ids[begin:end]
        if len(chunk) < 2:
            break
        trg_len = end - prev_end
        lps = score_tokens(args.base_url, args.model, chunk)
        assert len(lps) == len(chunk), f"len(lps)={len(lps)} != len(chunk)={len(chunk)}"
        score_slice = lps[-trg_len:]
        valid = [lp for lp in score_slice if lp is not None]
        nll_sum += -sum(valid)
        n_scored += len(valid)
        windows += 1
        prev_end = end
        if windows % 32 == 0 or end == n_total:
            cur_ppl = math.exp(nll_sum / max(1, n_scored))
            print(f"[ppl] window {windows}: {end}/{n_total} tok, running PPL={cur_ppl:.4f}", flush=True)
        if end == n_total:
            break

    ppl = math.exp(nll_sum / n_scored)
    dt = time.time() - t0
    res = {
        "base_url": args.base_url,
        "model": args.model,
        "seq_len": args.seq_len,
        "stride": args.stride,
        "total_tokens": n_total,
        "scored_tokens": n_scored,
        "windows": windows,
        "ppl": round(ppl, 4),
        "elapsed_s": round(dt, 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
