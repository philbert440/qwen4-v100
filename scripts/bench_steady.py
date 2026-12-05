#!/usr/bin/env python3
"""Measure steady decode speed, acceptance length, and GPU thermal/clock telemetry."""
import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from urllib import request as urlreq


def fetch_metrics(base_url: str) -> dict[str, float]:
    out = {}
    try:
        with urlreq.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            for key in (
                "vllm:spec_decode_num_drafts_total",
                "vllm:spec_decode_num_draft_tokens_total",
                "vllm:spec_decode_num_accepted_tokens_total",
            ):
                if line.startswith(key + "{") or line.startswith(key + " "):
                    val = float(line.rsplit(" ", 1)[-1])
                    out[key] = out.get(key, 0.0) + val
    except Exception:
        pass
    return out


def gpu_telemetry(gpu_ids: str) -> list[dict]:
    res = []
    for gid in gpu_ids.split(","):
        gid = gid.strip()
        if not gid:
            continue
        q = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gid,
                "-q",
                "-d",
                "TEMPERATURE,CLOCK,POWER",
            ],
            text=True,
        )
        def grab(pat):
            m = re.search(pat, q)
            return float(m.group(1)) if m else None
        res.append(
            {
                "gpu": int(gid),
                "temp_gpu_c": grab(r"GPU Current Temp\s*:\s*([0-9.]+)\s*C"),
                "temp_mem_c": grab(r"Memory Current Temp\s*:\s*([0-9.]+)\s*C"),
                "sm_mhz": grab(r"Clocks\s+Graphics.*?\n\s*SM\s*:\s*([0-9.]+)\s*MHz"),
                "power_w": grab(r"Power Draw\s*:\s*([0-9.]+)\s*W"),
            }
        )
    return res


def one_stream_req(base_url: str, model: str, temp: float, max_tokens: int, idx: int) -> dict:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"[Run {idx}] Write a detailed, thorough technical walkthrough explaining how a paged KV cache "
                    "allocator works in an LLM inference engine, covering block tables, copy-on-write prefix sharing, "
                    "and sliding window eviction with concrete examples."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urlreq.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    prompt_tokens = 0
    completion_tokens = 0
    with urlreq.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            usage = chunk.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if txt and first_tok_t is None:
                    first_tok_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    total_s = t1 - t0
    decode_s = max(1e-6, t1 - (first_tok_t or t0))
    decode_tok_s = max(0, completion_tokens - 1) / decode_s
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8055")
    ap.add_argument("--model", default="cyber")
    ap.add_argument("--label", default="steady")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Short warmup (does not count toward steady metrics)
    _ = one_stream_req(args.base_url, args.model, args.temperature, 32, 0)

    tel_before = gpu_telemetry(args.gpus)
    m0 = fetch_metrics(args.base_url)
    wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(one_stream_req, args.base_url, args.model, args.temperature, args.max_tokens, i + 1)
            for i in range(args.concurrency)
        ]
        reqs = [f.result() for f in futs]
    wall_s = time.perf_counter() - wall0
    m1 = fetch_metrics(args.base_url)
    tel_after = gpu_telemetry(args.gpus)

    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
    draft_toks = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    acc_toks = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)

    total_comp = sum(r["completion_tokens"] for r in reqs)
    mean_ttft = sum(r["ttft_s"] for r in reqs) / len(reqs)
    # System decode throughput over the concurrent batch
    agg_decode_s = max(1e-6, wall_s - mean_ttft)
    system_decode_tok_s = round(max(0, total_comp - args.concurrency) / agg_decode_s, 2) if args.concurrency > 1 else reqs[0]["decode_tok_s"]

    res = {
        "label": args.label,
        "concurrency": args.concurrency,
        "temperature": args.temperature,
        "prompt_tokens": sum(r["prompt_tokens"] for r in reqs),
        "completion_tokens": total_comp,
        "ttft_s": round(mean_ttft, 4),
        "wall_s": round(wall_s, 4),
        "decode_tok_s": system_decode_tok_s,
        "per_req_decode_tok_s": round(sum(r["decode_tok_s"] for r in reqs) / len(reqs), 2),
        "spec_acceptance_rate_pct": round(100.0 * acc_toks / draft_toks, 2) if draft_toks > 0 else None,
        "spec_mean_accept_length": round(1.0 + acc_toks / drafts, 2) if drafts > 0 else None,
        "requests": reqs,
        "gpu_before": tel_before,
        "gpu_after": tel_after,
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
