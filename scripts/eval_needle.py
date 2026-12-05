#!/usr/bin/env python3
"""Needle-in-a-Haystack + prefill/decode tok/s benchmark up to >1M context against 1Cat-vLLM."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from urllib import request as urlreq

from datasets import load_dataset
from transformers import AutoTokenizer


def build_haystack_blocks(tok, min_tokens_per_block: int = 384) -> list[tuple[str, int]]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    paras = [x["text"].strip() for x in ds if len(x["text"].strip()) > 100]
    blocks = []
    buf = []
    for p in paras:
        buf.append(p)
        if len(buf) >= 3:
            joined = "\n\n".join(buf)
            n = len(tok.encode(joined, add_special_tokens=False))
            if n >= min_tokens_per_block:
                blocks.append((joined, n))
                buf = []
    return blocks


def make_prompt(tok, blocks, target_tokens: int, depth: float, needle_code: str, seed: int) -> tuple[str, int]:
    rng = random.Random(seed)
    header = f"[LOG-{seed}] Read the following archival field notes carefully.\n\n"
    needle = f"\n\n[OBSERVATORY TELEMETRY ENTRY] For calibration logging, the recorded reference code for Station Omega is {needle_code}. Keep the exact reference code {needle_code} verbatim.\n\n"
    suffix = "\n\nBased solely on the archival notes above, reply with ONLY the exact reference code for Station Omega and nothing else.\nReference code:"

    header_ids = tok.encode(header, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    suf_ids = tok.encode(suffix, add_special_tokens=False)
    avail = max(256, target_tokens - len(header_ids) - len(needle_ids) - len(suf_ids) - 32)
    pre_budget = int(avail * depth)
    post_budget = max(0, avail - pre_budget)

    chosen_pre, cur_pre = [], 0
    while cur_pre < pre_budget:
        txt, n = blocks[rng.randrange(len(blocks))]
        chosen_pre.append(f"[DOC-{seed}-{len(chosen_pre):05d}] " + txt)
        cur_pre += n + 8

    chosen_post, cur_post = [], 0
    while cur_post < post_budget:
        txt, n = blocks[rng.randrange(len(blocks))]
        chosen_post.append(f"[DOC-{seed}-{len(chosen_pre)+len(chosen_post):05d}] " + txt)
        cur_post += n + 8

    pre_ids = tok.encode("\n".join(chosen_pre), add_special_tokens=False)[:pre_budget]
    post_ids = tok.encode("\n".join(chosen_post), add_special_tokens=False)[:post_budget]
    final_ids = header_ids + pre_ids + needle_ids + post_ids + suf_ids
    final_text = tok.decode(final_ids, skip_special_tokens=False)
    actual_tokens = len(tok.encode(final_text, add_special_tokens=False))
    return final_text, actual_tokens


def stream_chat(base_url: str, model: str, prompt_text: str, max_tokens: int, enable_thinking: bool = False, timeout: float = 3600.0):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urlreq.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    chunks_text = []
    usage = {}
    with urlreq.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                tok_txt = delta.get("content") or delta.get("reasoning_content") or ""
                if tok_txt and t_first is None:
                    t_first = time.perf_counter()
                if delta.get("content"):
                    chunks_text.append(delta["content"])
    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_t = max(1e-6, t_end - (t_first or t_end))
    prompt_tok = usage.get("prompt_tokens", 0)
    comp_tok = usage.get("completion_tokens", 0)
    return {
        "text": "".join(chunks_text).strip(),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "ttft_s": round(ttft, 3),
        "total_s": round(t_end - t_start, 3),
        "decode_s": round(decode_t, 3),
        "prefill_tok_s": round(prompt_tok / max(1e-6, ttft), 2) if prompt_tok else 0.0,
        "decode_tok_s": round(max(0, comp_tok - 1) / decode_t, 2) if comp_tok > 1 else round(comp_tok / max(1e-6, decode_t), 2),
    }


def fetch_metrics(base_url: str) -> dict:
    try:
        with urlreq.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        keep = {}
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if any(k in line for k in ("host_kv", "gpu_cache_usage_perc", "prefix_cache", "num_requests")):
                parts = line.split()
                if len(parts) >= 2:
                    keep[parts[0]] = parts[-1]
        return keep
    except Exception as e:
        return {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8055")
    ap.add_argument("--model", default="cyber")
    ap.add_argument("--tokenizer", default="/data/qwen4-quants/bf16-master")
    ap.add_argument("--lengths", default="4096,32768,131072,524288,1000000")
    ap.add_argument("--depths", default="0.10,0.25,0.50,0.75,0.90")
    ap.add_argument("--needle-depths-for-max-only", action="store_true", help="Run 5 depths on largest length and depth=0.50 + gen bench on shorter lengths")
    ap.add_argument("--gen-bench-tokens", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--require-pass", action="store_true")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    blocks = build_haystack_blocks(tok)
    print(f"[init] Built {len(blocks)} haystack blocks", flush=True)
    max_len = max(lengths)

    results = []
    passed = 0
    total = 0
    for L in lengths:
        run_depths = depths if (not args.needle_depths_for_max_only or L == max_len) else [0.50]
        for di, d in enumerate(run_depths):
            tag = hashlib.sha256(f"{L}:{d}:{time.time()}".encode()).hexdigest()[:6].upper()
            code = f"BLUE-{tag}-7913"
            prompt_text, _ = make_prompt(tok, blocks, L, d, code, seed=L * 101 + di + 1)
            r = stream_chat(args.base_url, args.model, prompt_text, max_tokens=24, enable_thinking=False)
            ok = code in r["text"]
            passed += int(ok)
            total += 1
            entry = {"kind": "needle", "target_tokens": L, "depth": d, "code": code, "ok": ok, **r}
            results.append(entry)
            print(
                f"[needle L={L} d={d:.2f}] ok={ok} prompt_tok={r['prompt_tokens']} "
                f"ttft={r['ttft_s']}s prefill={r['prefill_tok_s']} tok/s out={r['text'][:60]!r}",
                flush=True,
            )

        if args.gen_bench_tokens > 0:
            code = f"SPEED-{L}-9042"
            prompt_text, _ = make_prompt(tok, blocks, L, 0.50, code, seed=L * 997 + 7)
            bench_prompt = prompt_text.replace(
                "reply with ONLY the exact reference code for Station Omega and nothing else.\nReference code:",
                "state the reference code for Station Omega and then write a concise 80-word technical summary of the field notes.",
            )
            rb = stream_chat(args.base_url, args.model, bench_prompt, max_tokens=args.gen_bench_tokens, enable_thinking=False)
            results.append({"kind": "speed", "target_tokens": L, **rb})
            print(
                f"[speed  L={L}] prompt_tok={rb['prompt_tokens']} comp_tok={rb['completion_tokens']} "
                f"ttft={rb['ttft_s']}s prefill={rb['prefill_tok_s']} tok/s decode={rb['decode_tok_s']} tok/s",
                flush=True,
            )

    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "needle_passed": passed,
        "needle_total": total,
        "metrics_after": fetch_metrics(args.base_url),
        "runs": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[summary] needle={passed}/{total}", flush=True)
    if args.require_pass and passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
