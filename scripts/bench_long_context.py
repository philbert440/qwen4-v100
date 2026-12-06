#!/usr/bin/env python3
"""Long-context prefill + decode latency breakdown benchmark against 1Cat-vLLM."""
import argparse
import json
import re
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


def make_speed_prompt(tok, blocks, target_tokens: int, seed: int) -> tuple[str, int]:
    import random

    rng = random.Random(seed)
    code = f"SPEED-{target_tokens}-9042"
    header = f"[LOG-{seed}] Read the following archival field notes carefully.\n\n"
    needle = (
        f"\n\n[OBSERVATORY TELEMETRY ENTRY] For calibration logging, the recorded reference code "
        f"for Station Omega is {code}. Keep the exact reference code {code} verbatim.\n\n"
    )
    suffix = (
        "\n\nBased solely on the archival notes above, state the reference code for Station Omega "
        "and then write a detailed 300-word technical summary covering at least twelve distinct topics "
        "mentioned across the documents."
    )
    header_ids = tok.encode(header, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    suf_ids = tok.encode(suffix, add_special_tokens=False)
    avail = max(256, target_tokens - len(header_ids) - len(needle_ids) - len(suf_ids) - 32)
    pre_budget = avail // 2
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


def fetch_spec_metrics(base_url: str) -> dict[str, float]:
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


def stream_bench(
    base_url: str,
    model: str,
    tok,
    prompt_text: str,
    max_tokens: int,
    enable_thinking: bool = False,
    timeout: float = 3600.0,
) -> dict:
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
    events: list[tuple[float, str]] = []
    t_start = time.perf_counter()
    t_first = None
    t_second = None
    t_last_tok = None
    t_finish_reason = None
    t_done = None
    usage = {}
    full_parts = []

    with urlreq.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            now = time.perf_counter()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                t_done = now
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None and t_finish_reason is None:
                    t_finish_reason = now
                delta = c0.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = now
                    elif t_second is None:
                        t_second = now
                    t_last_tok = now
                    full_parts.append(piece)
                    events.append((now, piece))
    t_end = time.perf_counter()
    if t_done is None:
        t_done = t_end

    full_text = "".join(full_parts)
    prompt_tok = int(usage.get("prompt_tokens", 0))
    comp_tok = int(usage.get("completion_tokens", 0))
    ttft_s = (t_first - t_start) if t_first is not None else (t_done - t_start)

    # Approximate per-event token counts cleanly by tracking prefix encodings around boundaries
    n1 = len(tok.encode(events[0][1], add_special_tokens=False)) if len(events) >= 1 else 0
    n12 = len(tok.encode(events[0][1] + events[1][1], add_special_tokens=False)) if len(events) >= 2 else n1

    # Find warm index after >= 16 tokens for pure steady-state rate
    warm_idx = None
    acc_str = []
    for idx, (ts, piece) in enumerate(events):
        acc_str.append(piece)
        if idx >= 1 and len(tok.encode("".join(acc_str), add_special_tokens=False)) >= 16:
            warm_idx = idx
            n_warm = len(tok.encode("".join(acc_str), add_special_tokens=False))
            break

    t_tok1_to_tok2_ms = (t_second - t_first) * 1000.0 if (t_first and t_second) else 0.0
    t_last_tok_to_done_ms = (t_done - t_last_tok) * 1000.0 if t_last_tok else 0.0
    t_finish_to_done_ms = (t_done - t_finish_reason) * 1000.0 if t_finish_reason else 0.0

    # Overall decode over tokens [1..N] excluding teardown stall after last token
    gen_span_s = max(1e-6, (t_last_tok - t_first)) if (t_first and t_last_tok and t_last_tok > t_first) else 1e-6
    decode_all_to_last_tok_s = max(0, comp_tok - n1) / gen_span_s if comp_tok > n1 else 0.0

    # Legacy end-to-end decode (includes post-last-tok done gap, like eval_needle)
    e2e_decode_s = max(1e-6, t_done - (t_first or t_done))
    decode_e2e_tok_s = max(0, comp_tok - 1) / e2e_decode_s if comp_tok > 1 else 0.0

    # Pure steady decode (tokens >= 16 to last_tok)
    if warm_idx is not None and t_last_tok and t_last_tok > events[warm_idx][0] and comp_tok > n_warm:
        steady_s = t_last_tok - events[warm_idx][0]
        steady_decode_tok_s = (comp_tok - n_warm) / steady_s
    elif t_second and t_last_tok and t_last_tok > t_second and comp_tok > n12:
        steady_decode_tok_s = (comp_tok - n12) / (t_last_tok - t_second)
    else:
        steady_decode_tok_s = decode_all_to_last_tok_s

    # First-6 inter-event gaps to pinpoint where any stall lives
    first_gaps_ms = [round((events[i][0] - events[i - 1][0]) * 1000.0, 2) for i in range(1, min(len(events), 7))]
    max_gap_ms = max(((events[i][0] - events[i - 1][0]) * 1000.0 for i in range(1, len(events))), default=0.0)

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "num_sse_events": len(events),
        "ttft_s": round(ttft_s, 3),
        "prefill_tok_s": round(prompt_tok / max(1e-6, ttft_s), 2),
        "t_tok1_to_tok2_ms": round(t_tok1_to_tok2_ms, 2),
        "t_last_tok_to_done_ms": round(t_last_tok_to_done_ms, 2),
        "t_finish_to_done_ms": round(t_finish_to_done_ms, 2),
        "max_inter_event_gap_ms": round(max_gap_ms, 2),
        "first_gaps_ms": first_gaps_ms,
        "steady_decode_tok_s": round(steady_decode_tok_s, 2),
        "decode_to_last_tok_s": round(decode_all_to_last_tok_s, 2),
        "decode_e2e_tok_s": round(decode_e2e_tok_s, 2),
        "total_s": round(t_done - t_start, 3),
        "text_prefix": full_text[:120],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8102")
    ap.add_argument("--model", default="cyber")
    ap.add_argument("--tokenizer", default="/tmp/qwen4-models/Qwen4-35B-A3B-NVFP4A16")
    ap.add_argument("--lengths", default="32768,262144,524288")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    blocks = build_haystack_blocks(tok)
    print(f"[init] Built {len(blocks)} haystack blocks", flush=True)

    rows = []
    for L in lengths:
        prompt_text, _ = make_speed_prompt(tok, blocks, L, seed=L * 997 + 7)
        m_before = fetch_spec_metrics(args.base_url)
        t0 = time.perf_counter()
        res = stream_bench(args.base_url, args.model, tok, prompt_text, args.max_tokens)
        wall = time.perf_counter() - t0
        m_after = fetch_spec_metrics(args.base_url)

        d_drafts = m_after.get("vllm:spec_decode_num_drafts_total", 0.0) - m_before.get("vllm:spec_decode_num_drafts_total", 0.0)
        d_acc = m_after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
        al = (1.0 + d_acc / d_drafts) if d_drafts > 0 else None
        decode_window_s = max(1e-6, (res["total_s"] - res["ttft_s"] - res["t_last_tok_to_done_ms"] / 1000.0))
        steps_s = (d_drafts / decode_window_s) if (d_drafts > 0 and decode_window_s > 0) else None

        row = {
            "target_tokens": L,
            "al": round(al, 3) if al is not None else None,
            "draft_steps": int(d_drafts),
            "steps_s": round(steps_s, 2) if steps_s is not None else None,
            "wall_s": round(wall, 3),
            **res,
        }
        rows.append(row)
        print(
            f"[L={L:7d}] prompt={row['prompt_tokens']} comp={row['completion_tokens']} "
            f"prefill={row['prefill_tok_s']:7.1f} tok/s (ttft={row['ttft_s']:6.2f}s) | "
            f"steady={row['steady_decode_tok_s']:6.1f} tok/s e2e={row['decode_e2e_tok_s']:6.1f} | "
            f"gap12={row['t_tok1_to_tok2_ms']:6.1f}ms done_gap={row['t_last_tok_to_done_ms']:6.1f}ms max_gap={row['max_inter_event_gap_ms']:6.1f}ms | "
            f"AL={row['al']} steps={row['draft_steps']} ({row['steps_s']} steps/s) first={row['first_gaps_ms']}",
            flush=True,
        )

    if args.out:
        Path(args.out).write_text(json.dumps({"base_url": args.base_url, "model": args.model, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
