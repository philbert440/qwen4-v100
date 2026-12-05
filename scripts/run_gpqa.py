#!/usr/bin/env python3
"""One GPQA Diamond pass against a local OpenAI-compatible server.

Shuffle matches openai/simple-evals GPQAEval with Random(0) and n_repeats=1.
The prompt and the Answer: LETTER pattern are copied from that harness.
The scored letter is the last match in the final channel (after a think
close tag), because the prompt asks for the last line. A first-match score
is recorded beside it.
"""

import argparse
import csv
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ANSWER_RE = re.compile(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?")
BOXED_RE = re.compile(r"\\boxed\{[^A-D]*([A-D])[^A-D]*\}")
BARE_RE = re.compile(r"[\(\[]?([A-D])[\)\].]?")
PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}"""


def load_examples(path, limit):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 198:
        raise SystemExit(f"expected 198 diamond rows, got {len(rows)}")
    rng = random.Random(0)
    examples = []
    for i, row in enumerate(rows):
        perm = rng.sample(range(4), 4)
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        choices = [choices[j] for j in perm]
        correct = "ABCD"[choices.index(row["Correct Answer"])]
        examples.append(
            {
                "i": i,
                "record_id": row.get("Record ID", ""),
                "domain": row.get("High-level domain", ""),
                "correct": correct,
                "prompt": PROMPT.format(
                    Question=row["Question"],
                    A=choices[0],
                    B=choices[1],
                    C=choices[2],
                    D=choices[3],
                ),
            }
        )
    if limit:
        examples = examples[:limit]
    return examples


def final_channel(content, reasoning):
    text = content or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if not text.strip():
        text = reasoning or ""
        if "</think>" in text:
            text = text.split("</think>")[-1]
    return text


def last_letter(text):
    found = [m.group(1).upper() for m in ANSWER_RE.finditer(text or "")]
    if not found:
        return None, None
    return found[0], found[-1]


def lenient_letter(text, last):
    if last:
        return last
    boxed = [m.group(1).upper() for m in BOXED_RE.finditer(text or "")]
    if boxed:
        return boxed[-1]
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    m = BARE_RE.fullmatch(lines[-1])
    return m.group(1) if m else None


def post(base, ex, timeout):
    body = {
        "model": "cyber",
        "messages": [{"role": "user", "content": ex["prompt"]}],
        "temperature": 1.0,
        "top_p": 0.95,
        "presence_penalty": 0.0,
        "max_tokens": 60000,
        "seed": ex["i"],
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
        },
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp), None
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            last_err = f"HTTP {e.code}: {detail}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(2 + attempt * 3)
    return None, last_err


def grade(ex, payload, err):
    row = {
        "i": ex["i"],
        "record_id": ex["record_id"],
        "domain": ex["domain"],
        "correct": ex["correct"],
        "score": 0,
        "lenient_score": 0,
        "first_letter": None,
        "last_letter": None,
        "lenient_letter": None,
        "finish_reason": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "content_chars": 0,
        "reasoning_chars": 0,
        "content_tail": "",
        "error": err,
        "truncated": False,
        "parse_fail": False,
    }
    if payload is None:
        return row
    choice = payload["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    text = final_channel(content, reasoning)
    first, last = last_letter(text)
    loose = lenient_letter(text, last)
    row.update(
        {
            "first_letter": first,
            "last_letter": last,
            "lenient_letter": loose,
            "score": int(last == ex["correct"]),
            "lenient_score": int(loose == ex["correct"]),
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "content_tail": text.strip()[-240:],
            "truncated": choice.get("finish_reason") == "length",
            "parse_fail": last is None,
        }
    )
    return row


def summarize(rows, total):
    n = len(rows)
    correct = sum(r["score"] for r in rows)
    loose = sum(r["lenient_score"] for r in rows)
    trunc = sum(1 for r in rows if r["truncated"])
    fail = sum(1 for r in rows if r["parse_fail"])
    err = sum(1 for r in rows if r["error"])
    first_disagree = sum(
        1
        for r in rows
        if r["first_letter"] and r["last_letter"] and r["first_letter"] != r["last_letter"]
    )
    return {
        "finished": n,
        "expected": total,
        "correct": correct,
        "strict_acc": correct / n if n else None,
        "lenient_correct": loose,
        "lenient_acc": loose / n if n else None,
        "truncated": trunc,
        "parse_fail": fail,
        "errors": err,
        "first_last_disagree": first_disagree,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/data/gpqa-cyber/data/gpqa_diamond.csv")
    ap.add_argument("--base-url", default="http://127.0.0.1:8055")
    ap.add_argument("--out", default="/data/gpqa-cyber/results.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    examples = load_examples(args.csv, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[row["i"]] = row
    pending = [ex for ex in examples if ex["i"] not in done]
    lock = threading.Lock()
    rows = list(done.values())
    print(
        f"START pending={len(pending)} already={len(done)} concurrency={args.concurrency}",
        flush=True,
    )

    def work(ex):
        t0 = time.time()
        payload, err = post(args.base_url, ex, args.timeout)
        row = grade(ex, payload, err)
        row["seconds"] = round(time.time() - t0, 1)
        return row

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(work, ex) for ex in pending]
        for fut in as_completed(futs):
            row = fut.result()
            with lock:
                with out.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                snap = summarize(rows, len(examples))
            print(
                f"DONE i={row['i']} strict={row['score']} letter={row['last_letter']} "
                f"gold={row['correct']} finish={row['finish_reason']} "
                f"tokens={row['completion_tokens']} sec={row['seconds']} "
                f"acc={snap['strict_acc']:.3f} n={snap['finished']} "
                f"trunc={snap['truncated']} fail={snap['parse_fail']} err={snap['errors']}",
                flush=True,
            )
    snap = summarize(rows, len(examples))
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(snap, indent=2) + "\n")
    print("SUMMARY " + json.dumps(snap), flush=True)
    if snap["finished"] != snap["expected"] or snap["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
