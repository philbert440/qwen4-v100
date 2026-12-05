#!/usr/bin/env python3
"""Verify <think> reasoning trace, tool calling, and multimodal vision on a running 1Cat-vLLM server."""
import argparse
import base64
import io
import json
from pathlib import Path
from urllib import request as urlreq

from PIL import Image, ImageDraw


def post_chat(base_url: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urlreq.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlreq.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_test_png_b64() -> str:
    img = Image.new("RGB", (640, 240), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 40, 130, 140], fill=(220, 40, 40), outline=(0, 0, 0), width=4)
    draw.ellipse([170, 40, 270, 140], fill=(30, 90, 220), outline=(0, 0, 0), width=4)
    draw.rectangle([310, 40, 410, 140], fill=(30, 170, 70), outline=(0, 0, 0), width=4)
    draw.text((40, 175), "QWEN4 V100 CODE 427", fill=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8055")
    ap.add_argument("--model", default="cyber")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {}

    r_think = post_chat(args.base_url, {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is (17 * 23) + 19? Think step by step and give the final integer."}],
        "max_tokens": 512,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    })
    msg = r_think["choices"][0]["message"]
    content = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or msg.get("reasoning") or "")
    think_ok = "410" in content
    report["thinking"] = {
        "ok": think_ok,
        "has_reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning") or "<think>" in (msg.get("content") or "")),
        "content_tail": (msg.get("content") or "")[-200:],
    }
    print("[thinking]", report["thinking"], flush=True)

    r_tool = post_chat(args.base_url, {
        "model": args.model,
        "messages": [{"role": "user", "content": "Call the get_weather tool for Austin, TX in fahrenheit."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    tmsg = r_tool["choices"][0]["message"]
    tcalls = tmsg.get("tool_calls") or []
    tool_ok = bool(tcalls and tcalls[0]["function"]["name"] == "get_weather" and "austin" in tcalls[0]["function"]["arguments"].lower())
    report["tool_call"] = {"ok": tool_ok, "tool_calls": tcalls, "content": (tmsg.get("content") or "")[:200]}
    print("[tool_call]", report["tool_call"], flush=True)

    if not args.skip_vision:
        b64 = make_test_png_b64()
        r_vis = post_chat(args.base_url, {
            "model": args.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "List the shapes and colors from left to right, and transcribe the text at the bottom."},
                ],
            }],
            "max_tokens": 256,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        vtxt = r_vis["choices"][0]["message"].get("content") or ""
        vis_ok = ("427" in vtxt or "qwen4" in vtxt.lower()) and any(c in vtxt.lower() for c in ("red", "blue", "green"))
        report["vision"] = {"ok": vis_ok, "content": vtxt[:300]}
        print("[vision]", report["vision"], flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    all_ok = all(v["ok"] for v in report.values())
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
