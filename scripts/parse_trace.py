#!/usr/bin/env python3
"""Analyze PyTorch Profiler Chrome trace JSON / JSON.GZ for GPU kernel breakdowns."""
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


CATEGORIES = [
    ("DFlash2 / Spec", r"dflash|candidate_selector|CandidateSelector|sm70_dflash2"),
    ("Skinny MoE", r"skinny_moe"),
    ("Shared Expert", r"shared_down|shared_up|router_shared_up"),
    ("DenseBatch / GEMV", r"dense_batch|qwen38_dense|qwen38_router_batch|gemv|gdn_input|qsa_input|qpn8"),
    ("HC / HCX", r"hcx|hc_ll|qwen38_hc|hyper_connection"),
    ("GDN / FLA", r"gdn|fla_|conv1d|chunk_o|delta_h|recurrent|sigmoid_gating|rmsnorm_gated"),
    ("QSA / FlashAttn / Idx", r"qsa|flash_attn|mqa_paged|visible_blocks|headsum|expand_qsa|indexer|topk_gather|shared_key"),
    ("LM Head / Sampling", r"masked_head|vocab|topk|philox|argmax|softmax|top1x|sampler"),
    ("cuBLAS / GEMM", r"nvjet|volta_|ampere_|turing_|sm70_xmma|cutlass|cublas|gemm"),
    ("AllReduce / NCCL", r"nccl|allreduce|all_reduce|allgather|reduce_scatter|Broadcast"),
    ("PLE / Memcpy / Memset", r"memcpy|memset|Memcpy|Memset|ple_|ngram"),
    ("RMSNorm / Elementwise", r"rms_norm|rmsnorm|layer_norm|add_|mul_|silu|elementwise|unrolled|vectorized|CatArray|arange|index_elementwise"),
]


def load_trace(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    return data


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def classify(name: str, cat: str) -> str:
    if "memcpy" in cat.lower() or "memset" in cat.lower():
        return "PLE / Memcpy / Memset"
    for label, pat in CATEGORIES:
        if re.search(pat, name, re.IGNORECASE):
            return label
    return "Other"


def shorten(name: str, max_len: int = 92) -> str:
    name = re.sub(r"\s+", " ", name.strip())
    if len(name) > max_len:
        return name[: max_len - 3] + "..."
    return name


def pick_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files = sorted(
        list(target.rglob("*.pt.trace.json"))
        + list(target.rglob("*.pt.trace.json.gz"))
    )
    if not files:
        files = sorted(list(target.rglob("*.json")) + list(target.rglob("*.json.gz")))
    seen = set()
    uniq = []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    if not uniq:
        raise FileNotFoundError(f"No trace JSON files found in {target}")
    return uniq


def analyze_file(path: Path) -> None:
    events = load_trace(path)
    gpu_events = []
    graph_launches = []
    prof_steps = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", "unknown"))
        dur = float(ev.get("dur", 0.0) or 0.0)
        ts = float(ev.get("ts", 0.0) or 0.0)
        if dur <= 0:
            continue
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append((ts, ts + dur, dur, name, cat))
        elif "cudagraphlaunch" in name.lower():
            graph_launches.append((ts, ts + dur, dur, name))
        elif "profilerstep" in name.lower():
            prof_steps.append((ts, ts + dur, dur, name))

    if not gpu_events:
        print(f"=== TRACE {path}: NO GPU KERNEL EVENTS FOUND ===")
        return

    gpu_events.sort(key=lambda x: x[0])

    # Estimate decode steps using masked_head or argmax or cudaGraphLaunch gaps
    step_markers = [e for e in gpu_events if "masked_head" in e[3].lower()]
    if len(step_markers) < 2:
        step_markers = [e for e in gpu_events if "_zero_kv_blocks_kernel" in e[3].lower() or "_gather_block_tables_kernel" in e[3].lower()]
    n_steps = len(step_markers) if step_markers else max(1, len(prof_steps))

    # Trim any trailing tiny setup stub after last full decode step if applicable
    # Compute full-trace metrics
    min_ts = gpu_events[0][0]
    max_end = max(e[1] for e in gpu_events)
    wall_ms = (max_end - min_ts) / 1000.0
    merged = merge_intervals([(e[0], e[1]) for e in gpu_events])
    busy_ms = sum(e - s for s, e in merged) / 1000.0
    bubble_ms = wall_ms - busy_ms
    util_pct = (100.0 * busy_ms / wall_ms) if wall_ms > 0 else 0.0
    sum_kernel_ms = sum(e[2] for e in gpu_events) / 1000.0

    # Check if there is a tiny first/last stub or prefill outlier by examining step-to-step windows
    step_durs_ms = []
    if len(step_markers) >= 3:
        # Measure gaps between consecutive masked_head (one per target verification step!)
        for a, b in zip(step_markers, step_markers[1:]):
            step_durs_ms.append(round((b[0] - a[0]) / 1000.0, 3))

    # Also detect inter-kernel gaps > 250 us to see where host/sync gaps live
    big_gaps = []
    for (s1, e1), (s2, e2) in zip(merged, merged[1:]):
        g = s2 - e1
        if g > 150.0:
            big_gaps.append(round(g / 1000.0, 3))

    by_cat = defaultdict(lambda: [0.0, 0])
    by_name = defaultdict(lambda: [0.0, 0])
    for s, e, dur, name, cat in gpu_events:
        c = classify(name, cat)
        by_cat[c][0] += dur / 1000.0
        by_cat[c][1] += 1
        by_name[name][0] += dur / 1000.0
        by_name[name][1] += 1

    print(f"\n================ {path.name} ================")
    print(f"GPU events: {len(gpu_events)} | Est decode steps: {n_steps} | ProfilerStep events: {len(prof_steps)} | cudaGraphLaunch calls: {len(graph_launches)}")
    print(f"Wall span: {wall_ms:.3f} ms ({wall_ms/max(1,n_steps):.3f} ms/step) | GPU busy (union): {busy_ms:.3f} ms ({util_pct:.1f}%) | Host/sync bubble: {bubble_ms:.3f} ms ({100-util_pct:.1f}%, {bubble_ms/max(1,n_steps):.3f} ms/step)")
    print(f"Sum kernel time: {sum_kernel_ms:.3f} ms ({sum_kernel_ms/max(1,n_steps):.3f} ms/step) | Overlap ratio: {sum_kernel_ms/max(1e-6,busy_ms):.3f}x")
    if step_durs_ms:
        print(f"Inter-masked_head step spans (ms): {step_durs_ms} (median={sorted(step_durs_ms)[len(step_durs_ms)//2]:.3f} ms)")
    if big_gaps:
        print(f"GPU idle gaps >150us (ms, count={len(big_gaps)}, sum={sum(big_gaps):.3f}ms): {big_gaps[:25]}")

    print("\n--- Category Breakdown (by summed kernel time) ---")
    for c, (ms, cnt) in sorted(by_cat.items(), key=lambda kv: -kv[1][0]):
        pct = 100.0 * ms / sum_kernel_ms if sum_kernel_ms > 0 else 0.0
        avg_us = 1000.0 * ms / cnt
        print(f"  {c:24s}: {ms:8.3f} ms ({ms/max(1,n_steps):6.3f}/step, {pct:5.1f}%) | cnt={cnt:5d} | avg={avg_us:7.2f} us")

    print("\n--- Top 35 CUDA Kernels (by summed kernel time) ---")
    for idx, (name, (ms, cnt)) in enumerate(sorted(by_name.items(), key=lambda kv: -kv[1][0])[:35], 1):
        pct = 100.0 * ms / sum_kernel_ms if sum_kernel_ms > 0 else 0.0
        avg_us = 1000.0 * ms / cnt
        print(f"  {idx:2d}. {ms:7.3f} ms ({ms/max(1,n_steps):5.3f}/step, {pct:4.1f}%) | cnt={cnt:4d} | avg={avg_us:7.2f} us | {shorten(name)}")


def main():
    target = Path(sys.argv[1])
    files = pick_files(target)
    print(f"Found {len(files)} trace file(s): {[f.name for f in files]}")
    for f in files[:2]:
        analyze_file(f)


if __name__ == "__main__":
    main()
