"""Measure a shared-prefix decision and a one-shot control. No model calls."""

import gc
import json
import platform
import tracemalloc
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import tiktoken
from reference import reference

from tokensplice import Budget, Stream, __version__, count

ROOT = Path(__file__).resolve().parents[1]
FILES = ("_tree.py", "prompt.py", "stream.py", "_core.py", "budget.py", "cli.py")
REPEATS = 5


def timings(fn, expected):
    start = perf_counter_ns()
    observed = fn()
    ms = (perf_counter_ns() - start) / 1e6
    if observed != expected:
        raise RuntimeError("candidate decision mismatch")
    return round(ms, 4)


def peak(fn, expected):
    gc.collect()
    tracemalloc.start()
    try:
        if fn() != expected:
            raise RuntimeError("one-shot count mismatch")
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run():
    enc = reference("o200k_base")
    prefix = "\n".join(
        (ROOT / "src/tokensplice" / name).read_text(encoding="utf-8") for name in FILES
    )
    # A synthetic choice of review prompts against real repository files.
    candidates = [
        f"\nReview part {i + 1}. " + "Check the bounds and explain the failure mode. " * (i + 1)
        for i in range(64)
    ]
    budget = Budget(len(enc.encode_ordinary(prefix)) + 512, reserve=192)
    count(prefix)
    report = {
        "tokensplice": __version__,
        "tiktoken": tiktoken.__version__,
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "encoding": enc.name,
        "files": FILES,
        "prefix_sha256": sha256(prefix.encode()).hexdigest(),
        "prefix_chars": len(prefix),
        "budget": budget.limit,
        "reserve": budget.reserve,
        "max_pending_chars": 128,
        "cases": [],
    }
    for size in (1, 64):
        options = candidates[:size]

        def baseline(options=options):
            return [budget.check(len(enc.encode_ordinary(prefix + s))) for s in options]

        def shared(options=options):
            base = Stream.start(max_pending_chars=128).append(prefix)
            return [budget.check(base.count_with(s)) for s in options]

        expected = baseline()
        if shared() != expected:
            raise RuntimeError("warmup mismatch")
        times = {"full": [], "shared": []}
        methods = [("full", baseline), ("shared", shared)]
        for _ in range(REPEATS):
            for label, call in methods:
                times[label].append(timings(call, expected))
            methods.reverse()
        report["cases"].append(
            {
                "candidates": size,
                "fits": sum(item.fits for item in expected),
                "samples_ms": times,
                "median_ms": {k: median(v) for k, v in times.items()},
            }
        )
    text = (prefix * (1_000_000 // len(prefix) + 1))[:1_000_000]
    expected_count = len(enc.encode_ordinary(text))
    report["python_heap_peak_bytes"] = {
        "characters": len(text),
        "tokens": expected_count,
        "list_count": peak(lambda: len(enc.encode_ordinary(text)), expected_count),
        "count": peak(lambda: count(text), expected_count),
    }
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
