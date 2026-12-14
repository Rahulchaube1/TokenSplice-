"""Measure the same workloads against a fresh upstream encode. Run traces.py first."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import tiktoken
from reference import reference
from traces import OFFSETS, turns

from tokensplice import ENCODINGS, Prompt, Stream, __version__

REPS = 3
METHODS = ["full", "stream", "index", "sync", "patch"]
OUT = Path("measured")


def scenarios(data):
    for offset, (_, parts) in data.items():
        yield "agent", offset, [("append", s) for s in parts]
    for offset, (_, parts) in data.items():
        yield "fresh", offset, [("append", "".join(parts))]
    base = "".join(data[65000][1])
    rng = random.Random(448)
    edits = []
    for n in range(60):
        start = rng.randrange(len(base) // 8, 7 * len(base) // 8)
        edits.append(("edit", start, start + 16, f"note {n:011d}"))
    yield "middle", 65000, [("append", base), *edits]
    yield "unbroken", -1, [("append", "a" * 8000)] + [("append", "a" * 50)] * 40
    yield "tiny", -1, [("append", "Hi! ")] * 36


def measure(enc, data, writer, samples):
    ref = reference(enc)
    basis = "A first example. 123 नमस्ते! " * 120
    ref.encode_ordinary(basis)
    Prompt.from_text(basis, encoding=enc).ids()
    Stream.start(encoding=enc).append(basis)
    rng = random.Random(1005)
    for group, offset, ops in scenarios(data):
        order = METHODS.copy()
        if group == "middle":
            order.remove("stream")
        for rep in range(REPS):
            states = {}
            text = ""
            for idx, op in enumerate(ops):
                text = text + op[1] if op[0] == "append" else text[: op[1]] + op[3] + text[op[2] :]
                rng.shuffle(order)
                timings = {}
                for name in order:
                    start = perf_counter_ns()
                    if name == "full":
                        expected = ref.encode_ordinary(text)
                    elif name == "stream":
                        if idx == 0:
                            states[name] = Stream.start(encoding=enc)
                        states[name] = states[name].append(op[1])
                    elif name == "patch":
                        if idx == 0:
                            states[name] = Prompt.from_text(text, encoding=enc)
                            buffer = states[name].ids()
                        else:
                            p = states[name]
                            args = (len(p), len(p), op[1]) if op[0] == "append" else op[1:]
                            states[name], delta = p.replace_with_patch(*args)
                            delta.apply_to(buffer)
                            del p
                    elif idx == 0:
                        states[name] = Prompt.from_text(text, encoding=enc, keep_ids=False)
                    elif name == "sync":
                        states[name] = states[name].sync(text)
                    elif op[0] == "append":
                        states[name] = states[name].append(op[1])
                    else:
                        states[name] = states[name].replace(*op[1:])
                    timings[name] = (perf_counter_ns() - start) / 1000
                assert all(p.count == len(expected) for p in states.values())
                assert buffer == expected
                if rep == 0:
                    assert states["patch"].ids() == expected
                    assert all(states[m].text == text for m in ("index", "patch", "sync"))
                include = idx > 0 or group not in ("middle", "unbroken")
                writer.writerow(
                    {
                        "encoding": enc,
                        "group": group,
                        "offset": offset,
                        "step": idx,
                        "rep": rep,
                        "include": int(include),
                        "tokens": len(expected),
                        "chars": len(text),
                        "reencoded": states["index"].reencoded_chars,
                        **timings,
                    }
                )
                if include:
                    samples[(enc, group, offset, idx)].append(timings)
        print(enc, group, offset, len(ops), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    OUT.mkdir(exist_ok=True)
    data = {i: turns(i) for i in OFFSETS}
    metadata = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        tokensplice=__version__,
        tiktoken=tiktoken.__version__,
        reps=REPS,
        pinned=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        traces=[
            dict(
                offset=i,
                problem=key,
                turns=len(parts),
                sha256=sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest(),
            )
            for i, (key, parts) in data.items()
        ],
    )
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    samples = defaultdict(list)
    with (OUT / "raw_us.csv").open("w", newline="") as file:
        w = csv.DictWriter(
            file,
            fieldnames=[
                "encoding",
                "group",
                "offset",
                "step",
                "rep",
                "include",
                "tokens",
                "chars",
                "reencoded",
                *METHODS,
            ],
        )
        w.writeheader()
        for enc in ENCODINGS:
            measure(enc, data, w, samples)
    groups = defaultdict(list)
    for (enc, group, offset, _step), rows in samples.items():
        groups[(enc, group)].append((offset, {m: median(row[m] for row in rows) for m in rows[0]}))
    with (OUT / "summary.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "encoding",
                "group",
                "method",
                "n",
                "total_ms",
                "median_us",
                "p95_us",
                "speedup",
                "median_trace_speedup",
            ]
        )
        for (enc, group), ops in groups.items():
            for method in METHODS:
                if method not in ops[0][1]:
                    continue
                values = [x[method] for _, x in ops]
                ratios = []
                for off in set(i for i, _ in ops):
                    trace = [x for i, x in ops if i == off]
                    ratios.append(sum(x["full"] for x in trace) / sum(x[method] for x in trace))
                w.writerow(
                    [
                        enc,
                        group,
                        method,
                        len(values),
                        round(sum(values) / 1000, 3),
                        round(median(values), 3),
                        round(sorted(values)[ceil(0.95 * len(values)) - 1], 3),
                        round(sum(x["full"] for _, x in ops) / sum(values), 3),
                        round(median(ratios), 3),
                    ]
                )


if __name__ == "__main__":
    main()
