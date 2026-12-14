# Version 0.2.0 measurements

Run on Linux x86-64, Python 3.12.14, a single pinned logical CPU on a virtualized AMD EPYC 7763 and tiktoken 0.14.0. Times reflect this machine and workload. The measured operation is local tokenization. The test makes no inference or billing requests.

## 570 turns across 16 public coding-agent histories

| Operation | o200k_base total | Gain | cl100k_base total | Gain |
| --- | ---: | ---: | ---: | ---: |
| Full upstream encoding | 2365.63 ms | 1.00× | 3755.62 ms | 1.00× |
| Append-only Stream | 123.43 ms | 19.17× | 177.85 ms | 21.12× |
| Editable Prompt count with append offsets | 169.89 ms | 13.92× | 236.94 ms | 15.85× |
| Full text received by sync | 232.37 ms | 10.18× | 313.87 ms | 11.97× |
| Maintain and update a complete ID buffer | 214.42 ms | 11.03× | 280.87 ms | 13.37× |

The median per-conversation gain for editable counts was 7.74× with o200k_base and 8.13× with cl100k_base. The aggregate gives more weight to large histories. One trace contributed 220 of the 570 turns. For the o200k_base editable count, median per-update latency was 0.161 ms and p95 was 0.851 ms. The corresponding full-encode latencies were 3.570 ms and 9.643 ms.

## Counterexamples and stress tests

For 16 fresh documents the o200k_base editable counter took 126.38 ms versus 103.84 ms for full encoding. Thirty-six small appends of four characters took 0.535 ms versus 0.292 ms. Repeated letters also prevented reuse. With 60 synthetic 16-character replacements inside an already indexed long document, the same counter was 51.92× faster. This last result excludes setup and assumes precise edit positions.

## Method

The trace downloader uses the public [Nebius SWE-agent dataset](https://huggingface.co/datasets/nebius/SWE-agent-trajectories). Offsets 0 through 75,000 in steps of 5,000 cover 16 distinct issue IDs. Each message is a bracketed role followed by a newline, its text and another newline. The benchmark measures the growing transcript immediately before each recorded agent answer. This plain-text rendering excludes chat templates. Trace bodies are not distributed.

We preloaded both encoders, shuffled the measurement order with a fixed seed and timed each operation three times using a monotonic wall clock. Each step contributes its median time. Aggregate speedup is the sum of reference times divided by the sum of method times. Fresh history creation is included. Synthetic middle edits and unbroken-letter appends exclude their setup. Caller input assembly and correctness checks are outside the timing window. ID patch timing includes initial ID materialization and subsequent in-place application. The harness compares all counts and the patched buffer to full upstream tokenization at every step.

## Reproduce

```sh
python benchmarks/traces.py
python benchmarks/replay.py
python benchmarks/fuzz.py
```

Run from an installed project. The first step accesses Hugging Face and downloads inert JSON. To reproduce CPU affinity on Linux, replace the second command with `taskset -c 2 python benchmarks/replay.py` if CPU 2 is available. Compare rendered input hashes in measured/metadata.json to verification/metadata.json. The raw timings are in microseconds and include a column marking the scored operations. Public datasets and runtimes may change.
