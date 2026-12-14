# Where incremental counting pays off

TokenSplice saves local processing when requests share text. A single provider call may spend far longer on transport, queuing and generation than on tokenization. Measure those phases separately before changing your stack. The experiments below used the installed 0.4.0 wheel on a Linux x86-64 VM, Python 3.12.14, tiktoken 0.14.0 and the bundled o200k_base vocabulary.

## A choice among 64 prompts

The [candidate harness](../benchmarks/candidates.py) reads six source files in this repository into a 35,184-character context. It appends a different synthetic review instruction to each candidate. Each decision uses the same 8,909-token limit and reserves 192 tokens for generation. Both methods accepted 34 out of 64 and agreed on each input count and remaining budget.

The baseline joins strings and calls upstream `encode_ordinary` for each candidate. The shared path creates a new stream inside every timed repetition, appends the context once and calls `count_with` on each candidate. This includes the initial prefix cost on every run. Data preparation, model inference, provider requests and validation are outside the timer. Both encoders are warm. Each method runs five times on the same logical CPU, alternating the order.

| Candidates | Full encode median | Shared prefix median | Range for full encode | Range for shared prefix |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.64 ms | 3.71 ms | 3.22–15.98 ms | 3.02–17.41 ms |
| 64 | 422.67 ms | 8.89 ms | 226.64–460.45 ms | 7.84–21.28 ms |

The one-candidate ranges overlap substantially. Choose `count` for a standalone string. The 64-candidate result applies to repeated full recounts with a long common prefix and relatively short suffixes. Other caching methods, different inputs and production workloads may perform differently. [Raw repetitions and input digest](../verification/candidates.json)

## What the packed buffer changes

The pinned tiktoken package supplies the Rust tokenizer. For ordinary text of at least 256 characters, TokenSplice reads the byte length of its native uint32 buffer. For editable blocks that retain IDs, it copies packed bytes directly. The tree, API and orchestration remain Python. The code uses a version-specific low-level interface, so any tiktoken upgrade needs compatibility and correctness checks.

For a separate one-million-character input constructed by repeating the same source files, both methods counted 238,717 tokens. Python's `tracemalloc` reported 8,450,492 peak bytes for `len(enc.encode_ordinary(text))` and 764 for `count(text)` after loading both encoders and constructing the input. This isolates Python objects allocated during the count. **Native allocations, including the Rust token buffer, are outside this measurement.** A 238,717-element uint32 payload alone occupies 954,868 bytes.

## 256 active sessions

The [session harness](../benchmarks/sessions.py) starts a fresh Linux process for each mode, warms its vocabulary, then creates 256 independent snapshots from the same code with a distinct session label. The snapshots share no explicit prompt subtrees across sessions. The program samples process resident memory from `/proc/self/status` after garbage collection, before and after holding the sessions. It also counts the characters the library retains.

| Mode | Retained characters | Warm RSS | RSS with sessions |
| --- | ---: | ---: | ---: |
| Append-only stream, pending cap 128 | 9,984 | 96.46 MiB | 96.48 MiB |
| Editable, counts only | 9,010,944 | 96.53 MiB | 102.47 MiB |
| Editable, packed IDs | 9,010,944 | 97.41 MiB | 112.94 MiB |

All modes represented the same 9,010,944 logical characters and 2,150,912 tokens. These are single observations on this machine. RSS includes Python, the vocabulary, native memory and allocator slack. The after measurement excludes transient peaks during construction. The streaming mode discards old text and cannot provide edits or old IDs. It is only a substitute when the workload permits that trade-off. [Raw process measurements](../verification/sessions.json)

## Operating limits

- Bound the total input per request, fragment sizes, active sessions and session lifetime separately. A pending limit bounds retained characters per stream. A long sequence without safe cuts can exceed that limit. Reject or reroute the input explicitly.
- Keep snapshots private to the appropriate session. Reuse a prefix across tenants only if the application is authorized to share the underlying data. Expire old snapshots, including any references held by queues or caches.
- For large deletions the patch implementation reads the edges of the old range lazily. Constructing replacement IDs and moving a caller-owned list can still be expensive.
- Benchmark concurrent throughput, p95 latency and process memory on the actual deployment. This library has no native vLLM or SGLang integration. No GPU, model-generation or provider billing gains were measured.

## Reproduce

Run from the repository root after installation. The timings used one pinned logical CPU. Choose an available CPU on your own machine. Only the session test needs Linux.

```bash
taskset -c 2 python benchmarks/candidates.py
python benchmarks/sessions.py
```

The [earlier agent experiment](benchmarks.md) used version 0.2.0 and public histories. Keep those measurements distinct from the 0.4.0 comparison above.
