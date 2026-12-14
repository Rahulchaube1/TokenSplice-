# Editing a shared prompt above 10 trillion characters

[Run the benchmark](../benchmarks/trillions.py) · [Machine-readable results](../verification/trillions.json) · [API](api.md)

How much work does one instruction change require when the prompt contains millions of repeated pages? This experiment focuses on **offsets, structural sharing and edit correctness**. The input is deliberately repetitive. No model was called.

## What the prompt contains

Each of 100,001 reports begins with a distinct 44-character header. For example, report 50,001 starts with a newline followed by `Report 050000 | Summarize the following log`. A report contains 1,536 copies of a 65,536-character synthetic water-monitoring log. The zero-based report index modulo 1,024 selects its log template.

```text
100,001 × (44 + 1,536 × 65,536) = 10,066,434,663,340 characters
```

The program calls `Prompt.from_text` for each distinct page and header. Their total input length is **71,508,908 characters**. It uses `repeat` to build a block of pages, then uses `concat` to add the header and pages of each report to one immutable prompt. Each join in this fixture has a safe boundary. The program checks that none require re-encoding.

This represents over 10 TB of logical ASCII text without storing a flat 10 TB string. Passing 10 TB of unique text to the tokenizer, sending it to a model and testing an API context limit are all outside the scope of this experiment.

## What changed

In the middle report, the program replaces `Summarize` with `Extract action items from` at character offset **5,033,167,000,017**. Only the edited header is encoded again. It grows from 44 to 60 characters. The token patch starts at ID position **1,140,327,000,006**. It removes three IDs and inserts four. Character and ID positions are zero-based.

| Measurement | Before | After |
| --- | ---: | ---: |
| Logical characters | 10,066,434,663,340 | 10,066,434,663,356 |
| Ordinary tokens, o200k_base | 2,280,676,806,540 | 2,280,676,806,541 |

On Linux x86-64 with Python 3.12.14 and `tiktoken` 0.14.0, this run took **281.48 seconds**. Page and reference preparation took 22.57 seconds, assembly with header checks took 17.28 seconds and the full comparison took 241.62 seconds. The edit including the patch took 0.237 ms in this run. The full scan used four worker processes. Other tests ran on the same machine during part of the scan.

### Repeat run on 0.4.0

The [0.4.0 run](../verification/trillions-0.4.json) finished in 277.70 seconds with zero mismatches. The input fingerprints, counts, full traversal totals, patch position and inserted IDs matched the 0.3.0 result. Both times are single observations under changing system load.

## What the check covers

1. A separately configured upstream `tiktoken` encoder tokenizes each distinct page and every header. It also encodes adjacent page pairs and checks the text at both edges of each header. The [boundary rule](design.md) allows separate reference results to be joined here. Arbitrary strings cannot safely be split this way.
2. The initial token count and the starting token position of the edited header are computed from these reference lengths. The program checks that the old snapshot still contains its original text, verifies both local ID ranges, and applies the absolute patch to the corresponding reference window.
3. Four workers partition the **edited** snapshot at report boundaries. They traverse each of the 153,701,537 leaf occurrences. For every occurrence they compare the complete ASCII string and packed token IDs to separate reference buffers. The program rejects page comparisons that would use the same object on both sides. No equal pages are skipped.
4. The workers check for missing and extra blocks. Their combined character, ID and block totals must agree with the snapshot. A failure stops the run. SHA-256 values in the JSON identify the original headers and the ordered set of distinct templates, respectively.

The full comparison reuses the reference encodings. It does not invoke the upstream tokenizer on a single 10 TB input. The small configuration additionally flattens the edited fixture and checks every ID against **one** upstream encode.

## Reproduce

From the repository root, use 64-bit Python 3.10+ in a clean environment.

```bash
python -m pip install .
python benchmarks/trillions.py
```

The default command runs a small fixture. For the full run on Linux, start a standalone process with four workers. Allow several minutes of CPU time. The script prints progress to standard error and writes the JSON only after successful checks.

```bash
python benchmarks/trillions.py --full --workers 4 --output measured-trillions.json
```

Omit `--workers 4` to run serially on other platforms. The parallel path uses Linux fork to share read-only data. For comparisons between machines, check the input digests, counts and patch. Timing varies with hardware and load. The time for a single edit is one observation, unsuitable for predicting typical latency. The traversal also reads the same buffers repeatedly, so its rate cannot predict disk, network or unique-text throughput.

## Applying the technique

Keep reusable, pre-indexed sections in your application and use `concat` when assembling them. Choose a length limit that makes sense for the actual workload. Inspect small windows with `slice` and `id_slice`. An unsafe join may require retokenizing its edge blocks. The [API guide](api.md) lists operations that could expand a shared prompt in memory.
