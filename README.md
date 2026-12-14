<p align="center">
  <img src="src/tokensplice/assets/icon.png" width="92" alt="TokenSplice folded T">
</p>

<h1 align="center">TokenSplice</h1>

<p align="center"><strong>Edit a long prompt. Recount only the part that changed.</strong></p>

<p align="center">
  <a href="#quickstart"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3572A5?style=flat-square"></a>
  <a href="https://github.com/openai/tiktoken"><img alt="tiktoken 0.14.0" src="https://img.shields.io/badge/tiktoken-0.14.0-E47B20?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-2A8C70?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="docs/api.md">API reference</a> ·
  <a href="docs/design.md">How it works</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

TokenSplice is a Python library for **incremental token counting and editing** with [tiktoken](https://github.com/openai/tiktoken). Keep a running count as text streams in, try different versions of a prompt, or update a list of token IDs after an edit. Both supported vocabularies ship with the library, so it runs offline after installation.

[![An edit inside a shared 10.066 trillion character prompt re-encodes 60 characters. The full comparison checks every occurrence against reference text and token IDs.](docs/assets/trillions.gif)](docs/trillions.md)

**One prompt, 10,066,434,663,340 logical characters.** Changing the instruction in report 50,001 re-encoded **60 characters**. The validation pass compared every character and all **2,280,676,806,541 token IDs** in the edited snapshot with reusable reference results.

The test deliberately repeats 1,024 synthetic pages across 100,001 reports. TokenSplice initially encoded 71,508,908 characters and shared the rest. This measures local editing and verification. It makes no claim about unique 10 TB inputs or a model’s context window.

[How the test works](docs/trillions.md) · [Run it yourself](benchmarks/trillions.py) · [Measured results](verification/trillions.json)

## Quickstart

Install from GitHub with Python 3.10+ and Git.

```bash
python -m pip install "git+https://github.com/Rahulchaube1/TokenSplice-.git"
```

For a one-off count, call `count`. For a stream, keep the snapshot returned by each append.

```python
from tokensplice import Stream, count

s = Stream.start()
for fragment in ["hel", "lo"]:
    s = s.append(fragment)

assert s.count == count("hello") == 1
```

Why keep a snapshot? The fragments `"hel"` and `"lo"` cost two tokens when counted separately. Joined together, `"hello"` costs one. TokenSplice revisits the unfinished suffix so it can correct the boundary.

## Edit a prompt

Each edit returns a new snapshot. Unchanged blocks are shared, so you can explore alternatives without losing the original.

```python
from tokensplice import Prompt

original = Prompt.from_text("Summarize this report.")
revised = original.replace(0, 9, "Translate")
candidate = revised.append(" Write in Hindi.")

assert original.text == "Summarize this report."
assert revised.text == "Translate this report."
print(candidate.count, candidate.reencoded_chars)
```

[![Animated example showing an edit inside a 1.5-million-character prompt. Replacing Summarize with Translate re-encodes 514 characters. All 330,000 token IDs match a full encode.](docs/assets/edit-demo.gif)](examples/demo.py)

In this [reproducible demo](examples/demo.py), one word changes in the middle of a synthetic prompt. TokenSplice re-encodes **514 of 1,500,000 characters**. The example separately runs a full encode to verify every ID.

### Keep an ID buffer current

If your application already holds the token IDs, apply a small slice update instead of exporting the full list again.

```python
from tokensplice import Prompt

p = Prompt.from_text("Summarize this report.")
ids = p.ids()
q, patch = p.replace_with_patch(0, 9, "Translate")
patch.apply_to(ids)

assert ids == q.ids()
assert q.verify()
```

Text edits use Python character offsets. Patches use **token offsets**. Both ranges exclude the stop position. Apply a patch once to its original buffer. TokenSplice checks the length, so applications that handle concurrent edits must also track document revisions.

### Reuse an indexed section

Use `concat` to join indexed prompts and `repeat` for repeated sections. TokenSplice checks the join and repairs the edge blocks if tokens could cross it.

```python
from tokensplice import Prompt

unit = Prompt.from_text(" sample", max_chars=11_000_000_000_000)
prompt = unit.repeat(1_500_000_000_000)
assert len(prompt) == 10_500_000_000_000
assert prompt.reencoded_chars == 0

at = len(prompt) // 2
edited = prompt.replace(at + 1, at + 7, "result")
assert edited.slice(at, at + 7) == " result"
assert prompt.slice(at, at + 7) == " sample"
print(edited.id_slice(edited.count - 3, edited.count))
```

This example needs 64-bit Python. The leading space makes each join safe for reuse. Only raise `max_chars` deliberately. Use small reads on shared prompts because `.text`, `.ids()` and `.verify()` would expand the whole input in memory.

### Choose an interface

| What you have | Use | What it keeps |
| --- | --- | --- |
| A single string | `count(text)` | Loaded encoder only |
| Streaming text | `Stream.start().append(chunk)` | Count and unfinished suffix |
| Precise edit positions | `p.replace(start, stop, text)` | Shared document blocks |
| Multiple edits | `p.replace_many([Edit(0, 3, "new"), ...])` | One snapshot using original positions |
| A new copy of the full text | `p.sync(text)` | Matching outer blocks |
| A prompt with a token budget | `Prompt.from_text(text, keep_ids=False)` | Text and counts without stored IDs |

See [the API reference](docs/api.md) for input limits, atomic edits, recovery and error handling.

## Performance

With TokenSplice 0.2.0, we replayed **570 turns from 16 public coding-agent histories** on one CPU, including the first turn of each history. The table compares total local tokenization time with a fresh `tiktoken.encode_ordinary` call on each complete prompt.

| Operation | o200k_base | Speedup | cl100k_base | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Full tiktoken encode | 2,365.63 ms | 1.00× | 3,755.62 ms | 1.00× |
| Append-only stream | 123.43 ms | **19.17×** | 177.85 ms | **21.12×** |
| Editable count with known offsets | 169.89 ms | 13.92× | 236.94 ms | 15.85× |
| Complete text supplied to sync | 232.37 ms | 10.18× | 313.87 ms | 11.97× |
| Maintain a complete ID buffer | 214.42 ms | 11.03× | 280.87 ms | 13.37× |

Long histories contribute more to these totals. The median gain per conversation for editable counts was **7.74×** with `o200k_base`. On 16 fresh documents, building the editable index took **126 ms** versus **104 ms** for a full encode. Use `count` for short or one-off inputs.

These measurements cover CPU tokenization. Model latency, generation cost and provider billing were outside the experiment.

[Method and counterexamples](docs/benchmarks.md) · [Raw timings](verification/raw_us.csv) · [Results](verification/summary.csv) · [Replay harness](benchmarks/replay.py)

## Try the demo and CLI

```bash
git clone https://github.com/Rahulchaube1/TokenSplice-.git
cd TokenSplice-
python -m pip install .
python examples/demo.py
python benchmarks/trillions.py
python examples/quickstart.py
tokensplice count README.md
tokensplice stream --chunk-size 256 README.md
```

The CLI also accepts standard input. Stream mode emits cumulative counts as JSON Lines.

```console
$ printf 'hello' | tokensplice stream --chunk-size 3
{"chars": 3, "count": 1}
{"chars": 5, "count": 1}
```

## How it works

1. TokenSplice finds conservative boundaries in the two supported pre-tokenization patterns. It leaves uncertain regions together.
2. An immutable balanced tree stores character lengths and token counts. For an edit, the library rebuilds affected blocks and the paths to them. Other branches stay shared.
3. When you need IDs, the patch trims unchanged tokens from both ends of the rebuilt region.

**Limits.** Only ordinary Unicode text with `o200k_base` (default) and `cl100k_base` is supported. Special-token spellings stay ordinary text. Long runs with no safe boundary can force a full recount. Snapshots retain text in memory, so isolate sessions and expire old revisions. The default limit is two million characters per snapshot.

For exact API request accounting, use your provider’s counter. Chat formatting, tools, files and images can introduce extra tokens. [Design notes](docs/design.md) explain the boundary rules and memory trade-offs.

## Contributing

Found a case where a token differs, or a workload where indexing is slower? [Open an issue](https://github.com/Rahulchaube1/TokenSplice-/issues/new/choose) with a small, non-sensitive example. Reproducible counterexamples and benchmarks are especially useful.

[Contributor guide](CONTRIBUTING.md) · [Test evidence](verification/README.md) · [Changelog](CHANGELOG.md)

## License

[MIT](LICENSE) © Rahul Chaube. Bundled tokenizer resources retain their [upstream notices](src/tokensplice/data/NOTICE.txt).
