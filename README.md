<p align="center">
  <img src="src/tokensplice/assets/icon.png" width="92" alt="TokenSplice folded T">
</p>

<h1 align="center">TokenSplice</h1>

<p align="center"><strong>Count a prompt once. Check many continuations. Edit only what changed.</strong></p>

<p align="center">
  <a href="https://github.com/Rahulchaube1/TokenSplice-/actions/workflows/check.yml"><img alt="Library validation" src="https://github.com/Rahulchaube1/TokenSplice-/actions/workflows/check.yml/badge.svg?branch=main"></a>
  <a href="#quickstart"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3572A5?style=flat-square"></a>
  <a href="https://github.com/openai/tiktoken"><img alt="tiktoken 0.14.0" src="https://img.shields.io/badge/tiktoken-0.14.0-E47B20?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-2A8C70?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#demo-gallery">Demos</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="docs/integrations.md">Model integrations</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="#research-and-author">Author</a> ·
  <a href="#support">Support</a>
</p>

TokenSplice is a Python library for **counting and editing prompts that share text**. Check which documents fit a token budget, update an editor’s token IDs after a change, or keep a running count as a transcript grows. The two bundled [tiktoken](https://github.com/openai/tiktoken) vocabularies work offline.

[![Replay of 46 public agent turns. The final prompt has 119,353 characters and 27,248 tokens. Only 4,068 characters were re-encoded on that turn.](docs/assets/agent.gif)](benchmarks/demos.py#L37)

On the final turn of this [public coding-agent history](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), TokenSplice re-encoded **4,068 of 119,353 characters**. The stream count and editable token IDs matched a fresh encode on all 46 turns.

[Replay the history](docs/demos.md#replay-the-public-history) · [Read every turn’s counts](verification/demos.json) · [See the boundary rules](docs/design.md)

## Quickstart

Install from GitHub with Python 3.10+ and Git.

```bash
python -m pip install "git+https://github.com/Rahulchaube1/TokenSplice-.git"
```

### Check several options against one context

```python
from tokensplice import Budget, Stream

budget = Budget(4_096, reserve=512)
prefix = Stream.start(max_pending_chars=256).append("Review this change. " * 500)

for option in ["List risks.", "Suggest tests.", "Explain the trade-offs."]:
    decision = budget.check(prefix.count_with(option))
    print(option, decision.fits, decision.remaining)
```

Each option starts from the same prefix. The stream keeps a count and only the unfinished suffix. Call `prefix = prefix.append(option)` to commit a choice. A 256-character pending limit rejects updates that would need a longer suffix to preserve correctness.

### Update a list of token IDs after an edit

```python
from tokensplice import Prompt

original = Prompt.from_text("Ship on Friday.")
ids = original.ids()
updated, patch = original.replace_with_patch(8, 14, "Monday morning")
patch.apply_to(ids)

assert original.text == "Ship on Friday."
assert updated.text == "Ship on Monday morning."
assert ids == updated.ids()
```

Text edits use Python character offsets. Patches use **token offsets**. The stop position is excluded in both cases. Apply each patch once to the exact source revision. For a one-off count, use `count(text)`.

## Demo gallery

These animations show output from the [runnable examples](benchmarks/demos.py). Playback timing is illustrative. Every example checks its result against the upstream tokenizer. [Read the transcripts](verification/demos.json) or [reproduce them locally](docs/demos.md).

| Stream a CLI input | Join two indexed sections |
| --- | --- |
| [![CLI output for four prefixes of hello world, with final count 3.](docs/assets/stream.gif)](benchmarks/demos.py#L64) | [![Joining hel and lo produces one token. The second example reuses a safe boundary.](docs/assets/joins.gif)](benchmarks/demos.py#L84) |
| **Patch a live ID buffer** | **Rename a variable in nine places** |
| [![An edit replaces one ID with two and preserves the other three IDs.](docs/assets/patch.gif)](benchmarks/demos.py#L96) | [![Nine edits in the actual AVL source re-encode 568 characters.](docs/assets/batch.gif)](benchmarks/demos.py#L111) |
| **Choose a document under budget** | **Sync a complete document** |
| [![Of three repository files, two fit a 1,024-token budget.](docs/assets/budget.gif)](benchmarks/demos.py#L145) | [![An edit to the design notes needs 389 characters re-encoded.](docs/assets/sync.gif)](benchmarks/demos.py#L129) |
| **Compare two vocabularies** | **Read a distant ID window** |
| [![Counts for English, Portuguese, Hindi and Chinese under both bundled encodings.](docs/assets/languages.gif)](benchmarks/demos.py#L163) | [![Last three IDs checked after editing a 10.5 trillion character shared prompt.](docs/assets/window.gif)](benchmarks/demos.py#L175) |

### Run the examples

```bash
git clone https://github.com/Rahulchaube1/TokenSplice-.git
cd TokenSplice-
python -m pip install .
python benchmarks/demos.py check
python benchmarks/demos.py agent --fetch
python benchmarks/candidates.py
```

The check runs local cases and any cached trace. The `--fetch` flag downloads a public dataset row if it is missing. The CLI also reads standard input.

```console
$ printf 'hello' | tokensplice stream --chunk-size 3
{"chars": 3, "count": 1}
{"chars": 5, "count": 1}
```

## Model integrations

| What you need | API | How it works |
| --- | --- | --- |
| Incremental ordinary text | `Stream` or `Prompt` | Local Rust tokenizer and Python snapshots for `o200k_base` and `cl100k_base` |
| Explicit control tokens | `count(text, allowed_special={...})` | One-shot local count with an explicit allowlist |
| Another tokenizer or chat model | `budget.text(tokenizer, text)` or `budget.chat(tokenizer, messages)` | One full pass through the supplied tokenizer or Hugging Face chat template |
| Claude, Gemini or OpenAI Responses | `budget.anthropic`, `budget.gemini`, `budget.openai` | Explicit request to the provider’s input-count endpoint via your SDK client |

For Llama, Qwen or DeepSeek deployments, supply the tokenizer and chat template for the model revision you actually serve. The client methods send data to the configured provider. Preflight counts can differ from billed usage. [Examples, supported inputs and privacy](docs/integrations.md) · [API reference](docs/api.md)

## Performance

### Choosing among 64 possible continuations

TokenSplice 0.4.0 checked 64 review instructions against **35,184 characters of this repository’s source code**. Each method included the first count and made the same budget decisions. **34 candidates fit** after reserving 192 tokens for output.

| Local CPU work | Full recounts | Shared prefix |
| --- | ---: | ---: |
| One candidate | 4.64 ms | 3.71 ms |
| 64 candidates | 422.67 ms | 8.89 ms |

These are medians of five warm runs on one logical CPU. The candidate instructions are synthetic. The gain comes from avoiding repeated work on the same prefix. For an application making a single remote request, network and model time can dwarf the few milliseconds spent counting tokens.

[Run the comparison](benchmarks/candidates.py) · [All samples and input hash](verification/candidates.json) · [Memory and timing methodology](docs/workloads.md)

### Growing coding-agent transcripts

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

## Scale tests

<details>
<summary><strong>One word in a 1.5-million-character string</strong> · Full ID comparison</summary>

[![Animated example showing an edit inside a 1.5-million-character prompt. Replacing Summarize with Translate re-encodes 514 characters. All 330,000 token IDs match a full encode.](docs/assets/edit-demo.gif)](examples/demo.py)

In this [reproducible demo](examples/demo.py), one word changes in the middle of a synthetic prompt. TokenSplice re-encodes **514 of 1,500,000 characters**. The example separately runs a full encode to verify every ID.

</details>

<details>
<summary><strong>One edited prompt above 10 trillion logical characters</strong> · Repeated pages</summary>

[![An edit inside a shared 10.066 trillion character prompt re-encodes 60 characters. The full comparison checks every occurrence against reference text and token IDs.](docs/assets/trillions.gif)](docs/trillions.md)

**One prompt, 10,066,434,663,340 logical characters.** Changing the instruction in report 50,001 re-encoded **60 characters**. The validation pass compared every character and all **2,280,676,806,541 token IDs** in the edited snapshot with reusable reference results.

The test deliberately repeats 1,024 synthetic pages across 100,001 reports. TokenSplice initially encoded 71,508,908 characters and shared the rest. This measures local editing and verification. It makes no claim about unique 10 TB inputs or a model’s context window.

[How the test works](docs/trillions.md) · [Run it yourself](benchmarks/trillions.py) · [0.3.0 results](verification/trillions.json) · [0.4.0 rerun](verification/trillions-0.4.json)

</details>

## Memory and limits

In [256 independent sessions](verification/sessions.json), the append-only streams retained 9,984 characters across 9,010,944 characters of input. The process used 96.48 MiB of resident memory with streams, 102.47 MiB with count-only editable snapshots and 112.94 MiB with full editable snapshots. Each mode ran in a separate warmed process. [Measurement details](docs/workloads.md#256-active-sessions)

- `Stream` discards the sealed prefix. Set `max_pending_chars` to bound the suffix retained per stream. This limit does not cover temporary buffers or total process memory.
- `Prompt` keeps the actual text. Use `keep_ids=False` for editable counts without retained ID arrays. Release old snapshots when you no longer need them.
- `concat` and `repeat` share reusable blocks. Use `slice` and `id_slice` for small reads. Full exports such as `.text`, `.ids()` and `.verify()` can exhaust memory on a large shared snapshot.
- The default limit is two million characters. Long runs without a safe boundary can force a full recount. The library does not change a model’s context window or accelerate generation.

[Design and trade-offs](docs/design.md) · [Deployment notes](docs/workloads.md) · [Changelog](CHANGELOG.md)

## Research and author

**[Rahul Chaube](https://www.rahulchaube1.com/)** leads the TokenSplice project and its research into incremental token counting. The project uses AI-assisted development and testing. The experiments test when an application can safely reuse an earlier count and when it must tokenize the text again.

[Portfolio](https://www.rahulchaube1.com/) · [GitHub](https://github.com/Rahulchaube1) · [LinkedIn](https://www.linkedin.com/in/rahulchaube1) · [Hugging Face](https://huggingface.co/oncody) · [X](https://x.com/RahulChaube_) · [EverestQ](https://www.everestqai.com/) · [Contact](https://www.rahulchaube1.com/contact)

Follow the work from [the boundary argument](docs/design.md#the-boundary-rule) through [differential tests](tests/test_reference.py), [public trace fingerprints](verification/metadata.json), [raw measurements](verification/raw_us.csv) and [validation runs](https://github.com/Rahulchaube1/TokenSplice-/actions/workflows/check.yml). [Commit history](https://github.com/Rahulchaube1/TokenSplice-/commits/main/) records how the implementation changed.

## Support

- **Need help?** [Search issues](https://github.com/Rahulchaube1/TokenSplice-/issues) or [report an incorrect count](https://github.com/Rahulchaube1/TokenSplice-/issues/new?template=bug_report.md). Share a small example with private text and credentials removed.
- **Have a benchmark?** [Submit a performance report](https://github.com/Rahulchaube1/TokenSplice-/issues/new?template=performance.md). Slower cases are especially useful.
- **Want to contribute?** [Fork TokenSplice](https://github.com/Rahulchaube1/TokenSplice-/fork) and follow the [contributor guide](CONTRIBUTING.md). If the library helps you, a star helps others find it.
- **Support development** through [Rahul’s Buy Me a Coffee page](https://buymeacoffee.com/rahulchaube).

## License

[MIT](LICENSE) © Rahul Chaube. Bundled tokenizer resources retain their [upstream notices](src/tokensplice/data/NOTICE.txt).
