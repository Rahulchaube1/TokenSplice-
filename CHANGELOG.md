# Changes

## 0.4.0 • 14 December 2026

- Added `Stream.count_with` for candidate continuations and `max_pending_chars` for explicit per-stream retention limits.
- Added `Budget` and `BudgetResult` for local counts, Hugging Face tokenizers and chat templates, plus explicit SDK count calls for Anthropic, Gemini and OpenAI Responses.
- Added an optional special-token allowlist to one-shot `count`. Incremental APIs retain ordinary-text semantics.
- Read packed Rust token buffers for longer inputs. Large deletion patches no longer expand the removed ID range into a list.
- Added a real agent replay, terminal demo gallery, 64-candidate benchmark, process memory measurements and a new full scale-test run.

## 0.3.0 • 14 December 2026

- Added `Prompt.concat` to join indexed text and `Prompt.repeat` to reuse repeated sections. Both repair uncertain token boundaries and preserve immutable snapshots.
- Added `Prompt.id_slice` for token ranges without exporting the entire prompt.
- Added a reproducible [shared-prompt stress test](docs/trillions.md) and regression tests covering trillion-scale offsets with both encodings. The default two-million-character limit remains in place.

## 0.2.0 • 14 December 2026

- The wheel includes checked data for two encodings. Tokenization no longer requires a first-run download or changes to the global tiktoken cache.
- Prompt snapshots share a balanced tree with character and token totals. Small edits copy the paths to affected blocks.
- Added token patches for in-place list maintenance, atomic batches of text edits, efficient text slicing and a public block-boundary iterator.
- Added a one-shot count function, typed API, command line tools, local examples, offline tests, and a release validation workflow.
- The 0.1 public factories and immutable update style remain available. Consumers of private block arrays should switch to boundaries(), slice() or ids().

## 0.1.0 • 14 December 2026

Research prototype with two ordinary-text encodings, editable prompts and append-only streams.
