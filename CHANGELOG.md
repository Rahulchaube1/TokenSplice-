# Changes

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
