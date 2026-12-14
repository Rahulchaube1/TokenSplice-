# API reference

Import from `tokensplice`. All text inputs use Unicode scalar values. Lone surrogates are rejected. All positions and limits are in Python characters, with half-open ranges. They differ from byte offsets, grapheme cluster positions, JavaScript UTF-16 offsets and token positions.

## Shared settings

| Name | Default | Contract |
| --- | --- | --- |
| `encoding` | `"o200k_base"` | One of `ENCODINGS`, also including `"cl100k_base"` |
| `max_chars` | `2_000_000` | Nonnegative integer for total characters per snapshot |
| `block_size` | `512` | Positive integer. Target minimum size of new blocks except the last in a rebuilt region |
| `keep_ids` | `True` | Store compact ID buffers with editable text |

`count(text, *, encoding=..., max_chars=...)` returns an integer after one full ordinary encode. The encoding is loaded lazily and retained per process. A one-shot call still allocates temporary token IDs.

## Stream

Create `Stream.start(*, encoding=..., max_chars=...)`. Call `s = s.append(fragment)` with decoded strings. A byte stream needs a UTF-8 incremental decoder so chunks ending mid-character wait for their remaining bytes. Every returned count is complete for the text received so far. There is no final flush.

- `len(s)` is the total number of characters observed. `s.count` is the ordinary-token count. `s.pending_chars` is the length of the suffix retained for future updates.
- `s.encoding` and `s.max_chars` expose the settings. The prefix is discarded. Keep your source separately if you need to export IDs, edit or verify the whole string.

## Prompt

Create `Prompt.from_text(text="", *, encoding=..., block_size=..., keep_ids=..., max_chars=...)`. Use the factories for construction. Updates return independent immutable snapshots. There is no hidden shared prompt cache.

| Method | Result |
| --- | --- |
| `append(text)` | A new snapshot with an added suffix |
| `concat(other)` | Join two prompts with the same encoding and ID storage mode. The left prompt supplies the length limit and target block size |
| `repeat(copies)` | Join this snapshot to itself the requested number of times. Zero copies produce an empty prompt |
| `replace(start, stop, text)` | Replace a range, insert at equal offsets, or delete using an empty replacement |
| `replace_many(edits)` | Apply an iterable of `Edit(start, stop, text)` objects in original coordinates. Disjoint ranges may touch. Shared starts are rejected |
| `sync(text)` | Compare to a new full string and rebuild a region containing the changes. Separated changes may require rebuilding the intervening text |
| `replace_with_patch(start, stop, text)` | A pair of the updated Prompt and TokenPatch. Requires `keep_ids=True` |
| `slice(start, stop)` | The indicated text without materializing the entire document |
| `id_slice(start, stop)` | Read a half-open range in **token** coordinates. Returns a list and only re-encodes touched blocks if IDs were discarded |
| `ids()` | An independent list. If IDs were not kept, re-encodes the entire document |
| `boundaries()` | An iterator over block ends in characters. The last boundary is the total length for a nonempty prompt |
| `verify()` | Check count against a fresh encode of stored text. Also compare all IDs when kept |

Read `count`, `text`, `encoding`, `max_chars`, `block_size`, `keep_ids`, `block_count` and `reencoded_chars` as properties. The last field reports characters reprocessed by the most recent update, including neighbors. It excludes later calls to `ids()` and `verify()`. Use `len(p)` for character length.

### Working with shared sections

`concat` checks the boundary between both inputs. When it cannot prove that the tokens stay independent, it tokenizes the last left block and first right block together. This is why joining `"hel"` and `"lo"` can produce a single token. Joining `"end"` and `" next"` reuses both sets of tokens unchanged.

`repeat` uses successive doublings and concatenations. Its `reencoded_chars` sums the work of those joins, including repeated repairs. A nonnegative integer number of copies is required. Both operations check the result against the left snapshot's `max_chars` and Python's `sys.maxsize` before assembly. Use 64-bit Python for trillion-scale offsets.

Choose `max_chars` deliberately. Increasing the limit does not reserve memory. Repeating text without safe boundaries can create an enormous single block. Only scale up a template after checking that joining two copies does not require expensive repair. Unrelated documents still require storage for their contents.

Use `slice` and `id_slice` for small reads. Avoid `.text`, `.ids()`, `.verify()` and full exports for large shared snapshots. These operations expand the entire logical document. Use `replace` for large deletions because `replace_with_patch` compares the IDs in the old and new regions. Even when blocks are shared, iterating all `boundaries()` visits every occurrence.

## TokenPatch

`start` and `stop` refer to **old token positions**. `ids` is an immutable tuple of replacement tokens. `old_count` is the expected source list length. `delta` is the signed change in length. `patch.apply_to(buffer)` mutates a Python list and returns None. A no-op patch may refer to the empty range at zero. It is valid only for the source revision, even if another revision has the same number of tokens. For concurrent clients, serialize changes per document and reject stale revisions before applying patches.

## Errors and recovery

- TypeError for invalid text, edit objects, offsets or keep_ids types. IndexError for invalid character ranges.
- ValueError for unsupported encoding names, invalid sizes, overlapping edits, exceeding limits, surrogates or incompatible patches.
- EncodingError for unreviewed backend versions, missing bundled resources or digest mismatches. Reinstall the verified wheel in a clean environment.
- Failed updates leave their source snapshots unchanged. If a reference check diverges, rebuild from the application's authoritative input and use the upstream encoder until investigated. An internal verify call cannot detect stale caller text.

The CLI accepts `count`, `ids` and `stream` with an optional path, `-e` or `--encoding`, and `--max-chars`. Only stream mode accepts `--chunk-size`. Exit code 0 signals success, 1 an input or runtime error, and 2 invalid arguments. A late stream error can follow earlier valid lines. Check the exit status.
