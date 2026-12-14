# How edits reuse previous work

## The boundary rule

The reference ordinary encoder applies byte-pair encoding separately to each regex match. We use a conservative subset of boundaries shared by both bundled patterns. A letter from a fixed set can be followed by selected ASCII separators or an ASCII digit. An ASCII digit can be followed by one of the selected letters or separators. The exact classes live in `_core.py`.

A word, contraction or numeric match cannot extend across those cuts. No punctuation-only or whitespace-only match can consume the alphanumeric character on the left. A whitespace end assertion cannot reach through it. Matching to the right requires no lookbehind. The test excludes apostrophes, arbitrary marks and most Unicode classes. A cut is only accepted when both characters are available.

For a replacement, the left side of the rebuilt interval includes the character immediately preceding the edit whenever it exists. The right side includes the next unchanged character. This preserves the two witness characters at each retained outer seam. Tokenization inside the region is recomputed. There is no fixed token rollback assumption. The argument depends on the pinned patterns. Revalidate it before extending supported encodings.

## State and performance

The sequence is an immutable AVL tree with text blocks as leaves. Internal nodes store character counts, token counts, heights and leaf counts. An edit locates its affected leaves by cumulative length, splits only at existing boundaries, then joins new leaves between existing subtrees. Untouched paths are shared. A batch sorts original offsets and coalesces neighboring repair regions. Stream uses a separate, smaller representation with a sealed prefix count and an open suffix.

For B blocks and R rebuilt characters, one explicit edit uses O(log B) navigation and path rebuilding plus the cost of scanning and tokenizing R. Replacing a large region can also reclaim old nodes. Count access takes O(1). Full-string sync can scan all characters. Full ID export is linear in the number of IDs and blocks. Patching avoids exporting all IDs but changing the length in a Python list may move all later items. A long unsupported run may require rebuilding the entire input. No worst-case bound on tokenizer runtime is claimed.

## Reusing a section many times

A subtree can occur at several positions. Each parent adds the character, token and block counts of its two children, even when both children reference the same object. No copy has a mutable parent pointer. Replacing a word in a repeated passage creates a new path for just that occurrence. The original passage and its other occurrences remain intact.

Concatenating snapshots with a safe cut needs two edge lookups and an AVL join. Otherwise the two edge leaves are rebuilt together. The outer edges of that pair still have the same witness characters as before. Repetition uses at most two joins per bit in the copy count. When every seam is safe, those joins require no additional tokenization. The compact representation depends on reusing indexed sections explicitly. TokenSplice does not automatically deduplicate a large string passed to `from_text`.

Token reads descend by the token totals on each branch, independent of the character offsets. A small requested interval skips entire subtrees, including runs of many identical pages. If IDs are available, only the requested part of each packed array is expanded. Count-only snapshots must tokenize the intersecting leaves again.

## Trust and testing

- Pinned checksums cover both the decompressed vocabulary data and the encoding metadata. The loader never changes the upstream registry or global cache environment. Both encoder objects may occupy process memory if your application loads TokenSplice and native tiktoken separately.
- The independent test reference uses the upstream registry, upstream configuration and upstream rank file checks with a temporary data cache. Tests cover randomized edits, ID patch application, branching, repeated inserts at either end, malformed input, corrupted resources, offline startup and command line behavior.
- The bundled data can be reproduced with `npm pack tiktoken@1.0.22 --ignore-scripts` followed by `python tools/bundle.py tiktoken-1.0.22.tgz` from an environment with tiktoken 0.14.0. The tool verifies the original SHA-256 values. The gzip container can differ by platform. The uncompressed bytes are the contract.
- Pinned encoder definitions come from [OpenAI tiktoken](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py). See the [ordinary encoding loop](https://github.com/openai/tiktoken/blob/main/src/lib.rs) and [provider token-count documentation](https://developers.openai.com/api/docs/guides/token-counting).
