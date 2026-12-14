"""Build and audit one large, highly repetitive prompt. The default run is small."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
from array import array
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from reference import reference

from tokensplice import Prompt
from tokensplice._tree import leaves, split

ENCODING = "o200k_base"
PAGE = 65_536
BEFORE = "Summarize"
AFTER = "Extract action items from"
# All fields other than the edited verb have fixed widths.
FULL = (100_001, 1_024, 1_536)
SMALL = (5, 3, 4)


def header(index, edited=False):
    verb = AFTER if edited else BEFORE
    return f"\nReport {index:06d} | {verb} the following log"


def page(index):
    rows = []
    for line in range(512):
        row = (
            f" Region {index:04d} reading {line:03d} | "
            f"Reservoir level {(index * 17 + line) % 100:02d} percent. "
            f"Review the daily water balance and compare it with station {line % 37:02d}."
        )
        rows.append(row.ljust(127, ".") + "x")
    return "".join(rows)


def require(condition, where):
    if not condition:
        raise RuntimeError(f"verification failed at {where}")


def pack(ids):
    return array("I", ids).tobytes()


def log(message):
    print(message, file=sys.stderr, flush=True)


def prepare(variants, copies, limit, enc):
    """Encode one page per variant. Prepare independent, non-aliased reference buffers."""
    sections, expected = [], []
    for i in range(variants):
        unit = Prompt.from_text(page(i), block_size=PAGE, max_chars=limit)
        block = unit.repeat(copies)
        require(block.reencoded_chars == 0 and len(unit) == PAGE, i)
        sections.append(block)
        text = page(i)
        ids = enc.encode_ordinary(text)
        require(enc.encode_ordinary(text + text) == ids + ids, i)
        expected.append((text, pack(ids), len(ids)))
    return sections, expected


def assemble(records, sections, expected, copies, limit, enc):
    original = Prompt.from_text(max_chars=limit)
    token_count = 0
    offsets = []
    fingerprint = sha256()
    for i in range(records):
        j = i % len(sections)
        line = header(i)
        prefix = Prompt.from_text(line)
        original = original.concat(prefix)
        require(original.reencoded_chars == 0, i)
        original = original.concat(sections[j])
        require(original.reencoded_chars == 0, i)
        offsets.append(token_count)
        ids = enc.encode_ordinary(line)
        # Verify both kinds of header seam with the upstream tokenizer.
        require(
            enc.encode_ordinary("x" + line + " Region")
            == enc.encode_ordinary("x") + ids + enc.encode_ordinary(" Region"),
            i,
        )
        token_count += len(ids) + copies * expected[j][2]
        fingerprint.update(line.encode("ascii"))
    require(original.count == token_count, "original count")
    return original, offsets, fingerprint.hexdigest()


def edit(original, target, stride, offset, enc):
    pos = target * stride
    old, new = header(target), header(target, True)
    start = pos + old.index(BEFORE)
    t = perf_counter()
    revised, patch = original.replace_with_patch(start, start + len(BEFORE), AFTER)
    elapsed = perf_counter() - t
    before, after = map(enc.encode_ordinary, (old, new))
    require(
        enc.encode_ordinary("x" + new + " Region")
        == enc.encode_ordinary("x") + after + enc.encode_ordinary(" Region"),
        "updated seams",
    )
    require(original.slice(pos, pos + len(old)) == old, "immutable source")
    require(revised.slice(pos, pos + len(new)) == new, "edited text")
    require(original.id_slice(offset, offset + len(before)) == before, "old IDs")
    require(revised.id_slice(offset, offset + len(after)) == after, "new IDs")
    lo, hi = patch.start - offset, patch.stop - offset
    require(0 <= lo <= hi <= len(before), "absolute token offsets")
    require(before[:lo] + list(patch.ids) + before[hi:] == after, "patch contents")
    require(patch.old_count == original.count, "source length")
    require(original.count + patch.delta == revised.count, "patch delta")
    return revised, {
        "record_zero_based": target,
        "character_start": start,
        "before": BEFORE,
        "after": AFTER,
        "reencoded_chars": revised.reencoded_chars,
        "patch_start": patch.start,
        "removed_ids": hi - lo,
        "inserted_ids": list(patch.ids),
        "seconds_single_edit_including_patch": elapsed,
    }


def set_context(prompt, expected, copies, middle, stride, enc):
    global CONTEXT
    CONTEXT = prompt, expected, copies, middle, stride, enc


def audit(span):
    """Compare each occurrence in a disjoint range, including all repeated pages."""
    prompt, expected, copies, middle, stride, enc = CONTEXT
    begin, end = span

    def position(i):
        return i * stride + (len(AFTER) - len(BEFORE) if i > middle else 0)

    _, tail = split(prompt._root, position(begin))
    root, _ = split(tail, position(end) - position(begin))
    blocks = leaves(root)
    chars = tokens = visited = 0
    for i in range(begin, end):
        line = header(i, i == middle)
        label = next(blocks, None)
        ids = enc.encode_ordinary(line)
        if label is None or label.text != line or label.packed != pack(ids):
            raise RuntimeError(f"header mismatch at record {i}")
        chars += len(line)
        tokens += len(ids)
        visited += 1
        text, packed, count = expected[i % len(expected)]
        for k in range(copies):
            block = next(blocks, None)
            # No identity shortcuts, hashing, or memoization of successful comparisons.
            if (
                block is None
                or block.text is text
                or block.packed is packed
                or block.text != text
                or block.packed != packed
                or block.count != count
            ):
                raise RuntimeError(f"page mismatch at record {i}, copy {k}")
            chars += len(block.text)
            tokens += block.count
            visited += 1
    require(next(blocks, None) is None, span)
    require(chars == position(end) - position(begin), span)
    return chars, tokens, visited


def verify(context, records, workers):
    step = max(1, (records + workers * 8 - 1) // (workers * 8))
    spans = [(i, min(records, i + step)) for i in range(0, records, step)]

    def collect(results):
        chars = tokens = visited = 0
        for a, b, c in results:
            chars += a
            tokens += b
            visited += c
            log(f"Compared {chars:,} characters and {tokens:,} token IDs")
        return chars, tokens, visited

    if workers == 1:
        set_context(*context)
        return collect(map(audit, spans))
    # On Linux, read-only snapshots can be shared across workers via fork.
    with mp.get_context("fork").Pool(workers, set_context, context) as pool:
        return collect(pool.imap_unordered(audit, spans))


def run(config, workers):
    records, variants, copies = config
    stride = len(header(0)) + PAGE * copies
    limit = stride * records + len(AFTER) - len(BEFORE)
    started = perf_counter()
    enc = reference(ENCODING)
    sections, expected = prepare(variants, copies, limit, enc)
    prepared = perf_counter()
    log(f"Prepared {variants:,} distinct pages and references")
    original, offsets, digest = assemble(records, sections, expected, copies, limit, enc)
    built = perf_counter()
    require(len(original) == stride * records, "original length")
    log(f"Built one prompt with {len(original):,} characters and {original.count:,} tokens")
    mid = records // 2
    revised, details = edit(original, mid, stride, offsets[mid], enc)
    require(len(revised) == limit, "edited length")
    log(f"Edit and patch validated: {details}")
    start_scan = perf_counter()
    actual = verify((revised, expected, copies, mid, stride, enc), records, workers)
    finished = perf_counter()
    require(actual == (len(revised), revised.count, revised.block_count), "audit totals")
    require(actual[2] == records * (1 + copies), "blocks")
    if config == SMALL:
        # The compact fixture fits a single upstream call. Cross-check the
        # entire oracle as well as the tree on this path, including every seam.
        flat = "".join(header(i, i == mid) + page(i % variants) * copies for i in range(records))
        require(flat == revised.text, "flat text")
        require(enc.encode_ordinary(flat) == revised.ids(), "flat IDs")
        log("Small fixture also matched a single full encode")
    return {
        "kind": "shared synthetic ASCII prompt, full occurrence comparison after edit",
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "tokensplice": version("tokensplice"),
        "tiktoken": version("tiktoken"),
        "encoding": ENCODING,
        "workers": workers,
        "records": records,
        "distinct_pages": variants,
        "chars_per_page": PAGE,
        "page_copies_per_record": copies,
        "original_headers_sha256": digest,
        "distinct_pages_in_order_sha256": sha256(
            b"".join(text.encode("ascii") for text, _, _ in expected)
        ).hexdigest(),
        "original_chars": len(original),
        "original_tokens": original.count,
        "original_chars_encoded_by_tokensplice": variants * PAGE + records * len(header(0)),
        "edit": details,
        "edited_chars_compared": actual[0],
        "edited_ids_compared": actual[1],
        "blocks_visited": actual[2],
        "mismatches": 0,
        "seconds_pages_and_reference": prepared - started,
        "seconds_assembly_and_reference": built - prepared,
        "seconds_full_comparison": finished - start_scan,
        "seconds_total": finished - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="traverse over 10 trillion characters")
    parser.add_argument("--workers", type=int, default=1, help="Linux only for parallel audit")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or (args.workers > 1 and sys.platform != "linux"):
        parser.error("use 1 worker or, on Linux, 1 to 16 workers")
    result = run(FULL if args.full else SMALL, args.workers)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
