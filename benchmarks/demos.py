"""Run the README examples. The agent trace is the only external input."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

from reference import reference
from traces import CACHE, fetch, turns

from tokensplice import Budget, Edit, Prompt, Stream, count

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "verification" / "demos.json"
ENCODING = "o200k_base"


def check(condition, name):
    if not condition:
        raise RuntimeError(f"Mismatch in {name}")


def verify(snapshot, text):
    expected = reference(snapshot.encoding).encode_ordinary(text)
    check(snapshot.text == text and snapshot.count == len(expected), "text or count")
    check(snapshot.ids() == expected, "token IDs")
    return expected


def agent():
    """Replay one published SWE-agent history without printing the transcript."""
    if not (CACHE / "0.json").is_file():
        raise SystemExit(
            "To download the public trace, run python benchmarks/demos.py agent --fetch"
        )
    problem, parts = turns(0)
    metadata = json.loads((ROOT / "verification/metadata.json").read_text(encoding="utf-8"))
    entry = next(row for row in metadata["traces"] if row["offset"] == 0)
    digest = sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()
    check(digest == entry["sha256"] and problem == entry["problem"], "trace identity")
    check(len(parts) == entry["turns"], "trace length")
    prompt, stream, text = Prompt.from_text(), Stream.start(), ""
    ref = reference(ENCODING)
    print(f"{problem}   /   {len(parts)} turns   /   {ENCODING}")
    print(f"{'Turn':>4}  {'Characters':>12}  {'Tokens':>10}  {'Re-encoded chars':>18}")
    for turn, part in enumerate(parts, 1):
        text += part
        prompt = prompt.append(part)
        stream = stream.append(part)
        full = ref.encode_ordinary(text)
        check(prompt.text == text and prompt.ids() == full, f"IDs at turn {turn}")
        check(stream.count == prompt.count == len(full), f"count at turn {turn}")
        print(f"{turn:4}  {len(text):12,}  {prompt.count:10,}  {prompt.reencoded_chars:18,}")
    print(f"PASS  All {len(parts)} counts and ID lists match tiktoken")


def stream():
    """Capture JSON Lines from the installed CLI, then check each prefix."""
    text = "hello world!"
    args = ["-m", "tokensplice", "stream", "--chunk-size", "3"]
    result = subprocess.run(
        [sys.executable, *args], input=text.encode(), capture_output=True, check=True
    )
    ref = reference(ENCODING)
    lines = result.stdout.decode().splitlines()
    expected = [
        {"chars": end, "count": len(ref.encode_ordinary(text[:end]))}
        for end in range(3, len(text) + 1, 3)
    ]
    check([json.loads(line) for line in lines] == expected, "CLI prefixes")
    print(f'Input "{text}"   /   3 per read')
    for line in lines:
        print(line)
    print(f"PASS  All {len(lines)} prefixes match")


def joins():
    """Compare a token merge with a boundary where both sides are reusable."""
    for a, b in [("hel", "lo"), ("end", " next")]:
        left, right = Prompt.from_text(a), Prompt.from_text(b)
        joined = left.concat(right)
        verify(joined, a + b)
        print(f'"{a}" + "{b}"  ->  "{joined.text}"')
        print(f"  Tokens   {left.count} + {right.count}  ->  {joined.count}")
        print(f"  Re-encoded   {joined.reencoded_chars} characters")
    print("PASS  Both joins match a full encode")


def patch():
    """Apply a local ID patch to a list already held by the caller."""
    old = Prompt.from_text("Ship on Friday.")
    ids = old.ids()
    print(old.text)
    print(f"IDs    {ids}")
    new, delta = old.replace_with_patch(8, 14, "Monday morning")
    print(f"Patch  [{delta.start}:{delta.stop}] = {list(delta.ids)}")
    delta.apply_to(ids)
    print(new.text)
    print(f"IDs    {ids}")
    check(ids == verify(new, "Ship on Monday morning."), "patched buffer")
    print("PASS  Patched IDs match a full encode")


def batch():
    """Rename a local variable in an in-memory copy of the actual AVL code."""
    source = (ROOT / "src/tokensplice/_tree.py").read_text(encoding="utf-8")
    snapshot = Prompt.from_text(source, block_size=128)
    edits = [Edit(*m.span(), "pivot") for m in re.finditer(r"\bborder\b", source)]
    check(len(edits) > 1, "rename fixture")
    revised = snapshot.replace_many(edits)
    expected = re.sub(r"\bborder\b", "pivot", source)
    print("src/tokensplice/_tree.py")
    print(f"Rename  border -> pivot  ({len(edits)} edits)")
    print(f"Original      {len(source):>6,} chars")
    print(f"Updated       {len(revised):>6,} chars")
    print(f"Re-encoded    {revised.reencoded_chars:>6,} chars")
    check(snapshot.text == source, "unchanged version")
    ids = verify(revised, expected)
    print(f"PASS  All {len(ids):,} IDs match")


def sync():
    """Supply a complete new document without identifying the edit offsets."""
    original = (ROOT / "docs/design.md").read_text(encoding="utf-8")
    updated = original.replace("immutable AVL", "persistent AVL", 1)
    check(updated != original, "sync fixture")
    prompt = Prompt.from_text(original, block_size=128)
    synced = prompt.sync(updated)
    print("docs/design.md   /   Prompt.sync")
    print("- immutable AVL")
    print("+ persistent AVL")
    print(f"Input         {len(updated):>6,} chars")
    print(f"Re-encoded    {synced.reencoded_chars:>6,} chars")
    ids = verify(synced, updated)
    print(f"PASS  All {len(ids):,} IDs match")


def budget():
    """Try three independent additions to the same prompt."""
    prefix = "Answer using the attached guide."
    base = Stream.start(max_pending_chars=64).append(prefix)
    limit = 1_024
    budget = Budget(limit)
    ref = reference(ENCODING)
    print(f"Prompt budget   {limit:,} tokens")
    print(f"{'Guide':<16} {'Tokens':>6}  {'Remaining':>9}")
    for path in ["docs/api.md", "docs/design.md", "CONTRIBUTING.md"]:
        addition = "\n" + (ROOT / path).read_text(encoding="utf-8")
        candidate = budget.check(base.count_with(addition))
        check(candidate.input_tokens == len(ref.encode_ordinary(prefix + addition)), path)
        print(f"{Path(path).name:<16} {candidate.input_tokens:6,}  {candidate.remaining:>+9,}")
    check(base.count == len(ref.encode_ordinary(prefix)), "base prompt")
    print(f"PASS  Original still has {base.count} tokens")


def languages():
    """Compare the same UTF-8 phrases across both supported vocabularies."""
    encodings = ("cl100k_base", "o200k_base")
    refs = [reference(enc) for enc in encodings]
    print("Text               cl100k    o200k")
    for text in ("Hello, world", "Olá, mundo", "नमस्ते दुनिया", "你好，世界"):
        counts = [count(text, encoding=enc) for enc in encodings]
        check(counts == [len(ref.encode_ordinary(text)) for ref in refs], text)
        print(f"{text:<18} {counts[0]:>5} {counts[1]:>8}")
    print("PASS  All 8 counts match tiktoken")


def window():
    """Read a tiny token window near the end of a shared snapshot."""
    copies = 1_500_000_000_000
    section = Prompt.from_text(" sample", max_chars=11_000_000_000_000)
    prompt = section.repeat(copies)
    end = len(prompt)
    updated = prompt.replace(end - 6, end, "result")
    last = updated.id_slice(updated.count - 3, updated.count)
    print(f"{len(prompt):,} shared characters")
    print(f"Edit at {end - 6:,}")
    print(f"Before   {prompt.slice(end - 14, end)}")
    print(f"After    {updated.slice(end - 14, end)}")
    print(f"Last IDs  {last}")
    ref = reference(ENCODING)
    check(last == ref.encode_ordinary(" sample sample result"), "final ID range")
    check(updated.slice(end - 14, end) == " sample result", "final text")
    check(prompt.slice(end - 14, end) == " sample sample", "previous snapshot")
    print("PASS  Last 3 IDs match tiktoken")


DEMOS = {
    fn.__name__: fn for fn in (agent, stream, joins, patch, batch, budget, sync, languages, window)
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=[*DEMOS, "check"])
    parser.add_argument(
        "--fetch", action="store_true", help="download public agent trace if absent"
    )
    args = parser.parse_args()
    if args.fetch:
        if args.demo not in ("agent", "check"):
            parser.error("--fetch is only used with agent or check")
        CACHE.mkdir(exist_ok=True)
        if not (CACHE / "0.json").is_file():
            with redirect_stdout(io.StringIO()):
                fetch(0)
    if args.demo == "check":
        report = json.loads(RECORD.read_text(encoding="utf-8"))
        check(list(report["output"]) == list(DEMOS), "gallery inventory")
        for name, demo in DEMOS.items():
            if name == "agent" and not (CACHE / "0.json").is_file():
                print("SKIP  agent requires a cached trace or --fetch")
                continue
            with redirect_stdout(io.StringIO()) as capture:
                demo()
            check(capture.getvalue().splitlines() == report["output"][name], name)
            print(f"PASS  {name}")
    else:
        DEMOS[args.demo]()


if __name__ == "__main__":
    main()
