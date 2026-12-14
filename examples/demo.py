"""Replay a small instruction edit in the middle of a large prompt, entirely offline."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from tokensplice import Prompt


@dataclass(frozen=True)
class Result:
    before: str
    after: str
    chars: int
    tokens: int
    encoded: int
    removed: int
    added: int


def replay() -> Iterator[Result]:
    """Keep a live token buffer in sync while editing a 1.5M-character fixture."""
    context = "A new version of the package is ready for review.\n"
    prefix = (context * 16_000)[:749_999] + "\n"
    action = "Summarize"
    instruction = " the release notes.\n"
    suffix = (context * 16_000)[: 750_000 - len(action) - len(instruction)]
    snapshot = Prompt.from_text(prefix + action + instruction + suffix)
    buffer = snapshot.ids()
    start = len(prefix)
    for replacement in ("Translate", "Explain", "Summarize"):
        snapshot, patch = snapshot.replace_with_patch(start, start + len(action), replacement)
        patch.apply_to(buffer)
        expected = prefix + replacement + instruction + suffix
        if snapshot.text != expected or not snapshot.verify() or buffer != snapshot.ids():
            raise RuntimeError("The edited text or ID buffer failed verification")
        yield Result(
            action,
            replacement,
            len(snapshot),
            snapshot.count,
            snapshot.reencoded_chars,
            patch.stop - patch.start,
            len(patch.ids),
        )
        action = replacement


if __name__ == "__main__":
    for row in replay():
        print(f"{row.before} -> {row.after} the release notes.")
        print(f"  Re-encoded {row.encoded:,} of {row.chars:,} characters")
        print(f"  Patch removed {row.removed} IDs and added {row.added}")
        print(f"  All {row.tokens:,} IDs match a full encode.\n")
