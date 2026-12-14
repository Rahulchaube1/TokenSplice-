"""Editable ordinary-text snapshots, plus local token patches."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import tiktoken

from ._core import (
    CUT,
    DEFAULT_ENCODING,
    DEFAULT_LIMIT,
    _buffer,
    check_size,
    get_encoder,
    ordinary_count,
    validate,
    validate_limit,
    validate_range,
)
from ._tree import Branch, Leaf, Tree, build, join, leaves, locate, read, split


@dataclass(frozen=True, slots=True)
class Edit:
    """Replace [start, stop) in the original text. Offsets count Python characters."""

    start: int
    stop: int
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class TokenPatch:
    """One ID slice replacement relative to the exact snapshot used to create it."""

    start: int
    stop: int
    ids: tuple[int, ...] = field(repr=False)
    old_count: int

    def __post_init__(self) -> None:
        validate_range(self.start, self.stop, self.old_count)

    @property
    def delta(self) -> int:
        """Signed change in the total number of tokens."""
        return len(self.ids) - (self.stop - self.start)

    def apply_to(self, target: list[int]) -> None:
        """Update a caller-owned list in place. Length cannot authenticate a revision."""
        if len(target) != self.old_count:
            raise ValueError("wrong source length for this patch")
        target[self.start : self.stop] = self.ids


def _packed_ids(tree: Tree) -> list[int]:
    result = array("I")
    for block in leaves(tree):
        assert block.packed is not None
        result.frombytes(block.packed)
    return result.tolist()


def _trim(old: Tree, new: Tree, offset: int, old_count: int) -> TokenPatch:
    """Drop identical leading/trailing IDs from the two rebuilt regions."""

    # A huge deletion can cover many shared subtrees. Read at most as many
    # IDs from either edge as there are in the newly encoded region.
    def edge(reverse: bool) -> Iterator[int]:
        for block in leaves(old, reverse=reverse):
            assert block.packed is not None
            view = memoryview(block.packed).cast("I")
            yield from reversed(view) if reverse else view

    after = _packed_ids(new)
    previous = old.count if old else 0
    common = min(previous, len(after))
    i = j = 0
    leading = edge(False)
    while i < common and next(leading) == after[i]:
        i += 1
    trailing = edge(True)
    while j < common - i and next(trailing) == after[-j - 1]:
        j += 1
    return TokenPatch(
        offset + i, offset + previous - j, tuple(after[i : len(after) - j]), old_count
    )


@dataclass(frozen=True, slots=True, eq=False)
class Prompt:
    """Immutable editable text. Construct with from_text and keep the returned updates."""

    _enc: tiktoken.Encoding = field(repr=False)
    _root: Tree = field(repr=False)
    block_size: int
    keep_ids: bool
    max_chars: int
    reencoded_chars: int

    @classmethod
    def from_text(
        cls,
        text: str = "",
        *,
        encoding: str = DEFAULT_ENCODING,
        block_size: int = 512,
        keep_ids: bool = True,
        max_chars: int = DEFAULT_LIMIT,
    ) -> Prompt:
        """Index initial text. A block ends at the first safe cut after its target size."""
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if type(keep_ids) is not bool:
            raise TypeError("keep_ids must be a bool")
        validate_limit(max_chars)
        validate(text)
        check_size(len(text), max_chars)
        p = cls(get_encoder(encoding), None, block_size, keep_ids, max_chars, 0)
        return p._snapshot(p._encode(text), len(text))

    def _encode(self, text: str) -> Tree:
        blocks = []
        start = 0
        while start < len(text):
            pos = start + self.block_size - 1
            match = CUT.search(text, pos) if pos < len(text) else None
            stop = match.end() if match else len(text)
            chunk = text[start:stop]
            if self.keep_ids:
                if len(chunk) >= 256:
                    packed = _buffer(self._enc, chunk).tobytes()
                else:
                    packed = array("I", self._enc.encode_ordinary(chunk)).tobytes()
                blocks.append(Leaf(chunk, len(packed) // 4, packed))
            else:
                blocks.append(Leaf(chunk, ordinary_count(self._enc, chunk), None))
            start = stop
        return build(blocks)

    def _snapshot(self, root: Tree, work: int) -> Prompt:
        return Prompt(self._enc, root, self.block_size, self.keep_ids, self.max_chars, work)

    @property
    def encoding(self) -> str:
        return self._enc.name

    @property
    def count(self) -> int:
        """Current token count in constant time."""
        return self._root.count if self._root else 0

    @property
    def block_count(self) -> int:
        return self._root.blocks if self._root else 0

    def __len__(self) -> int:
        """Number of characters. For tokens use .count."""
        return self._root.chars if self._root else 0

    @property
    def text(self) -> str:
        """Reconstruct the entire text."""
        return "".join(b.text for b in leaves(self._root))

    def slice(self, start: int, stop: int) -> str:
        """Read a half-open character range without joining the whole document."""
        validate_range(start, stop, len(self))
        return "".join(read(self._root, start, stop))

    def boundaries(self) -> Iterator[int]:
        """Yield block end positions in characters, including the final nonempty block."""
        n = 0
        for block in leaves(self._root):
            n += block.chars
            yield n

    def ids(self) -> list[int]:
        """Return a fresh ID list. Count-only snapshots re-encode on export."""
        if not self.keep_ids:
            return self._enc.encode_ordinary(self.text)
        return _packed_ids(self._root)

    def id_slice(self, start: int, stop: int) -> list[int]:
        """Read a token interval. Count-only snapshots encode just the touched blocks."""
        validate_range(start, stop, self.count)
        result: list[int] = []

        def visit(root: Tree, lo: int, hi: int) -> None:
            if lo == hi or root is None:
                return
            if isinstance(root, Branch):
                border = root.left.count
                if lo < border:
                    visit(root.left, lo, min(hi, border))
                if hi > border:
                    visit(root.right, max(0, lo - border), hi - border)
            elif root.packed is None:
                result.extend(self._enc.encode_ordinary(root.text)[lo:hi])
            else:
                result.extend(memoryview(root.packed).cast("I")[lo:hi])

        visit(self._root, start, stop)
        return result

    def concat(self, other: Prompt) -> Prompt:
        """Join two snapshots, preserving the left limit and block size target."""
        if not isinstance(other, Prompt):
            raise TypeError("concat expects a Prompt")
        if self.encoding != other.encoding or self.keep_ids != other.keep_ids:
            raise ValueError("encoding and keep_ids must match")
        check_size(len(self) + len(other), min(self.max_chars, sys.maxsize))
        a, b = self._root, other._root
        if a is None or b is None:
            return self._snapshot(join(a, b), 0)

        # Earlier cuts retain both witnesses. Only the new seam needs proof.
        pos, last = locate(a, a.chars - 1)
        _, first = locate(b, 0)
        if CUT.match(last.text[-1] + first.text[0]):
            return self._snapshot(join(a, b), 0)
        left, _ = split(a, pos)
        _, right = split(b, first.chars)
        seam = last.text + first.text
        return self._snapshot(join(join(left, self._encode(seam)), right), len(seam))

    def repeat(self, copies: int) -> Prompt:
        """Concatenate copies by doubling. Only safe seams guarantee compact sharing."""
        if type(copies) is not int or copies < 0:
            raise ValueError("copies must be a nonnegative integer")
        check_size(len(self) * copies, min(self.max_chars, sys.maxsize))
        result = self._snapshot(None, 0)
        if not self._root:
            return result
        unit = self
        work = 0
        while copies:
            if copies & 1:
                result = result.concat(unit)
                work += result.reencoded_chars
            copies >>= 1
            if copies:
                unit = unit.concat(unit)
                work += unit.reencoded_chars
        return self._snapshot(result._root, work)

    def _region(self, start: int, stop: int) -> tuple[int, int]:
        # Retain both witness characters of each cut outside the region.
        # An edit exactly at a boundary therefore includes both neighbors.
        if not self._root:
            return 0, 0
        left = locate(self._root, start - 1)[0] if start else 0
        if stop == len(self):
            return left, stop
        pos, block = locate(self._root, stop)
        return left, pos + block.chars

    def _change(
        self, start: int, stop: int, text: str, patch: bool
    ) -> tuple[Prompt, TokenPatch | None]:
        validate_range(start, stop, len(self))
        validate(text)
        check_size(len(self) - (stop - start) + len(text), self.max_chars)
        if stop - start == len(text) and (not text or self.slice(start, stop) == text):
            return self._snapshot(self._root, 0), TokenPatch(
                0, 0, (), self.count
            ) if patch else None
        lo, hi = self._region(start, stop)
        region = self.slice(lo, start) + text + self.slice(stop, hi)
        left, rest = split(self._root, lo)
        old, right = split(rest, hi - lo)
        new = self._encode(region)
        result = self._snapshot(join(join(left, new), right), len(region))
        delta = _trim(old, new, left.count if left else 0, self.count) if patch else None
        return result, delta

    def replace(self, start: int, stop: int, text: str) -> Prompt:
        """Replace [start, stop). Use equal offsets for insertion or empty text for deletion."""
        return self._change(start, stop, text, False)[0]

    def append(self, text: str) -> Prompt:
        """Return a snapshot with text appended."""
        return self.replace(len(self), len(self), text)

    def replace_with_patch(self, start: int, stop: int, text: str) -> tuple[Prompt, TokenPatch]:
        """Return a new snapshot and an ID patch for the previous snapshot's IDs."""
        if not self.keep_ids:
            raise ValueError("patches require keep_ids=True")
        result, patch = self._change(start, stop, text, True)
        assert patch is not None
        return result, patch

    def replace_many(self, edits: Iterable[Edit]) -> Prompt:
        """Apply disjoint edits atomically using offsets from this original snapshot.

        Starts must be unique. Input order is irrelevant. Overlapping repair
        regions are coalesced, so each affected block is encoded at most once.
        """
        items = list(edits)
        for item in items:
            if not isinstance(item, Edit):
                raise TypeError("replace_many expects Edit objects")
            validate_range(item.start, item.stop, len(self))
            validate(item.text)
        items.sort(key=lambda e: e.start)
        for prev, nxt in zip(items, items[1:], strict=False):
            if nxt.start < prev.stop or nxt.start == prev.start:
                raise ValueError("edits overlap or share a start offset")
        check_size(len(self) + sum(len(e.text) + e.start - e.stop for e in items), self.max_chars)
        groups: list[tuple[int, int, list[Edit]]] = []
        for item in items:
            lo, hi = self._region(item.start, item.stop)
            if groups and lo <= groups[-1][1]:
                begin, end, batch = groups[-1]
                batch.append(item)
                groups[-1] = (begin, max(end, hi), batch)
            else:
                groups.append((lo, hi, [item]))
        root = self._root
        work = 0
        # Right-to-left splicing keeps earlier offsets valid. Slice source
        # text exclusively from the initial snapshot.
        for lo, hi, batch in reversed(groups):
            pieces: list[str] = []
            pos = lo
            for item in batch:
                pieces.extend((self.slice(pos, item.start), item.text))
                pos = item.stop
            pieces.append(self.slice(pos, hi))
            region = "".join(pieces)
            left, rest = split(root, lo)
            _, right = split(rest, hi - lo)
            root = join(join(left, self._encode(region)), right)
            work += len(region)
        return self._snapshot(root, work)

    def sync(self, text: str) -> Prompt:
        """Reconcile an authoritative full string using exact outer-block comparisons."""
        if not isinstance(text, str):
            raise TypeError("expected a string")
        check_size(len(text), self.max_chars)
        start = 0
        for block in leaves(self._root):
            if not text.startswith(block.text, start):
                break
            start += block.chars
        if start == len(self) == len(text):
            return self._snapshot(self._root, 0)
        stop = len(self)
        shift = len(text) - stop
        for block in leaves(self._root, reverse=True):
            pos = stop - block.chars
            if min(pos, pos + shift) < start or not text.startswith(block.text, pos + shift):
                break
            stop = pos
        return self.replace(start, stop, text[start : stop + shift])

    def verify(self) -> bool:
        """Re-encode all text and verify the count and any stored IDs."""
        full = self._enc.encode_ordinary(self.text)
        return len(full) == self.count and (not self.keep_ids or self.ids() == full)
