"""Incremental counters for append-only streams."""

from __future__ import annotations

from dataclasses import dataclass, field

import tiktoken

from ._core import (
    CUT,
    DEFAULT_ENCODING,
    DEFAULT_LIMIT,
    check_size,
    get_encoder,
    ordinary_count,
    validate,
    validate_limit,
)


@dataclass(frozen=True, slots=True, eq=False)
class Stream:
    """Immutable count snapshot. Only the suffix after a safe cut is retained."""

    _enc: tiktoken.Encoding = field(repr=False)
    _tail: str = field(repr=False)
    _sealed: int
    _length: int
    max_chars: int
    count: int
    max_pending_chars: int | None = None

    @classmethod
    def start(
        cls,
        *,
        encoding: str = DEFAULT_ENCODING,
        max_chars: int = DEFAULT_LIMIT,
        max_pending_chars: int | None = None,
    ) -> Stream:
        """Start an empty stream. The limit applies to the entire stream."""
        validate_limit(max_chars)
        if max_pending_chars is not None and (
            type(max_pending_chars) is not int or max_pending_chars < 0
        ):
            raise ValueError("max_pending_chars must be a nonnegative integer")
        return cls(get_encoder(encoding), "", 0, 0, max_chars, 0, max_pending_chars)

    @property
    def encoding(self) -> str:
        return self._enc.name

    @property
    def pending_chars(self) -> int:
        return len(self._tail)

    def __len__(self) -> int:
        return self._length

    def count_with(self, suffix: str) -> int:
        """Count a candidate without retaining it or revisiting the sealed prefix."""
        validate(suffix)
        check_size(len(self) + len(suffix), self.max_chars)
        if not suffix:
            return self.count
        return self._sealed + ordinary_count(self._enc, self._tail + suffix)

    def append(self, text: str) -> Stream:
        """Return the count so far, recomputing only the open tail plus new text."""
        validate(text)
        if not text:
            return self
        size = len(self) + len(text)
        check_size(size, self.max_chars)
        s = self._tail + text
        # Seek a cut near the right edge. Bound the search to windows that
        # might contain newly visible cuts or the previous short suffix.
        # A permissible cut can start one character before the tail limit.
        window = len(s)
        if self.max_pending_chars is not None:
            window = min(window, self.max_pending_chars + 1)
        width = min(40, window)
        while True:
            match = CUT.search(s, len(s) - width)
            if match or width == window:
                break
            width = min(width * 2, window)
        cut = match.end() if match else 0
        if self.max_pending_chars is not None and len(s) - cut > self.max_pending_chars:
            raise ValueError("stream exceeds max_pending_chars")
        sealed = self._sealed
        if cut:
            sealed += ordinary_count(self._enc, s[:cut])
            s = s[cut:]
        return Stream(
            self._enc,
            s,
            sealed,
            size,
            self.max_chars,
            sealed + ordinary_count(self._enc, s),
            self.max_pending_chars,
        )
