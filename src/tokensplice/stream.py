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

    @classmethod
    def start(cls, *, encoding: str = DEFAULT_ENCODING, max_chars: int = DEFAULT_LIMIT) -> Stream:
        """Start an empty stream. The limit applies to the entire stream."""
        validate_limit(max_chars)
        return cls(get_encoder(encoding), "", 0, 0, max_chars, 0)

    @property
    def encoding(self) -> str:
        return self._enc.name

    @property
    def pending_chars(self) -> int:
        return len(self._tail)

    def __len__(self) -> int:
        return self._length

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
        width = 40
        while True:
            match = CUT.search(s, max(0, len(s) - width))
            if match or width >= len(s):
                break
            width *= 2
        sealed = self._sealed
        if match:
            sealed += len(self._enc.encode_ordinary(s[: match.end()]))
            s = s[match.end() :]
        return Stream(
            self._enc, s, sealed, size, self.max_chars, sealed + len(self._enc.encode_ordinary(s))
        )
