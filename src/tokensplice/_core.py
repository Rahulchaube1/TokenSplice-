"""Load a verified encoding locally without mutating tiktoken's global registry."""

from __future__ import annotations

import base64
import gzip
import json
import re
import zlib
from collections.abc import Collection
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from threading import Lock

import tiktoken

DEFAULT_LIMIT = 2_000_000
DEFAULT_ENCODING = "o200k_base"
# The data digest pins OpenAI's decompressed .tiktoken file. The metadata
# digest pins the reviewed regex and special-token IDs as a single unit.
_DIGESTS = {
    "cl100k_base": (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        "d6332f66e429cea32c3900b82404c0b8d054f8bf435e5811a915421e9b8497de",
    ),
    "o200k_base": (
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        "ae14ad295a0ab48781fd94d1cd86b17e8d28ad6e62c3040f75903bda7ac439b8",
    ),
}
ENCODINGS = tuple(_DIGESTS)
_LOAD_LOCK = Lock()
_SURROGATE = re.compile("[\ud800-\udfff]")

# Only established letters. Do not extend this to arbitrary Unicode categories
# without checking both pre-tokenizers. In particular, marks and apostrophes
# can change how a preceding word or contraction is matched.
_LETTER = "A-Za-z\u0410-\u044f\u0915-\u0939\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fa5\uac00-\ud7a3"
_BREAK = r"[ \r\n\t.,!?;:/_(){}<>\[\]=+\-]"
CUT = re.compile(rf"[{_LETTER}0-9](?={_BREAK})|[{_LETTER}](?=[0-9])|[0-9](?=[{_LETTER}])")


class EncodingError(RuntimeError):
    """The local encoding resources or the installed backend cannot be trusted."""


def validate_limit(limit: int) -> None:
    if type(limit) is not int or limit < 0:
        raise ValueError("max_chars must be a nonnegative integer")


def check_size(size: int, limit: int) -> None:
    if size > limit:
        raise ValueError(f"prompt exceeds max_chars={limit}")


def validate(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("expected a string")
    if not text.isascii() and _SURROGATE.search(text):
        raise ValueError("surrogates are unsupported, use Unicode scalar values")


def validate_range(start: int, stop: int, length: int) -> None:
    if type(start) is not int or type(stop) is not int:
        raise TypeError("offsets must be integers")
    if not 0 <= start <= stop <= length:
        raise IndexError(f"expected 0 <= start <= stop <= {length}")


def _read(name: str, suffix: str, digest: str) -> bytes:
    try:
        data = files("tokensplice").joinpath("data").joinpath(name + suffix).read_bytes()
        if suffix == ".gz":
            data = gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as exc:
        raise EncodingError(f"cannot load {name}{suffix}, reinstall TokenSplice") from exc
    if sha256(data).hexdigest() != digest:
        raise EncodingError(f"invalid checksum for {name}{suffix}, reinstall TokenSplice")
    return data


@lru_cache(maxsize=2)
def _load(name: str) -> tiktoken.Encoding:
    data_hash, config_hash = _DIGESTS[name]
    spec = json.loads(_read(name, ".json", config_hash))
    data = _read(name, ".gz", data_hash)
    ranks = {}
    for line in data.splitlines():
        piece, rank = line.split()
        ranks[base64.b64decode(piece)] = int(rank)
    return tiktoken.Encoding(
        name=name, pat_str=spec["pattern"], mergeable_ranks=ranks, special_tokens=spec["special"]
    )


def get_encoder(name: str) -> tiktoken.Encoding:
    if not isinstance(name, str) or name not in _DIGESTS:
        raise ValueError(f"supported encodings are {', '.join(ENCODINGS)}")
    if tiktoken.__version__ != "0.14.0":
        raise EncodingError("unreviewed tiktoken version, install tiktoken==0.14.0")
    # lru_cache alone may run a concurrent cold miss more than once.
    with _LOAD_LOCK:
        return _load(name)


def _buffer(enc: tiktoken.Encoding, text: str) -> memoryview:
    # Same native entry point as tiktoken 0.14.0's encode_to_numpy, without
    # importing NumPy. Consume only bytes and nbytes, never the exported shape.
    view = memoryview(enc._core_bpe.encode_to_tiktoken_buffer(text, set()))
    if view.itemsize != 4 or view.nbytes % 4:
        raise EncodingError("unexpected token buffer format")
    return view


def ordinary_count(enc: tiktoken.Encoding, text: str) -> int:
    """Avoid constructing a Python integer list for long inputs."""
    if len(text) < 256:
        return len(enc.encode_ordinary(text))
    return _buffer(enc, text).nbytes // 4


def count(
    text: str,
    *,
    encoding: str = DEFAULT_ENCODING,
    max_chars: int = DEFAULT_LIMIT,
    allowed_special: Collection[str] = (),
) -> int:
    """Count once. Only explicitly selected special spellings are interpreted."""
    validate_limit(max_chars)
    validate(text)
    check_size(len(text), max_chars)
    enc = get_encoder(encoding)
    if isinstance(allowed_special, (str, bytes)):
        raise TypeError("allowed_special must be a collection of token spellings")
    allowed = set(allowed_special)
    if not allowed:
        return ordinary_count(enc, text)
    if not allowed <= enc.special_tokens_set:
        raise ValueError("unknown special token for this encoding")
    return len(enc.encode(text, allowed_special=allowed, disallowed_special=()))
