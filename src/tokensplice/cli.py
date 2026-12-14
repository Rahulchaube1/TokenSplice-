"""Command line interface for ordinary text. Input is strict UTF-8."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from typing import BinaryIO

from . import ENCODINGS, EncodingError, Stream, __version__
from ._core import (
    DEFAULT_ENCODING,
    DEFAULT_LIMIT,
    check_size,
    get_encoder,
    ordinary_count,
    validate_limit,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokensplice", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "command",
        choices=("count", "ids", "stream"),
        help="print a count, a JSON list of IDs, or running counts as JSON Lines",
    )
    parser.add_argument("file", nargs="?", default="-", help="UTF-8 file or - for stdin (default)")
    parser.add_argument("-e", "--encoding", choices=ENCODINGS, default=DEFAULT_ENCODING)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"maximum total characters (default {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--chunk-size", type=int, help="characters per stream update (default 4096)"
    )
    return parser


def _run(source: BinaryIO, args: argparse.Namespace) -> None:
    # Preserve CRLF. Detach the wrapper so stdin remains owned by its caller.
    f = io.TextIOWrapper(source, encoding="utf-8", errors="strict", newline="")
    try:
        if args.command == "stream":
            stream = Stream.start(encoding=args.encoding, max_chars=args.max_chars)
            while True:
                part = f.read(min(args.chunk_size or 4096, args.max_chars - len(stream) + 1))
                if not part:
                    if not len(stream):
                        print(json.dumps({"chars": 0, "count": 0}))
                    break
                stream = stream.append(part)
                print(json.dumps({"chars": len(stream), "count": stream.count}), flush=True)
            return
        text = f.read(args.max_chars + 1)
        check_size(len(text), args.max_chars)
        enc = get_encoder(args.encoding)
        print(
            ordinary_count(enc, text)
            if args.command == "count"
            else json.dumps(enc.encode_ordinary(text))
        )
    finally:
        f.detach()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_intermixed_args(argv)
    if args.chunk_size is not None and (args.command != "stream" or args.chunk_size < 1):
        parser.error("--chunk-size requires stream and a positive integer")
    try:
        validate_limit(args.max_chars)
        with (
            nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb") as source
        ):
            _run(source, args)
    except (OSError, ValueError, EncodingError, OverflowError) as exc:
        print(f"tokensplice: {exc}", file=sys.stderr)
        return 1
    return 0
