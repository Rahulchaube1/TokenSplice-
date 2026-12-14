"""Reproduce offline resources from a local npm tarball with tiktoken 0.14.0 installed."""

import argparse
import gzip
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from prepare_cache import DIGESTS, prepare

DEST = Path(__file__).resolve().parents[1] / "src/tokensplice/data"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("archive", type=Path)
    archive = args.parse_args().archive
    with tempfile.TemporaryDirectory() as cache:
        prepare(archive, Path(cache))
        os.environ["TIKTOKEN_CACHE_DIR"] = cache
        import tiktoken

        if tiktoken.__version__ != "0.14.0":
            raise RuntimeError("Data generation requires tiktoken==0.14.0")
        for name, digest in DIGESTS.items():
            raw = next(
                p.read_bytes()
                for p in Path(cache).iterdir()
                if sha256(p.read_bytes()).hexdigest() == digest
            )
            enc = tiktoken.get_encoding(name)
            spec = {"pattern": enc._pat_str, "special": enc._special_tokens}
            (DEST / f"{name}.json").write_text(
                json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (DEST / f"{name}.gz").write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


if __name__ == "__main__":
    main()
