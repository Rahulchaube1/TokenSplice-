"""Prime an isolated, offline cache for the independent upstream reference."""

from __future__ import annotations

import gzip
import hashlib
import os
import tempfile
from collections.abc import Iterator
from importlib.resources import files
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_reference() -> Iterator[None]:
    previous = os.environ.get("TIKTOKEN_CACHE_DIR")
    with tempfile.TemporaryDirectory() as cache:
        for name in ("cl100k_base", "o200k_base"):
            url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
            key = hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
            # Upstream itself verifies the expected SHA-256 and supplies
            # independent regex patterns. TokenSplice never uses this cache.
            data = files("tokensplice").joinpath("data").joinpath(name + ".gz").read_bytes()
            Path(cache, key).write_bytes(gzip.decompress(data))
        os.environ["TIKTOKEN_CACHE_DIR"] = cache
        try:
            yield
        finally:
            if previous is None:
                del os.environ["TIKTOKEN_CACHE_DIR"]
            else:
                os.environ["TIKTOKEN_CACHE_DIR"] = previous
