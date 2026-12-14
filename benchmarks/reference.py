"""Get upstream's independently configured encoder with a private cache."""

import gzip
import os
import tempfile
from hashlib import sha1
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import tiktoken


def reference(name: str) -> tiktoken.Encoding:
    with tempfile.TemporaryDirectory() as cache:
        data = files("tokensplice").joinpath("data").joinpath(name + ".gz").read_bytes()
        url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
        key = sha1(url.encode(), usedforsecurity=False).hexdigest()
        Path(cache, key).write_bytes(gzip.decompress(data))
        with patch.dict(os.environ, {"TIKTOKEN_CACHE_DIR": cache}):
            return tiktoken.get_encoding(name)
