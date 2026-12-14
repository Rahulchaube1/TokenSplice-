"""Seed an offline tiktoken cache from a local npm tiktoken@1.0.22 archive.

Read only data members. Never run Node code. Only write bytes matching the
digests pinned in tiktoken_ext/openai_public.py for tiktoken 0.14.0.
"""

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path

DIGESTS = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}


def prepare(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as package:
        for name, digest in DIGESTS.items():
            member = package.getmember(f"package/encoders/{name}.json")
            if not member.isfile() or member.size > 8_000_000:
                raise ValueError("Unexpected encoder member")
            ranks = json.load(package.extractfile(member))["bpe_ranks"].split()[2:]
            data = "".join(f"{token} {i}\n" for i, token in enumerate(ranks)).encode()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {name}")
            url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
            key = hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
            with tempfile.NamedTemporaryFile(dir=target, delete=False) as out:
                out.write(data)
            os.replace(out.name, target / key)
            print(name, len(ranks), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.target)
