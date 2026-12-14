"""Deterministic, synthetic differential test for small, difficult edits."""

import json
import random
from pathlib import Path

from reference import reference

from tokensplice import Prompt, Stream

seeds = [
    "🙂",
    "'re",
    "'LL",
    "HELLO",
    "क",
    "क्",
    "क्‍ष",
    "漢",
    "가",
    "ã",
    "ğ",
    "ᾄ",
    "Σ",
    "Я",
    "ش",
    "\u0308",
    "\t",
    "\r",
    "\n",
    "\u0085",
    "\u200b",
    "\u200c",
    "\xa0",
    "\u2028",
    " ",
    "  ",
    "_",
    "---",
    "!",
    "x",
    "s",
    "2",
    "1234",
    "'",
    "K",
    "ſ",
    "&",
    "\x00",
    "0",
    "%",
]
seeds.extend(chr(c) for c in range(32, 127))
summary = []
if not __debug__:
    raise RuntimeError("Assertions required")
for encoding in ("cl100k_base", "o200k_base"):
    enc = reference(encoding)
    rng = random.Random(20261214)
    n = 0
    for trial in range(1000):
        # Introduce arbitrary valid Unicode alongside boundary-heavy strings.
        pool = seeds + [
            chr(c)
            for c in (rng.randrange(0x110000) for _ in range(12))
            if not 0xD800 <= c <= 0xDFFF
        ]
        txt = "".join(rng.choices(pool, k=55))
        p = Prompt.from_text(txt, encoding=encoding, block_size=rng.choice([1, 2, 7, 13, 31]))
        stream = Stream.start(encoding=encoding)
        appended = ""
        for step in range(50):
            ends = list(p.boundaries())
            at = rng.choice(ends) if ends and step % 4 == 0 else rng.randrange(len(txt) + 1)
            stop = min(len(txt), at + rng.randrange(12))
            new = "".join(rng.choices(pool, k=rng.randrange(9)))
            txt = txt[:at] + new + txt[stop:]
            p = p.replace(at, stop, new) if step % 2 else p.sync(txt)
            ref = enc.encode_ordinary(txt)
            assert p.text == txt and p.ids() == ref and p.count == len(ref), (
                encoding,
                trial,
                step,
            )
            appended += new
            stream = stream.append(new)
            assert stream.count == len(enc.encode_ordinary(appended)), (encoding, trial, step)
            n += 1
    summary.append(
        dict(
            encoding=encoding, seed=20261214, edit_id_checks=n, stream_count_checks=n, mismatches=0
        )
    )
    print(summary[-1], flush=True)
Path("fuzz.json").write_text(json.dumps(summary, indent=2))
