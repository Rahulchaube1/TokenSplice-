import random
import string
from concurrent.futures import ThreadPoolExecutor

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from tokensplice import Prompt
from tokensplice._core import CUT as _CUT
from tokensplice._tree import leaves

ENCODINGS = ("cl100k_base", "o200k_base")
FRAGMENTS = [
    "don't I'll she'll HELLOworld",
    "مرحبا",
    "हिन्दी",
    "日本語",
    "한국어",
    "นก",
    "南京市长江大桥",
    "Йцуке",
    "hello",
    "!",
    "'ve",
    "'re",
    "'LL",
    "'d",
    "’",
    "e\u0301",
    "🇮🇳🙂👩🏽‍💻",
    "\u200d",
    "\r\n",
    "  \t",
    "      ",
    "999999999999",
    "<|endoftext|>",
    "q.\n",
    "\x00",
    "abc/0123",
    "  word",
    "\n\n\n",
    " ",
    "",
]


def check(p, text, enc):
    ref = enc.encode_ordinary(text)
    assert p.encoding == enc.name
    assert p.text == text and len(p) == len(text)
    assert p.count == len(ref)
    assert p.ids() == ref
    assert all(_CUT.match(text, i - 1) for i in list(p.boundaries())[:-1])
    assert p.verify()


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("keep", [True, False])
def test_cuts_and_sync(name, keep):
    enc = tiktoken.get_encoding(name)
    text = "|".join(FRAGMENTS)
    p = Prompt.from_text(text, encoding=name, block_size=3, keep_ids=keep)
    for k in [0, *p.boundaries()]:
        for insert in ["", "I", "'ll", "\r\n", "🤖"]:
            end = min(len(text), k + 3)
            new = text[:k] + insert + text[end:]
            check(p.replace(k, end, insert), new, enc)
            check(p.sync(new), new, enc)
    check(p, text, enc)


@pytest.mark.parametrize("name", ENCODINGS)
def test_stateful(name):
    rng = random.Random(8904)
    enc = tiktoken.get_encoding(name)
    p = Prompt.from_text(encoding=name, block_size=7)
    text = ""
    for _ in range(2500):
        pos = rng.randrange(len(text) + 1) if rng.random() < 0.7 else len(text)
        stop = rng.randint(pos, len(text))
        frag = "".join(rng.choices(FRAGMENTS, k=rng.randrange(6)))
        text = text[:pos] + frag + text[stop:]
        p = p.replace(pos, stop, frag) if rng.random() < 0.5 else p.sync(text)
        check(p, text, enc)


@pytest.mark.parametrize("name", ENCODINGS)
@settings(max_examples=600, deadline=None, derandomize=True)
@given(
    st.lists(st.one_of(st.text(max_size=12), st.sampled_from(FRAGMENTS)), max_size=35),
    st.integers(1, 20),
    st.data(),
)
def test_random_edits(name, chunks, block_size, data):
    text = "".join(chunks)
    i = data.draw(st.integers(0, len(text)))
    j = data.draw(st.integers(i, len(text)))
    ins = data.draw(st.text(max_size=24))
    enc = tiktoken.get_encoding(name)
    p = Prompt.from_text(text, encoding=name, block_size=block_size)
    changed = text[:i] + ins + text[j:]
    check(p, text, enc)
    check(p.replace(i, j, ins), changed, enc)
    check(p.sync(changed), changed, enc)
    check(p.append(ins), text + ins, enc)


@pytest.mark.parametrize("name", ENCODINGS)
def test_difficult_inputs(name):
    enc = tiktoken.get_encoding(name)
    for text in [
        "a" * 30000,
        " " * 18000,
        "0" * 4000,
        "文" * 10000,
        "🪐" * 3000,
        " !\n" * 150,
        string.printable * 200,
        "<|endoftext|>",
    ]:
        p = Prompt.from_text(text, encoding=name, block_size=4)
        check(p, text, enc)
        check(p.append("Hello'RE"), text + "Hello'RE", enc)
        check(p.sync(""), "", enc)
        check(p.replace(0, len(text), ""), "", enc)


def test_branch_and_export():
    base = Prompt.from_text("word. " * 5000)
    tokens = base.ids()
    tokens.clear()
    assert base.ids() and base.verify()
    assert base.sync(base.text).reencoded_chars == 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        copies = list(pool.map(base.append, FRAGMENTS))
    for p, frag in zip(copies, FRAGMENTS, strict=True):
        assert p.text == base.text + frag
        assert p.verify() and p.reencoded_chars < 1000
        assert next(leaves(p._root)) is next(leaves(base._root))
    assert base.verify()


def test_guardrails(monkeypatch):
    p = Prompt.from_text("abc", max_chars=4)
    with pytest.raises(IndexError):
        p.replace(-1, 2, "")
    with pytest.raises(IndexError):
        p.replace(2, 1, "")
    with pytest.raises(TypeError):
        p.replace(1.0, 1, "")
    with pytest.raises(TypeError):
        p.sync(b"abc")
    for op in (p.sync, p.append):
        for x in ("12345", "\ud800"):
            with pytest.raises(ValueError):
                op(x)
    for kwargs in (dict(encoding="gpt2"), dict(block_size=0), dict(max_chars=-1)):
        with pytest.raises(ValueError):
            Prompt.from_text(**kwargs)
    monkeypatch.setattr(tiktoken, "__version__", "unknown")
    with pytest.raises(RuntimeError):
        Prompt.from_text()


@pytest.mark.parametrize("name", ENCODINGS)
def test_stream(name):
    from tokensplice import Stream

    enc = tiktoken.get_encoding(name)
    stream = Stream.start(encoding=name)
    text = ""
    rng = random.Random(1122)
    for frag in rng.choices(FRAGMENTS, k=450) + ["a" * 5000, "b", " left right "]:
        prev = stream
        stream = stream.append(frag)
        text += frag
        assert len(stream) == len(text)
        assert stream.count == len(enc.encode_ordinary(text))
        assert len(prev) == len(text) - len(frag)
    assert stream.pending_chars <= 40
    assert Stream.start().append("hel").append("lo").count == 1
    with pytest.raises(ValueError):
        Stream.start(max_chars=0).append("a")
    with pytest.raises(ValueError):
        stream.append("\udcff")
