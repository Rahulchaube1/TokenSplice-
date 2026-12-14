from __future__ import annotations

import math
import random

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from tokensplice import ENCODINGS, Edit, Prompt, TokenPatch, count
from tokensplice._tree import Leaf, leaves


def invariants(node):
    if node is None:
        return
    if isinstance(node, Leaf):
        assert node.text and node.height == node.blocks == 1 and node.count > 0
        return
    a, b = node.left, node.right
    assert abs(a.height - b.height) <= 1
    assert node.height == 1 + max(a.height, b.height)
    assert node.chars == a.chars + b.chars and node.count == a.count + b.count
    assert node.blocks == a.blocks + b.blocks
    invariants(a)
    invariants(b)


@pytest.mark.parametrize("name", ENCODINGS)
def test_repeated_patching_and_tree_balance(name):
    rng = random.Random(789)
    enc = tiktoken.get_encoding(name)
    text = "start 123. " * 200
    p = Prompt.from_text(text, encoding=name, block_size=16)
    buffer = p.ids()
    for i in range(1600):
        inserts = [
            "can't",
            " ",
            "太陽.\n",
            "\r\n",
            "🐱\u200d👤",
            "नमस्ते",
            "\u0301",
            "''",
            "🙂",
            "1111",
            "",
        ]
        if i < 500:
            left = right = len(text) if i < 250 else 0
            value = "word .12345. "
        else:
            left = rng.randrange(len(text) + 1)
            right = min(len(text), left + rng.randrange(25))
            value = rng.choice(inserts)
        old = p
        p, patch = p.replace_with_patch(left, right, value)
        patch.apply_to(buffer)
        assert p.count - old.count == patch.delta
        text = text[:left] + value + text[right:]
        assert p.text == text and buffer == enc.encode_ordinary(text)
        assert p.slice(left, left + len(value)) == value
        if i % 40 == 0:
            invariants(p._root)
            assert p.ids() == buffer
    invariants(p._root)
    if p.block_count:
        assert p._root.height <= 2 * math.ceil(math.log2(p.block_count + 1))


@pytest.mark.parametrize("name", ENCODINGS)
def test_patch_at_seam(name):
    p = Prompt.from_text("hel", encoding=name)
    buf = p.ids()
    q, patch = p.replace_with_patch(3, 3, "lo")
    assert patch.start == 0 and patch.stop == p.count
    patch.apply_to(buf)
    assert buf == q.ids() and q.count == 1
    with pytest.raises(ValueError):
        patch.apply_to([])
    r, patch = q.replace_with_patch(0, 5, "")
    patch.apply_to(buf)
    assert buf == r.ids() == []
    assert r.replace_with_patch(0, 0, "")[1] == TokenPatch(0, 0, (), 0)
    with pytest.raises(ValueError):
        Prompt.from_text(keep_ids=False).replace_with_patch(0, 0, "a")


@given(st.text(min_size=4, max_size=200), st.data())
@settings(max_examples=400, deadline=None, derandomize=True)
def test_atomic_edits(value, data):
    starts = sorted(data.draw(st.sets(st.integers(0, len(value)), min_size=1, max_size=5)))
    edits = []
    for a, b in zip(starts, [*starts[1:], len(value)], strict=True):
        stop = data.draw(st.integers(a, b))
        ins = data.draw(st.text(max_size=16))
        edits.append(Edit(a, stop, ins))
    text = value
    for e in reversed(edits):
        text = text[: e.start] + e.text + text[e.stop :]
    p = Prompt.from_text(value, block_size=3)
    q = p.replace_many(reversed(edits))
    assert p.text == value and q.text == text and q.verify()
    assert q.reencoded_chars <= len(q)
    invariants(q._root)


def test_far_apart_edits():
    p = Prompt.from_text(" A long text. " * 12000)
    q = p.replace_many([Edit(7, 8, "new!"), Edit(len(p) - 6, len(p), "!")])
    assert q.text == p.text[:7] + "new!" + p.text[8:-6] + "!"
    assert q.reencoded_chars < 2000 and q.verify()
    assert set(leaves(p._root)).intersection(leaves(q._root))
    assert p.replace_many([]).reencoded_chars == 0
    assert p.replace(1, 3, p.text[1:3]).reencoded_chars == 0
    assert repr(Edit(0, 1, "sensitive")) == "Edit(start=0, stop=1)"


def test_atomic_validation():
    p = Prompt.from_text("abcde", max_chars=5)
    assert p.replace_many([Edit(0, 0, "xy"), Edit(3, 5, "")]).text == "xyabc"
    for group in [
        [Edit(0, 3, ""), Edit(1, 2, "")],
        [Edit(1, 1, ""), Edit(1, 2, "")],
        [Edit(1, 1, "a")],
    ]:
        with pytest.raises(ValueError):
            p.replace_many(group)
    with pytest.raises(TypeError):
        p.replace_many([None])
    with pytest.raises(IndexError):
        p.replace_many([Edit(3, 6, "")])
    assert p.text == "abcde" and p.verify()


@pytest.mark.parametrize("name", ENCODINGS)
def test_ordinary_semantics(name):
    enc = tiktoken.get_encoding(name)
    for text in ["", "<|endoftext|>", " hello\r\n", "<|fim_prefix|>", "😃👏", "अभ्यास"]:
        assert count(text, encoding=name) == len(enc.encode_ordinary(text))
    with pytest.raises(TypeError):
        count(b"abc")
    with pytest.raises(ValueError):
        count("1234", max_chars=3)
    with pytest.raises(TypeError):
        Prompt.from_text(keep_ids=0)


def test_no_splitting_inside_block():
    from tokensplice import Stream
    from tokensplice._tree import split

    assert Stream.start(encoding="cl100k_base").encoding == "cl100k_base"
    with pytest.raises(ValueError, match="boundary"):
        split(Prompt.from_text("hello")._root, 2)
