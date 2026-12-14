"""Snapshot composition, including offsets too large for a flat test fixture."""

import sys

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from tokensplice import ENCODINGS, Edit, Prompt


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("keep", [True, False])
@given(
    left=st.text(max_size=70),
    right=st.text(max_size=70),
    copies=st.integers(0, 5),
    data=st.data(),
)
@settings(deadline=None, max_examples=120, derandomize=True)
def test_composition_matches_fresh_encode(name, keep, left, right, copies, data):
    a = Prompt.from_text(left, encoding=name, block_size=3, keep_ids=keep)
    b = Prompt.from_text(right, encoding=name, block_size=7, keep_ids=keep)
    combined = a.concat(b).repeat(copies)
    expected = (left + right) * copies
    ids = tiktoken.get_encoding(name).encode_ordinary(expected)
    assert combined.text == expected
    assert combined.count == len(ids)
    assert combined.ids() == ids
    start = data.draw(st.integers(0, len(ids)))
    stop = data.draw(st.integers(start, len(ids)))
    assert combined.id_slice(start, stop) == ids[start:stop]
    assert a.text == left and b.text == right


@pytest.mark.parametrize("name", ENCODINGS)
def test_boundary_repair(name):
    def make(text):
        return Prompt.from_text(text, encoding=name, block_size=1)

    for start, end in [
        ("hel", "lo"),
        ("don", "'t"),
        ("1234", "56789"),
        ("ab\r", "\n cd"),
        ("a", "\u0301b"),
        ("हिन्द", "ी"),
        (" ", "   "),
        ("🙂\u200d", "🐱"),
    ]:
        p = make("prefix " + start).concat(make(end + " suffix"))
        assert p.reencoded_chars > 0
        assert p.text == "prefix " + start + end + " suffix"
        assert p.verify()
    assert make("hel").concat(make("lo")).count == 1
    assert make("end").concat(make(" next")).reencoded_chars == 0
    tripled = make("x").repeat(3)
    assert tripled.reencoded_chars == 5 and tripled.verify()


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.skipif(sys.maxsize < 2**63 - 1, reason="requires 64-bit Python")
def test_trillion_scale_offsets_and_immutable_edits(keep, name):
    chunk = " sample"
    copies = 2_000_000_000_003
    size = len(chunk) * copies
    base = Prompt.from_text(chunk, max_chars=size + 500, encoding=name, keep_ids=keep)
    p = base.repeat(copies)
    assert len(p) == size
    assert p.count == base.count * copies
    assert p.block_count == copies
    assert p.reencoded_chars == 0
    assert p._root.height < 100
    assert p.slice(size - 2 * len(chunk), size) == chunk * 2
    assert p.id_slice(p.count - 2 * base.count, p.count) == base.ids() * 2
    assert p.id_slice(p.count, p.count) == []
    target = copies // 2
    start = target * len(chunk)
    changed = " modified sample"
    enc = tiktoken.get_encoding(name)
    q = p.replace(start, start + len(chunk), changed)
    expected = chunk + changed + chunk
    window = enc.encode_ordinary(expected)
    offset = (target - 1) * base.count
    assert q.id_slice(offset, offset + len(window)) == window
    assert q.slice(start - len(chunk), start + len(changed) + len(chunk)) == expected
    assert q.reencoded_chars <= len(expected)
    assert p.slice(start, start + len(chunk)) == chunk
    if keep:
        revised, patch = p.replace_with_patch(start, start + len(chunk), changed)
        assert patch.old_count == p.count and patch.start > 2**32
        assert p.count + patch.delta == q.count == revised.count
        old_ids = base.ids() * 3
        old_ids[patch.start - offset : patch.stop - offset] = patch.ids
        assert old_ids == window
    r = p.replace_many([Edit(1, 7, "first"), Edit(size - 6, size, "last")])
    assert r.slice(0, 6) == " first"
    assert r.slice(len(r) - 5, len(r)) == " last"
    assert r.reencoded_chars < 100
    assert p.replace(len(chunk), size - len(chunk), "").text == chunk * 2


def test_limits_and_input_validation():
    a = Prompt.from_text("a", max_chars=3)
    assert a.repeat(0).text == ""
    assert a.repeat(1).reencoded_chars == 0
    assert Prompt.from_text().repeat(100).count == 0
    assert a.concat(Prompt.from_text(" b")).max_chars == 3
    for copies in (-1, True, 1.25, None, 4):
        with pytest.raises(ValueError):
            a.repeat(copies)
    for b in [
        Prompt.from_text("long"),
        Prompt.from_text(encoding="cl100k_base"),
        Prompt.from_text(keep_ids=False),
    ]:
        with pytest.raises(ValueError):
            a.concat(b)
    with pytest.raises(TypeError):
        a.concat("a")
    with pytest.raises(IndexError):
        a.id_slice(0, 2)
    with pytest.raises(TypeError):
        a.id_slice(False, 1)
    huge = Prompt.from_text(" x", max_chars=sys.maxsize + 1)
    with pytest.raises(ValueError):
        huge.repeat(sys.maxsize // 2 + 1)
