import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import tiktoken

from tokensplice import ENCODINGS, Budget, BudgetResult, Prompt, Stream, count


def test_budget():
    budget = Budget(128, reserve=32)
    decision = budget.check(96)
    assert decision == BudgetResult(96, 0, "supplied") and decision.fits
    decision.require()
    excess = budget.check(102)
    assert not excess.fits and excess.remaining == -6
    with pytest.raises(ValueError, match="exceeded by 6"):
        excess.require()
    for limit, reserve in [(3, 4), (1, -1), (-1, 0), (True, 0)]:
        with pytest.raises(ValueError):
            Budget(limit, reserve)
    for invalid in [None, True, -1, 1.0]:
        with pytest.raises(ValueError):
            budget.check(invalid)


def test_local_tokenizer_adapters():
    tok = SimpleNamespace(encode=Mock(return_value=SimpleNamespace(ids=[5, 6])))
    b = Budget(3)
    assert b.text(tok, "hi", add_special_tokens=False).input_tokens == 2
    tok.encode.assert_called_once_with("hi", add_special_tokens=False)
    tok.truncation = {"max_length": 5}
    with pytest.raises(ValueError):
        b.text(tok, "hi")
    messages = [{"role": "user", "content": "hello"}]
    tok.apply_chat_template = Mock(return_value=[5, 8, 6, 9])
    assert b.chat(tok, messages, tools=[]).remaining == -1
    tok.apply_chat_template.assert_called_once_with(
        messages,
        tools=[],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        truncation=False,
        padding=False,
    )
    with pytest.raises(ValueError):
        b.chat(tok, messages, max_length=2)
    with pytest.raises(ValueError):
        b.chat(tok, [])
    for invalid in [[[]], "hello", [False], {"wrong": "format"}]:
        tok.apply_chat_template.return_value = invalid
        with pytest.raises(TypeError):
            b.chat(tok, messages)


def test_provider_requests_are_explicit_and_fail_closed():
    b = Budget(1_024, reserve=200)
    client = Mock()
    client.messages.count_tokens.return_value.input_tokens = 820
    client.models.count_tokens.return_value.total_tokens = 825
    client.responses.input_tokens.count.return_value.input_tokens = 824
    messages = [{"role": "user", "content": "Hello"}]
    assert b.anthropic(client, model="example", messages=messages, tools=[]).remaining == 4
    client.messages.count_tokens.assert_called_once_with(
        model="example", messages=messages, tools=[]
    )
    assert not b.gemini(client, model="sample", contents="hey").fits
    client.models.count_tokens.assert_called_once_with(model="sample", contents="hey")
    assert b.openai(client, model="example", input="hello").remaining == 0
    client.responses.input_tokens.count.assert_called_once_with(model="example", input="hello")
    client.models.count_tokens.return_value.total_tokens = None
    with pytest.raises(ValueError):
        b.gemini(client)
    client.messages.count_tokens.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        b.anthropic(client)


@pytest.mark.parametrize("name", ENCODINGS)
def test_native_and_special_counts(name):
    enc = tiktoken.get_encoding(name)
    for n in (255, 256, 257, 8000):
        for unit in ("x ", "नमस्ते 猫\n", "🙂", "<|endoftext|>"):
            text = (unit * n)[:n]
            ids = enc.encode_ordinary(text)
            assert count(text, encoding=name) == len(ids)
            assert Prompt.from_text(text, encoding=name, block_size=n).ids() == ids
            assert Prompt.from_text(text, encoding=name, keep_ids=False).count == len(ids)
    marker = "<|endoftext|>"
    assert count(marker, encoding=name, allowed_special={marker}) == 1
    assert count(marker, encoding=name) > 1
    text = "<|endofprompt|>" + marker
    expected = enc.encode(text, allowed_special={marker}, disallowed_special=())
    assert count(text, encoding=name, allowed_special={marker}) == len(expected)
    with pytest.raises(ValueError):
        count(text, encoding=name, allowed_special={"unknown"})
    with pytest.raises(TypeError):
        count(text, encoding=name, allowed_special="all")


@pytest.mark.parametrize("name", ENCODINGS)
def test_bounded_stream_candidates(name):
    enc = tiktoken.get_encoding(name)
    prefix = "Shared context. " * 1000 + "hel"
    s = Stream.start(encoding=name, max_pending_chars=16).append(prefix)
    for suffix in ["lo", "", "\r\n", "a" * 400, "खाना", "🙂", " ready " * 200]:
        assert s.count_with(suffix) == len(enc.encode_ordinary(prefix + suffix))
    assert s.pending_chars <= 16 and len(s) == len(prefix)
    with pytest.raises(ValueError, match="max_pending_chars"):
        s.append("z" * 17)
    assert s.append("lo").max_pending_chars == 16
    with pytest.raises(ValueError):
        Stream.start(max_chars=5).append("a").count_with("b" * 5)
    with pytest.raises(ValueError):
        s.count_with("\ud800")
    for n in (-1, True, 0.5):
        with pytest.raises(ValueError):
            Stream.start(max_pending_chars=n)


@pytest.mark.skipif(sys.maxsize < 2**63 - 1, reason="requires 64-bit Python")
def test_deleted_region_does_not_expand_into_an_id_list():
    p = Prompt.from_text(" sample", max_chars=11_000_000_000_000).repeat(1_500_000_000_000)
    q, patch = p.replace_with_patch(7, len(p) - 7, "")
    assert q.text == " sample sample"
    assert p.count + patch.delta == q.count
    assert patch.ids == () and patch.stop - patch.start == p.count - q.count


def test_unexpected_native_buffer_is_rejected():
    from tokensplice import EncodingError
    from tokensplice._core import _buffer

    fake = SimpleNamespace(_core_bpe=SimpleNamespace(encode_to_tiktoken_buffer=lambda *_: b"bad"))
    with pytest.raises(EncodingError, match="token buffer"):
        _buffer(fake, "hello")
