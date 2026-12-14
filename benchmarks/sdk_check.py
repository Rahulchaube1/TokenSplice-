"""Optional integration checks using real tokenizers and SDKs with offline HTTP responses."""

import json

import anthropic
import httpx2
import openai
from google import genai
from google.genai import types
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tokensplice import Budget


def check_local(budget):
    # All assets are created locally. This exercises a small real Jinja template
    # and the Rust tokenizers package, without downloading any model weights.
    vocab = {"[UNK]": 0, "user": 1, "hello": 2, "assistant": 3, "[END]": 4}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    assert budget.text(tok, "hello user").input_tokens == 2
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="[END]")
    hf.chat_template = (
        "{% for msg in messages %}{{ msg.role }} {{ msg.content }} {{ eos_token }} {% endfor %}"
        "{% if add_generation_prompt %}assistant{% endif %}"
    )
    messages = [{"role": "user", "content": "hello"}]
    assert budget.chat(hf, messages).input_tokens == 4
    assert budget.chat(hf, messages, add_generation_prompt=False).input_tokens == 3
    assert budget.text(hf, "hello").input_tokens == 1


def check_clients(budget):
    seen = []

    def respond(request):
        path = request.url.path
        assert "hello" in str(json.loads(request.content))
        if path.endswith("/messages/count_tokens"):
            seen.append("anthropic")
            return httpx2.Response(200, json={"input_tokens": 11})
        if path.endswith(":countTokens"):
            seen.append("gemini")
            return httpx2.Response(200, json={"totalTokens": 12})
        if path.endswith("/responses/input_tokens"):
            seen.append("openai")
            return httpx2.Response(
                200, json={"object": "response.input_tokens", "input_tokens": 13}
            )
        raise AssertionError(f"Unexpected path {path}")

    with httpx2.Client(transport=httpx2.MockTransport(respond)) as http:
        claude = anthropic.Anthropic(api_key="offline", http_client=http)
        result = budget.anthropic(
            claude, model="claude-sonnet-4-5", messages=[{"role": "user", "content": "hello"}]
        )
        assert result.input_tokens == 11
        gemini = genai.Client(api_key="offline", http_options=types.HttpOptions(httpx_client=http))
        assert budget.gemini(gemini, model="gemini-2.5-flash", contents="hello").input_tokens == 12
        gpt = openai.OpenAI(api_key="offline", http_client=http)
        assert budget.openai(gpt, model="gpt-4.1", input="hello").input_tokens == 13
    assert seen == ["anthropic", "gemini", "openai"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so checks are enabled")
    b = Budget(16, reserve=4)
    check_local(b)
    check_clients(b)
    print("Verified local HF template and three SDK count requests with mock HTTP responses.")
