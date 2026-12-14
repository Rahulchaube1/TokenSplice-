# Counting an actual model request

Use the source that knows how the input will be formatted. An ordinary text count excludes chat wrappers, tool declarations, images and provider-specific overhead.

| Input | Recommended API | Can reuse a prefix? | Network |
| --- | --- | --- | --- |
| Plain text with one of the two included encodings | `Stream`, `Prompt` | Yes | No |
| Plain text with explicitly recognized control markers | `count(..., allowed_special={...})` | No | No |
| Another local text tokenizer | `Budget.text` | No | Determined by the supplied tokenizer |
| A conversation with a model-specific template | `Budget.chat` | No | Determined by the supplied tokenizer |
| A request for a hosted model | `Budget.anthropic`, `.gemini` or `.openai` | No | One SDK count call per invocation |

## Make a decision before generation

Choose the actual context limit for your deployment and reserve space for the answer. These example values are application settings.

```python
from tokensplice import Budget, Stream

budget = Budget(8_192, reserve=1_024)
base = Stream.start(max_pending_chars=512).append("Release notes for reviewers. ")
for question in ("List changes.", "Look for incompatible changes."):
    decision = budget.check(base.count_with(question))
    print(decision.input_tokens, decision.remaining, decision.fits)
```

A negative remainder measures the overrun. `decision.require()` raises ValueError if the decision fails. TokenSplice never starts generation. A provider may enforce separate input and output limits, so check those independently.

## Local templates and special tokens

Supply the tokenizer used by your serving stack. For example, a compatible Transformers tokenizer for a Llama, Qwen or DeepSeek chat model must include the correct chat template. Pin the exact revision and configure any system, tool or reasoning options used at inference. The following is a function that accepts an already loaded, trusted tokenizer.

```python
from tokensplice import Budget


def check_conversation(tokenizer, messages):
    policy = Budget(8_192, reserve=1_024)
    result = policy.chat(tokenizer, messages, add_generation_prompt=True)
    result.require()
    return result.input_tokens
```

The adapter calls `apply_chat_template` with tokenization enabled. It counts the resulting sequence once, avoiding a second insertion of special tokens. Use `add_generation_prompt=False` when appropriate. Pass template-specific options such as `tools` only if the serving template also uses them.

For a single plain string, call `policy.text(tokenizer, text, add_special_tokens=False)`. Supported outputs are a flat ID list, a tuple or a low-level Hugging Face Encoding. Supply a tokenizer with truncation and padding disabled. Batched or tensor outputs are rejected. The adapter cannot detect an arbitrary custom tokenizer that silently truncates its own output.

For the two bundled tiktoken vocabularies, special spellings are ordinary text unless explicitly allowed for a one-shot count.

```python
from tokensplice import count

marker = "<|endoftext|>"
assert count(marker) > 1
assert count(marker, allowed_special={marker}) == 1
```

Keep control-token selection under application control. Never rely on a token count to sanitize untrusted input.

## Provider counters

Use the provider's official synchronous SDK and initialize the client in your application. Install only the client you need. The library does not read keys, select a model or create a client. Calling one of these methods **sends the supplied request to the client's endpoint**. Follow your data-handling policy. A remote count has latency and may have a rate limit or other costs.

```python
from tokensplice import Budget


def check_claude(client, model, messages):
    return Budget(8_192, reserve=1_024).anthropic(client, model=model, messages=messages)


def check_gemini(client, model, contents):
    return Budget(8_192, reserve=1_024).gemini(client, model=model, contents=contents)


def check_openai(client, model, request_input):
    return Budget(8_192, reserve=1_024).openai(client, model=model, input=request_input)
```

Pass all count-endpoint parameters that affect your request, including system instructions and tool definitions where supported. Count APIs can accept different fields than generation APIs. The wrappers return the reported input count and propagate SDK errors. They do not silently substitute another tokenizer. SDK retries and timeouts are controlled by your client. For async applications, use the provider's async count method and pass its returned integer to `Budget.check`.

Provider counts are preflight information. Actual usage, caching discounts and the final invoice can differ. Consult [Anthropic token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting), [Gemini tokens](https://ai.google.dev/gemini-api/docs/tokens), [OpenAI token counting](https://developers.openai.com/api/docs/guides/token-counting) and [Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating).

## How this is tested

[Adapter checks](../benchmarks/sdk_check.py) build a local Hugging Face tokenizer with a small Jinja template. They also run the official clients against simulated HTTP responses. These checks exercise request construction and response handling. They do not validate every model revision, call production APIs or establish invoice accuracy.

```bash
python -m pip install . "transformers>=4.48,<5" "jinja2>=3.1" anthropic google-genai openai
python benchmarks/sdk_check.py
```
