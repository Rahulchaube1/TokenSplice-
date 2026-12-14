"""Admission checks using local tokenizers or an explicitly selected SDK count endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._core import validate


def _tokens(n: object, field: str) -> int:
    if type(n) is not int or n < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return n


def _length(ids: Any) -> int:
    # Low-level tokenizers return Encoding, Transformers normally returns a list.
    ids = getattr(ids, "ids", ids)
    if not isinstance(ids, (list, tuple)) or any(type(x) is not int or x < 0 for x in ids):
        raise TypeError("expected one flat sequence of token IDs")
    return len(ids)


def _untruncated(options: dict[str, Any]) -> None:
    # Reject options that can make an oversized input appear to fit.
    if any(
        k in options
        for k in (
            "truncation",
            "padding",
            "max_length",
            "return_tensors",
            "return_dict",
            "tokenize",
            "tokenizer_kwargs",
            "return_overflowing_tokens",
        )
    ):
        raise ValueError("pass an unpadded, untruncated request with no output format options")


@dataclass(frozen=True, slots=True)
class BudgetResult:
    """A preflight decision. A negative remainder is the size of the overrun."""

    input_tokens: int
    remaining: int
    source: str

    @property
    def fits(self) -> bool:
        return self.remaining >= 0

    def require(self) -> None:
        """Raise before generation if the input and reserve exceed the limit."""
        if not self.fits:
            raise ValueError(f"token budget exceeded by {-self.remaining}")


@dataclass(frozen=True, slots=True)
class Budget:
    """Compare counts with a context limit and a separate output allowance.

    Local tokenizer methods process the complete input. Only the methods named
    after providers use a client, and each performs one count call with no retry
    or fallback by TokenSplice. The client's own transport policy still applies.
    """

    limit: int
    reserve: int = 0

    def __post_init__(self) -> None:
        if _tokens(self.reserve, "reserve") > _tokens(self.limit, "limit"):
            raise ValueError("reserve exceeds the context limit")

    def _result(self, value: object, source: str) -> BudgetResult:
        n = _tokens(value, "input_tokens")
        return BudgetResult(n, self.limit - self.reserve - n, source)

    def check(self, input_tokens: int) -> BudgetResult:
        """Use an existing count, including a Stream.count_with result."""
        return self._result(input_tokens, "supplied")

    def text(
        self, tokenizer: Any, text: str, *, add_special_tokens: bool = True, **options: Any
    ) -> BudgetResult:
        """Use the supplied tokenizer's encode method on one complete string."""
        validate(text)
        _untruncated(options)
        if getattr(tokenizer, "truncation", None) or getattr(tokenizer, "padding", None):
            raise ValueError("disable tokenizer truncation and padding before counting")
        ids = tokenizer.encode(text, add_special_tokens=add_special_tokens, **options)
        return self._result(_length(ids), "tokenizer.encode")

    def chat(
        self,
        tokenizer: Any,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        **options: Any,
    ) -> BudgetResult:
        """Delegate formatting and special tokens to a trusted HF chat template."""
        _untruncated(options)
        if not messages or not all(isinstance(item, dict) for item in messages):
            raise ValueError("expected one nonempty conversation")
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
            truncation=False,
            padding=False,
            **options,
        )
        return self._result(_length(ids), "tokenizer.apply_chat_template")

    def anthropic(self, client: Any, **request: Any) -> BudgetResult:
        """Send a count request using the synchronous Anthropic SDK."""
        result = client.messages.count_tokens(**request)
        return self._result(result.input_tokens, "anthropic.messages.count_tokens")

    def gemini(self, client: Any, **request: Any) -> BudgetResult:
        """Send a count request using the synchronous google-genai SDK."""
        result = client.models.count_tokens(**request)
        return self._result(result.total_tokens, "gemini.models.count_tokens")

    def openai(self, client: Any, **request: Any) -> BudgetResult:
        """Send a count request using the synchronous OpenAI Responses API."""
        result = client.responses.input_tokens.count(**request)
        return self._result(result.input_tokens, "openai.responses.input_tokens.count")
