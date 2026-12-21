"""
One JSON answer from the first of several LLM configs that gives a valid one.

Every call asks for one JSON object, checked by the caller's `check`. A config
that does not respond (a stream error or exception, which covers connection
errors, timeouts, 5xx and 429, or no first token within `first_token_timeout`)
gets no retry: the next config takes over at once. A config whose answer fails
the check gets one retry, then the next config takes over.
"""

import asyncio
import logging
import re
import time
from collections.abc import Callable
from typing import Any, TypeVar

import orjson

from echo.llm.config import LLMConfig
from echo.llm.factory import get_llm
from echo.llm.schemas import StreamEventType
from echo.models.user_conversation import ConversationContext, LLMUsageMetrics, Message

logger = logging.getLogger(__name__)

T = TypeVar("T")
OnText = Callable[
    [str], None
]  # gets the answer so far, from "" again on every new attempt
Usage = tuple[LLMConfig, LLMUsageMetrics | None]

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


class ModelDown(Exception):
    """The model did not answer: an error, or no first token in time."""


def parse_json(text: str) -> Any:
    try:
        return orjson.loads(_FENCE.sub("", text.strip()))
    except orjson.JSONDecodeError as e:
        raise ValueError(f"the reply is not one JSON object: {e}") from None


async def _stream(
    config: LLMConfig,
    system: str,
    message: Message,
    on_text: OnText | None,
    first_token_timeout: float,
    call_timeout: float,
) -> tuple[str, LLMUsageMetrics | None]:
    """One streamed call; the whole text and its usage. Raises ModelDown when nothing usable comes back."""
    llm = get_llm(config)
    deadline = time.monotonic() + call_timeout
    events = llm.invoke_stream(
        ConversationContext(messages=[message]), system_prompt=system
    ).__aiter__()
    text, usage, started = "", None, False
    if on_text:
        on_text("")
    try:
        while True:
            limit = (
                deadline - time.monotonic()
                if started
                else min(first_token_timeout, deadline - time.monotonic())
            )
            try:
                ev = await asyncio.wait_for(
                    events.__anext__(), timeout=max(limit, 0.001)
                )
            except StopAsyncIteration:
                break
            except TimeoutError:
                raise ModelDown(
                    "no first token in time" if not started else "call timed out"
                ) from None
            if ev.type == StreamEventType.ERROR:
                raise ModelDown(ev.error or "model error")
            if ev.type == StreamEventType.TEXT and ev.text:
                started = True
                text += ev.text
                if on_text:
                    on_text(text)
            elif ev.type == StreamEventType.DONE:
                usage = ev.llm_response.usage if ev.llm_response else None
                break
    except ModelDown:
        raise
    except Exception as e:
        raise ModelDown(f"{type(e).__name__}: {e}") from e
    finally:
        await events.aclose()
    return text, usage


async def generate_json(
    configs: list[LLMConfig],
    system: str,
    message: Message,
    check: Callable[[Any], T],
    *,
    name: str,
    first_token_timeout: float = 15.0,
    call_timeout: float = 120.0,
    on_text: OnText | None = None,
) -> tuple[T, list[Usage], LLMConfig]:
    """`check(parsed reply)` from the first config whose answer passes it; the per-call usages and that config."""
    usages: list[Usage] = []
    error: Exception = RuntimeError("no model configured")
    for config in configs:
        for attempt in (1, 2):
            try:
                text, usage = await _stream(
                    config, system, message, on_text, first_token_timeout, call_timeout
                )
            except ModelDown as e:
                logger.warning(
                    "%s: model not responding (%s): %s", name, config.model, e
                )
                error = e
                break  # a model that is down gets no retry; the next one takes over
            usages.append((config, usage))
            try:
                return check(parse_json(text)), usages, config
            except ValueError as e:
                logger.warning(
                    "%s: answer failed the check (%s, attempt %d): %s",
                    name,
                    config.model,
                    attempt,
                    e,
                )
                error = e
    raise RuntimeError(f"{name}: no model produced a valid answer: {error}") from error
