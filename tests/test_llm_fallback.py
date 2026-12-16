"""generate_json: first config's valid answer; down = next config at once; failed check = one retry."""

from unittest.mock import MagicMock, patch

import pytest

from echo.llm import fallback
from echo.llm.config import LLMConfig
from echo.llm.schemas import LLMResponse, StreamEvent, StreamEventType
from echo.models.user_conversation import Message, MessageRole, TextMessage

GEMMA = LLMConfig(provider="openai_compatible", model="gemma")
CLAUDE = LLMConfig(provider="anthropic", model="claude")


async def _run(script, configs=(GEMMA, CLAUDE)):
    """script: model -> list of replies, one per call; a reply is text or "DOWN"."""
    calls = []

    def get_llm(config):
        model = MagicMock()

        async def invoke_stream(ctx, system_prompt=None):
            calls.append(config.model)
            reply = script[config.model].pop(0)
            if reply == "DOWN":
                yield StreamEvent(type=StreamEventType.ERROR, error="502")
                return
            yield StreamEvent(type=StreamEventType.TEXT, text=reply)
            yield StreamEvent(
                type=StreamEventType.DONE, llm_response=LLMResponse(text=reply)
            )

        model.invoke_stream = invoke_stream
        return model

    def check(answer):
        if "rows" not in answer:
            raise ValueError("no rows")
        return answer

    msg = Message(role=MessageRole.USER, content=[TextMessage(text="x")])
    with patch.object(fallback, "get_llm", get_llm):
        try:
            result = await fallback.generate_json(
                list(configs), "sys", msg, check, name="s"
            )
        except RuntimeError:
            result = None
    return result, calls


async def test_first_answer_is_used():
    (_, usages, config), calls = await _run({"gemma": ['{"rows": []}']})
    assert config is GEMMA and calls == ["gemma"] and len(usages) == 1


async def test_down_switches_to_next_without_retry():
    (_, _, config), calls = await _run({"gemma": ["DOWN"], "claude": ['{"rows": []}']})
    assert config is CLAUDE and calls == ["gemma", "claude"]


async def test_failed_check_retries_once_then_next():
    (_, usages, config), calls = await _run(
        {"gemma": ["{}", "not json"], "claude": ["{}", '```json\n{"rows": []}\n```']}
    )
    assert (
        config is CLAUDE
        and calls == ["gemma", "gemma", "claude", "claude"]
        and len(usages) == 4
    )


async def test_single_config_raises_when_down():
    result, calls = await _run(
        {"gemma": ["DOWN"], "claude": ['{"rows": []}']}, configs=(GEMMA,)
    )
    assert result is None and calls == ["gemma"]


async def test_no_first_token_in_time_is_down():
    def get_llm(config):
        model = MagicMock()

        async def invoke_stream(ctx, system_prompt=None):
            import asyncio

            await asyncio.sleep(1)
            yield StreamEvent(type=StreamEventType.TEXT, text="{}")

        model.invoke_stream = invoke_stream
        return model

    msg = Message(role=MessageRole.USER, content=[TextMessage(text="x")])
    with (
        patch.object(fallback, "get_llm", get_llm),
        pytest.raises(RuntimeError, match="no first token"),
    ):
        await fallback.generate_json(
            [GEMMA], "sys", msg, lambda a: a, name="s", first_token_timeout=0.05
        )
