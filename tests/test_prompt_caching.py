"""Prompt-cache markers on the Anthropic provider: TTL and message-tail."""

from echo.llm.anthropic import AnthropicLLM
from echo.llm.config import LLMConfig

MODEL = "claude-sonnet-4-20250514"


def _llm(**kwargs) -> AnthropicLLM:
    return AnthropicLLM(LLMConfig(provider="anthropic", model=MODEL, **kwargs))


def _messages():
    return [
        {"role": "user", "content": [{"type": "text", "text": "transcript"}]},
        {"role": "user", "content": [{"type": "text", "text": "latest"}]},
    ]


# --- TTL on the system block ------------------------------------------------

def test_system_block_default_has_no_ttl():
    blocks = _llm()._cached_system("prompt")
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}


def test_system_block_carries_configured_ttl():
    blocks = _llm(cache_ttl="1h")._cached_system("prompt")
    assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_system_suffix_stays_unmarked():
    blocks = _llm(cache_ttl="1h")._cached_system("prompt", "volatile")
    assert "cache_control" not in blocks[1]


def test_one_hour_ttl_sends_beta_header():
    kwargs = _llm(cache_ttl="1h")._build_request_kwargs(_messages(), {})
    assert kwargs["extra_headers"] == {
        "anthropic-beta": "extended-cache-ttl-2025-04-11"
    }


def test_default_ttl_sends_no_beta_header():
    kwargs = _llm(cache_ttl="5m")._build_request_kwargs(_messages(), {})
    assert "extra_headers" not in kwargs


# --- message-tail breakpoint ------------------------------------------------

def test_message_tail_marked_with_ttl():
    messages = _messages()
    _llm(cache_messages=True, cache_ttl="5m")._mark_message_tail(messages)
    assert messages[-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "5m",
    }
    # only the tail is marked
    assert "cache_control" not in messages[0]["content"][0]


def test_message_tail_takes_its_own_ttl():
    """System prompt for an hour, each turn's history for five minutes."""
    llm = _llm(cache_messages=True, cache_ttl="1h", cache_messages_ttl="5m")
    messages = _messages()
    llm._mark_message_tail(messages)
    assert messages[-1]["content"][-1]["cache_control"]["ttl"] == "5m"
    assert llm._cached_system("prompt")[0]["cache_control"]["ttl"] == "1h"


def test_message_ttl_cannot_outlive_the_system_ttl():
    """Anthropic 400s on a 1h breakpoint placed after a 5m one."""
    import pytest

    with pytest.raises(ValueError):
        LLMConfig(provider="anthropic", model=MODEL, cache_messages_ttl="1h")


def test_usage_splits_cache_writes_by_ttl():
    from types import SimpleNamespace

    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=20,
        cache_creation_input_tokens=700,
        cache_read_input_tokens=900,
        cache_creation=SimpleNamespace(
            ephemeral_5m_input_tokens=300, ephemeral_1h_input_tokens=400
        ),
    )
    metrics = AnthropicLLM._usage_metrics(usage)
    assert (metrics.cache_write_5m_t, metrics.cache_write_1h_t) == (300, 400)
    assert (metrics.cache_write_t, metrics.cache_read_t) == (700, 900)


def test_usage_without_a_split_reports_zero():
    from types import SimpleNamespace

    metrics = AnthropicLLM._usage_metrics(
        SimpleNamespace(input_tokens=1, output_tokens=1)
    )
    assert (metrics.cache_write_5m_t, metrics.cache_write_1h_t) == (0, 0)


def test_mark_message_tail_handles_empty_messages():
    _llm(cache_messages=True)._mark_message_tail([])  # must not raise


def _captured_invoke_request(llm, **invoke_kwargs) -> dict:
    """Run invoke() against a stub client and return the request kwargs."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from echo.models.user_conversation import (
        ConversationContext,
        Message,
        MessageRole,
        TextMessage,
    )

    captured = {}

    def fake_create(**request_kwargs):
        import copy

        # snapshot: the provider mutates the messages list after the call
        captured.update(copy.deepcopy(request_kwargs))
        response = MagicMock()
        response.content = []
        response.stop_reason = "end_turn"
        response.usage = MagicMock(
            input_tokens=1,
            output_tokens=1,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            cache_creation=None,
        )
        return response

    llm._client = MagicMock()
    llm._client.messages.create = AsyncMock(side_effect=fake_create)

    ctx = ConversationContext()
    ctx.add_message(
        Message(role=MessageRole.USER, content=[TextMessage(text="transcript")])
    )
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        llm.invoke(context=ctx, system_prompt="prompt", **invoke_kwargs)
    )
    # the suffix is request-only: it must never reach the stored conversation
    assert [c.text for c in ctx.messages[0].content] == ["transcript"]
    return captured


def test_invoke_marks_tail_only_when_flag_set():
    on = _captured_invoke_request(_llm(cache_messages=True))
    assert on["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral"
    }

    off = _captured_invoke_request(_llm())
    assert "cache_control" not in off["messages"][-1]["content"][-1]


def test_config_rejects_invalid_ttl():
    import pytest

    with pytest.raises(Exception):
        LLMConfig(provider="anthropic", model=MODEL, cache_ttl="2h")


def test_defaults_leave_caching_behaviour_unchanged():
    cfg = LLMConfig(provider="anthropic", model=MODEL)
    assert cfg.cache_ttl is None
    assert cfg.cache_messages is False


# --- message suffix: volatile text kept out of every cached prefix ----------

TIME = "Current time: 2026-08-12T14:55+05:30 (Asia/Kolkata)"


def test_message_suffix_lands_after_the_tail_breakpoint():
    """A clock in the system block sits ahead of the cached conversation and
    costs the next turn its hit; after the breakpoint it costs nothing."""
    request = _captured_invoke_request(
        _llm(cache_messages=True), system_suffix="User is Neha.", message_suffix=TIME
    )
    tail = request["messages"][-1]["content"]
    assert "cache_control" in tail[-2]
    assert tail[-1] == {"type": "text", "text": TIME}
    assert [b["text"] for b in request["system"]] == ["prompt", "User is Neha."]


def test_message_suffix_falls_back_to_the_system_block():
    """No user message to carry it — the model must still be told the time."""
    messages = [{"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]
    suffix = AnthropicLLM._place_message_suffix(messages, "User is Neha.", TIME)
    assert suffix == f"User is Neha.\n\n{TIME}"
    assert len(messages[0]["content"]) == 1


def _agent(llm, **prompt_kwargs):
    from unittest.mock import patch

    from echo.agents.generic_agent import GenericAgent
    from echo.prompts.schemas import AgentPrompt, PromptTask

    prompt = AgentPrompt(task=PromptTask(description="Test task"), **prompt_kwargs)
    with patch("echo.agents.base.get_llm", return_value=llm):
        return GenericAgent(agent_prompt=prompt)


def test_agent_sends_the_time_as_message_suffix_when_messages_are_cached():
    kwargs = _agent(_llm(cache_messages=True), context="User is Neha.")._suffix_kwargs()
    assert kwargs["system_suffix"] == "User is Neha."
    assert kwargs["message_suffix"].startswith("Current time: ")


def test_agent_keeps_the_time_in_the_system_suffix_otherwise():
    kwargs = _agent(_llm(), context="User is Neha.")._suffix_kwargs()
    assert set(kwargs) == {"system_suffix"}
    assert kwargs["system_suffix"].startswith("User is Neha.\n\nCurrent time: ")
