"""Error logs must not carry conversation content.

A scribe run's system_context.tool_context holds the whole consultation
transcript, and tool arguments hold the note being written. When an agent or
a tool fails, the log should say which agent / tool and what went wrong, never
those values.
"""

import logging
from typing import Any, Dict

from pydantic import BaseModel

from echo.agents.base import BaseAgent
from echo.llm.base import BaseLLM
from echo.models.user_conversation import ConversationContext, ToolCall
from echo.tools.core import BaseTool

SECRET = "PATIENT-TRANSCRIPT-MARKER"


def _context() -> ConversationContext:
    return ConversationContext(
        system_context={"tool_context": {"scribe_state": {"transcript": SECRET}}, "b_id": "b1"}
    )


class _FailingAgent(BaseAgent):
    """Fails before calling the LLM, the way a provider or runtime error would."""

    @property
    def name(self) -> str:
        return "failing_agent"

    async def run(self, context, out_msg_id, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    async def run_stream(self, context, out_msg_id, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def _build_system_prompt(self, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("provider timed out")


def _agent() -> _FailingAgent:
    return _FailingAgent.__new__(_FailingAgent)


async def test_agent_run_failure_logs_shape_not_context(caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="echo.agents.base"):
        result = await _agent()._run_agent(_context(), "m1")

    assert result.error == "provider timed out"
    assert SECRET not in caplog.text
    assert "failing_agent" in caplog.text
    assert "RuntimeError: provider timed out" in caplog.text
    assert "system_context_keys=['b_id', 'tool_context']" in caplog.text


async def test_agent_stream_failure_logs_shape_not_context(caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="echo.agents.base"):
        events = [e async for e in _agent()._run_agent_stream(_context(), "m1")]

    assert events[-1].error == "provider timed out"
    assert SECRET not in caplog.text
    assert "failing_agent" in caplog.text


class _Args(BaseModel):
    count: int


class _RaisingTool(BaseTool):
    def __init__(self, name: str, exc: Exception):
        self.name = name
        self.description = "stub"
        self._exc = exc

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    async def run(self, **kwargs: Any) -> Any:
        raise self._exc


class _StubLLM(BaseLLM):
    async def invoke(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError


async def _invoke(exc: Exception, caplog) -> Any:
    llm = _StubLLM.__new__(_StubLLM)
    tool = _RaisingTool("add_medication_table", exc)
    call = ToolCall(tool_id="t1", tool_name=tool.name, tool_input={})
    tool_context = {"scribe_state": {"transcript": SECRET}, "txn_id": "s1"}
    with caplog.at_level(logging.ERROR, logger="echo.llm.base"):
        return await llm.invoke_tool({tool.name: tool}, call, tool_context)


async def test_tool_failure_logs_context_keys_not_values(caplog) -> None:
    result = await _invoke(RuntimeError("catalog down"), caplog)

    assert result.result == "Error running tool: catalog down"  # the model still gets the detail
    assert SECRET not in caplog.text
    assert "add_medication_table" in caplog.text
    assert "['scribe_state', 'txn_id']" in caplog.text
    assert "RuntimeError: catalog down" in caplog.text


async def test_tool_validation_error_logs_locations_not_input(caplog) -> None:
    try:
        _Args.model_validate({"count": SECRET})
    except Exception as validation_error:
        exc = validation_error

    await _invoke(exc, caplog)

    assert SECRET not in caplog.text
    assert "('count',)" in caplog.text and "int_parsing" in caplog.text
    assert not any(r.exc_info for r in caplog.records)  # the traceback would repeat the input
