from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from tagoror.llm.clients.llm_studio import LocalStudioClient
from tagoror.llm.llm_models import LLMPayload, ModelProfile
from tagoror.telemetry.telemetry_persistence import format_readable_span


@pytest.fixture
def client_with_telemetry_span():
    profile = ModelProfile(
        provider=LocalStudioClient.provider,
        model_name="test-model",
        price_in_per_m=0,
        price_out_per_m=0,
        pricing_source="test",
    )
    with (
        patch("tagoror.llm.clients.llm_studio.AsyncOpenAI"),
        patch("tagoror.llm.clients.llm_studio.instructor.from_openai"),
    ):
        client = LocalStudioClient(profile)

    span = MagicMock()
    span_context = MagicMock()
    span_context.__enter__.return_value = span
    span_context.__exit__.return_value = False
    client._tracer = MagicMock()
    client._tracer.start_as_current_span.return_value = span_context
    client._raw_chat_client.chat.completions.create = AsyncMock()
    client._log_loaded_state = AsyncMock()
    client._request_counter = MagicMock()
    client._duration_histogram = MagicMock()
    client._token_counter = MagicMock()
    client._cost_counter = MagicMock()
    return client, span


@pytest.mark.asyncio
async def test_query_uses_shared_telemetry_lifecycle(client_with_telemetry_span):
    client, span = client_with_telemetry_span
    response_text = '{"reasoning":"checked","status":"SUCCESS","findings":[]}'
    completion = MagicMock()
    completion.choices = [
        MagicMock(message=MagicMock(content=response_text, reasoning_content=None))
    ]
    completion.usage = MagicMock(prompt_tokens=5, completion_tokens=8)
    client._raw_chat_client.chat.completions.create.return_value = completion

    await client.query(
        LLMPayload(user_prompt="evaluate", temperature=0.4)
    )

    client._request_counter.add.assert_called_once_with(
        1,
        {"model": "test-model"},
    )
    client._duration_histogram.record.assert_called_once()
    client._token_counter.add.assert_called_once_with(
        13,
        {"model": "test-model"},
    )
    client._cost_counter.add.assert_called_once_with(
        0.0,
        {"model": "test-model"},
    )
    span.set_attribute.assert_any_call("llm.temperature", 0.4)
    span.set_attribute.assert_any_call("llm.individual_name", "Bombones_Suizos")
    span.set_attribute.assert_any_call("llm.tokens_in", 5)
    span.set_attribute.assert_any_call("llm.tokens_out", 8)


@pytest.mark.asyncio
async def test_query_records_original_response_on_telemetry_span(
    client_with_telemetry_span,
):
    client, span = client_with_telemetry_span
    response_text = '{"reasoning":"checked","status":"SUCCESS","findings":[]}'
    original_response = f" \n```json\n{response_text}\n```\n"
    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(content=original_response, reasoning_content=None)
        )
    ]
    completion.usage = MagicMock(prompt_tokens=5, completion_tokens=8)
    client._raw_chat_client.chat.completions.create.return_value = completion

    result = await client.query(LLMPayload(user_prompt="evaluate"))

    assert result.raw_content == response_text
    span.set_attribute.assert_any_call("llm.model", "test-model")
    span.set_attribute.assert_any_call("llm.response.raw", original_response)


@pytest.mark.asyncio
async def test_query_preserves_distinct_reasoning(
    client_with_telemetry_span,
):
    client, span = client_with_telemetry_span
    response_text = '{"reasoning":"checked","status":"SUCCESS","findings":[]}'
    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(
                content=response_text,
                reasoning_content="Step 1: inspect the ontology.\nStep 2: compare terms.",
                reasoning=None,
                analysis=None,
            ),
        )
    ]
    completion.usage = MagicMock(prompt_tokens=5, completion_tokens=8)
    client._raw_chat_client.chat.completions.create = AsyncMock(
        return_value=completion
    )

    await client.query(LLMPayload(user_prompt="evaluate"))

    span.set_attribute.assert_any_call(
        "llm.reasoning.raw",
        "Step 1: inspect the ontology.\nStep 2: compare terms.",
    )
    assert "max_tokens" not in (
        client._raw_chat_client.chat.completions.create.await_args.kwargs
    )


@pytest.mark.asyncio
async def test_query_records_original_response_before_json_validation(
    client_with_telemetry_span,
):
    client, span = client_with_telemetry_span
    malformed_response = '{"status":"failure","reasoning":"unfinished'
    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(content=malformed_response, reasoning_content=None)
        )
    ]
    completion.usage = MagicMock(prompt_tokens=5, completion_tokens=8)
    client._raw_chat_client.chat.completions.create.return_value = completion

    with pytest.raises(ValidationError):
        await client.query(LLMPayload(user_prompt="evaluate"))

    span.set_attribute.assert_any_call("llm.response.raw", malformed_response)


def test_readable_span_formatter_includes_ai_response():
    span = SimpleNamespace(
        end_time=2_000_000,
        start_time=1_000_000,
        status=SimpleNamespace(status_code=SimpleNamespace(name="OK")),
        name="local_studio.query",
        attributes={
            "llm.model": "qwen/test-model",
            "llm.individual_name": "Bombones_Suizos_FiestaInfantil",
            "llm.temperature": 0.3,
            "llm.response.raw": '{"status":"SUCCESS"}',
            "llm.reasoning.raw": "Step 1: checked.",
        },
        description=None,
        events=(),
    )

    readable = format_readable_span(span)

    assert "Model: qwen/test-model" in readable
    assert "Individual: Bombones_Suizos_FiestaInfantil" in readable
    assert "Temperature: 0.3" in readable
    assert "Original AI output" in readable
    assert "Chain-of-thought reasoning" in readable
    assert '{"status":"SUCCESS"}' in readable


def test_readable_span_formatter_includes_raw_response_for_errors():
    span = SimpleNamespace(
        end_time=2_000_000,
        start_time=1_000_000,
        status=SimpleNamespace(
            status_code=SimpleNamespace(name="ERROR"),
            description="Invalid JSON response",
        ),
        name="local_studio.query",
        attributes={
            "llm.model": "qwen/test-model",
            "llm.response.raw": '{"status":"failure","findings":[]',
        },
        events=(),
    )

    readable = format_readable_span(span)

    assert "Model: qwen/test-model" in readable
    assert "Invalid JSON response" in readable
    assert '{"status":"failure","findings":[]' in readable
    assert "Original AI output" in readable
    assert readable.index("Invalid JSON response") < readable.index(
        '{"status":"failure","findings":[]'
    )


def test_context_size_error_is_detected(client_with_telemetry_span):
    client, _ = client_with_telemetry_span

    assert client._is_context_size_error(
        RuntimeError("Context size has been exceeded.")
    )
    assert not client._is_context_size_error(
        RuntimeError("Invalid request format")
    )


@pytest.mark.asyncio
async def test_context_reset_retries_completion(client_with_telemetry_span, monkeypatch):
    client, _ = client_with_telemetry_span
    monkeypatch.setenv("LOCAL_STUDIO_CONTEXT_LENGTH", "32768")

    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(
                content='{"reasoning":"ok","status":"SUCCESS","findings":[]}',
                reasoning_content=None,
            )
        )
    ]
    completion.usage = MagicMock(prompt_tokens=5, completion_tokens=8)

    client._raw_chat_client.chat.completions.create = AsyncMock(
        side_effect=[
            RuntimeError("Context size has been exceeded."),
            completion,
        ]
    )
    client._reset_model_context = AsyncMock()

    result = await client.query(LLMPayload(user_prompt="evaluate"))

    assert result.raw_content.startswith("{")
    assert client._raw_chat_client.chat.completions.create.await_count == 2
    client._reset_model_context.assert_awaited_once()
