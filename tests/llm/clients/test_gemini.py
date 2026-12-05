from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.trace import StatusCode

from tagoror.core.audit_models import TaskStatus
from tagoror.llm.clients.gemini import GeminiClient
from tagoror.llm.llm_models import LLMPayload, ModelProfile
from tagoror.core.audit_models import TaskValidationContent 


@pytest.fixture
def gemini_client():
    profile = ModelProfile(
        provider=GeminiClient.provider,
        model_name="test-model",
        price_in_per_m=1.0,
        price_out_per_m=2.0,
        pricing_source="test",
    )
    instructor_client = MagicMock()
    instructor_client.chat.completions.create_with_completion = AsyncMock()
    raw_client = MagicMock()
    raw_client.aio = MagicMock()
    with (
        patch("tagoror.llm.clients.gemini.genai.Client", return_value=raw_client),
        patch(
            "tagoror.llm.clients.gemini.instructor.from_genai",
            return_value=instructor_client,
        ),
    ):
        client = GeminiClient(profile, api_key="test-key")
    client._instructor_client = instructor_client
    return client


@pytest.mark.asyncio
async def test_query_uses_shared_telemetry_lifecycle(gemini_client):
    client = gemini_client
    parsed = TaskValidationContent(
        status=TaskStatus.SUCCESS,
        findings=[],
        reasoning="Validated.",
    )
    raw_response = SimpleNamespace(
        text='{"status":"success","findings":[],"reasoning":"Validated."}',
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )
    client._instructor_client.chat.completions.create_with_completion.return_value = (
        parsed,
        raw_response,
    )

    span = MagicMock()
    span_context = MagicMock()
    span_context.__enter__.return_value = span
    client._tracer = MagicMock()
    client._tracer.start_as_current_span.return_value = span_context
    client._request_counter = MagicMock()
    client._duration_histogram = MagicMock()
    client._token_counter = MagicMock()
    client._cost_counter = MagicMock()

    result = await client.query(
        LLMPayload(
            user_prompt="Evaluate.",
            system_prompt="Follow the schema.",
            temperature=0.65,
            task_id="structural_evaluation",
            evaluation_id="vehicle-1:structural_evaluation",
            expected_status=TaskStatus.FAILURE,
        )
    )

    assert result.parsed == parsed
    assert result.raw_content == raw_response.text
    client._tracer.start_as_current_span.assert_called_once_with("gemini.query")
    client._request_counter.add.assert_called_once_with(
        1,
        {"model": "test-model"},
    )
    client._duration_histogram.record.assert_called_once()
    client._token_counter.add.assert_called_once_with(8, {"model": "test-model"})
    client._cost_counter.add.assert_called_once_with(
        pytest.approx(11 / 1_000_000),
        {"model": "test-model"},
    )
    span.set_attribute.assert_any_call("llm.temperature", 0.65)
    span.set_attribute.assert_any_call("llm.task_id", "structural_evaluation")
    span.set_attribute.assert_any_call(
        "llm.evaluation_id",
        "vehicle-1:structural_evaluation",
    )
    span.set_attribute.assert_any_call("llm.expected_status", "failure")
    span.set_attribute.assert_any_call("llm.message_count", 2)
    span.set_attribute.assert_any_call("llm.response.raw", raw_response.text)


@pytest.mark.asyncio
async def test_query_traces_and_reraises_provider_errors(gemini_client):
    client = gemini_client
    error = ConnectionError("provider unavailable")
    client._instructor_client.chat.completions.create_with_completion.side_effect = (
        error
    )
    span = MagicMock()
    span_context = MagicMock()
    span_context.__enter__.return_value = span
    client._tracer = MagicMock()
    client._tracer.start_as_current_span.return_value = span_context
    client._emit_log = MagicMock()

    with pytest.raises(ConnectionError, match="provider unavailable"):
        await client.query(LLMPayload(user_prompt="Evaluate."))

    assert span.set_status.call_args.args[0].status_code is StatusCode.ERROR
    span.record_exception.assert_called_once_with(error)
