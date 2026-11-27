import time
from abc import ABC, abstractmethod
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry._logs import get_logger
from opentelemetry._logs._internal import LogRecord, SeverityNumber
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import ValidationError

from tagoror.llm.llm_models import (
    LLMPayload,
    LLMProviderResult,
    LLMResponse,
    ModelProfile,
)


class BaseLLMClient(ABC):
    """
        Base interface for all LLM client
    """

    _PROMPT_TOKEN_KEYS = ("prompt_tokens", "input_tokens", "prompt_token_count")
    _COMPLETION_TOKEN_KEYS = ("completion_tokens", "output_tokens", "candidates_token_count")
    provider: str

    def __init__(self, profile: ModelProfile):
        self.profile = profile
        if profile.provider != self.provider:
            raise ValueError(
                f"{type(self).__name__} handles provider '{self.provider}', "
                f"not '{profile.provider}'."
            )
        self.provider_name = self.provider
        self.model_name = profile.model_name
        self.cost_per_m_in = profile.price_in_per_m
        self.cost_per_m_out = profile.price_out_per_m

        self._tracer = trace.get_tracer("tagoror.llm")
        self._meter = metrics.get_meter("tagoror.llm")
        self._logger = get_logger("tagoror.llm")

        self._request_counter = self._meter.create_counter(
            name="llm.client.requests",
            description="Total number of LLM API requests",
            unit="1",
        )
        self._duration_histogram = self._meter.create_histogram(
            name="llm.client.duration",
            description="Duration of LLM API requests",
            unit="ms",
        )
        self._token_counter = self._meter.create_counter(
            name="llm.client.tokens",
            description="Total tokens consumed by LLM API requests",
            unit="1",
        )
        self._cost_counter = self._meter.create_counter(
            name="llm.client.cost",
            description="Estimated cost of LLM API requests",
            unit="USD",
        )

    async def __aenter__(self) -> "BaseLLMClient":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        return None

    @property
    @abstractmethod
    def client(self) -> Any:
        """
            Return the initialized Instructor async client.
        """
        pass

    async def query(self, payload: LLMPayload) -> LLMResponse:
        """
            Run the shared query lifecycle around a provider-specific request.
        """
        with self._tracer.start_as_current_span(f"{self.provider_name}.query") as span:
            span.set_attribute("llm.model", self.model_name)
            span.set_attribute("llm.temperature", payload.temperature)
            if payload.task_id is not None:
                span.set_attribute("llm.task_id", payload.task_id)
            if payload.evaluation_id is not None:
                span.set_attribute("llm.evaluation_id", payload.evaluation_id)
            if payload.expected_status is not None:
                span.set_attribute(
                    "llm.expected_status",
                    payload.expected_status.value,
                )
            span.set_attribute(
                "llm.message_count",
                1 + int(payload.system_prompt is not None),
            )
            start_time = time.time()
            self._request_counter.add(1, {"model": self.model_name})

            try:
                result = await self._query_provider(payload, span)
                return self._build_domain_response(result, start_time, span)
            except ValidationError as error:
                self._handle_error(error, span, "Response validation error")
            except Exception as error:
                self._handle_error(error, span, f"{self.provider_name} API error")

    async def _query_provider(
        self,
        payload: LLMPayload,
        _span: Span,
    ) -> LLMProviderResult:
        messages: list[dict[str, str]] = []
        if payload.system_prompt:
            messages.append({"role": "system", "content": payload.system_prompt})
        messages.append({"role": "user", "content": payload.user_prompt})

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": payload.temperature,
            "response_model": payload.response_model,
            "max_retries": 2,
            "strict": False,
        }
        parsed, raw_response = (
            await self.client.chat.completions.create_with_completion(**kwargs)
        )
        return LLMProviderResult(raw_response=raw_response, parsed=parsed)

    def _extract_tokens(self, raw_response: Any) -> tuple[int, int]:
        """
            Extract prompt and candidate token counts iterating over potential vendor fields.
        """
        usage = getattr(raw_response, "usage", None) or getattr(raw_response, "usage_metadata", None)
        if not usage:
            return 0, 0

        prompt_tokens = 0
        for key in self._PROMPT_TOKEN_KEYS:
            val = getattr(usage, key, None)
            if isinstance(val, int):
                prompt_tokens = val
                break

        completion_tokens = 0
        for key in self._COMPLETION_TOKEN_KEYS:
            val = getattr(usage, key, None)
            if isinstance(val, int):
                completion_tokens = val
                break

        return prompt_tokens, completion_tokens

    def _build_domain_response(
        self,
        result: LLMProviderResult,
        start_time: float,
        span: Span,
    ) -> LLMResponse:
        """
            Map raw and parsed outputs into a domain LLMResponse with telemetry data.
        """
        duration_ms = int((time.time() - start_time) * 1000)
        in_tokens, out_tokens = self._extract_tokens(result.raw_response)
        total_tokens = in_tokens + out_tokens

        cost = ((in_tokens / 1_000_000) * self.cost_per_m_in) + ((out_tokens / 1_000_000) * self.cost_per_m_out)

        self._duration_histogram.record(duration_ms, {"model": self.model_name})
        self._token_counter.add(total_tokens, {"model": self.model_name})
        self._cost_counter.add(cost, {"model": self.model_name})

        span.set_attribute("llm.tokens_consumed", total_tokens)
        span.set_attribute("llm.duration_ms", duration_ms)
        span.set_attribute("llm.tokens_in", in_tokens)
        span.set_attribute("llm.tokens_out", out_tokens)
        span.set_attribute("llm.cost_usd", cost)
        span.set_attribute("llm.cost_per_m_in_usd", self.cost_per_m_in * (in_tokens / 1_000_000))
        span.set_attribute("llm.cost_per_m_out_usd", self.cost_per_m_out * (out_tokens / 1_000_000))
        span.set_status(Status(StatusCode.OK))

        content = result.content
        if content is None:
            content = getattr(result.raw_response, "text", None) or str(
                result.raw_response
            )
        original_content = result.original_content or content
        span.set_attribute("llm.response.raw", original_content)
        if result.reasoning_content and result.reasoning_content != content:
            span.set_attribute("llm.reasoning.raw", result.reasoning_content)

        return LLMResponse(
            raw_content=content,
            parsed=result.parsed,
            tokens_consumed=total_tokens,
            duration_ms=duration_ms,
            cost=cost,
        )

    def _handle_error(self, error: Exception, span, error_msg: str):
        """Emit telemetry error logs and re-raise the exception."""
        root_cause = getattr(error, "last_exception", None) or error.__cause__ or error
        failed_attempts = getattr(error, "failed_attempts", [])
        print(f"\n[DEBUG ROOT CAUSE]: {type(root_cause).__name__}: {root_cause}")
        if failed_attempts:
            print(f"[DEBUG FAILED ATTEMPTS]: {failed_attempts[-1]}")
        msg = f"{error_msg} (code={getattr(error, 'code', 'N/A')}): {str(error)}"
        self._emit_log("ERROR", msg)
        span.set_status(Status(StatusCode.ERROR, msg))
        span.record_exception(error)
        raise error

    def _emit_log(self, level: str, message: str):
        """Emit a structured OpenTelemetry log record."""
        severity = SeverityNumber.INFO if level == "INFO" else SeverityNumber.ERROR
        self._logger.emit(LogRecord(severity_number=severity, body=message))
