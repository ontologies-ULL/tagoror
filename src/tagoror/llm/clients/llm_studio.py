import asyncio
import sys
import time
from typing import Any

import httpx
import instructor
from openai import AsyncOpenAI, BadRequestError
from opentelemetry.trace import Span

from tagoror.environment import EnvironmentManager, environment
from tagoror.exceptions import ContextSizeExceededException
from tagoror.llm.base_llm_client import BaseLLMClient
from tagoror.llm.clients.llm_studio_model_resolver import LocalStudioModelResolver
from tagoror.llm.llm_models import LLMPayload, LLMProviderResult, ModelProfile


class LocalStudioClient(BaseLLMClient):
    """
    LM Studio adapter supporting dynamic model switching (JIT) and explicit load/unload.
    """

    provider = "local_studio"

    def __init__(
        self,
        profile: ModelProfile,
        base_host: str = "http://localhost:1234",
        api_key: str = "lm-studio",
        environment_manager: EnvironmentManager | None = None,
    ):
        super().__init__(profile)
        self._environment = environment_manager or environment
        self._base_host = base_host.rstrip("/")
        self._api_key = api_key
        self._instance_id: str | None = None

        raw_client = AsyncOpenAI(
            base_url=f"{self._base_host}/v1", 
            api_key=self._api_key,
            timeout=300.0,
        )
        self._raw_chat_client = raw_client
        self._instructor_client = instructor.from_openai(
            client=raw_client,
            mode=instructor.Mode.JSON_SCHEMA,
        )

    @property
    def client(self) -> Any:
        return self._instructor_client

    async def query(self, payload: LLMPayload) -> LLMResponse:
        start_time = time.time()
        messages: list[dict[str, str]] = []
        if payload.system_prompt:
            messages.append({"role": "system", "content": payload.system_prompt})
        messages.append({"role": "user", "content": payload.user_prompt})

        schema = payload.response_model.model_json_schema()
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": payload.response_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }
        request_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": payload.temperature,
            "response_format": response_format,
        }
        max_output_tokens = self._environment.local_studio_max_output_tokens
        if max_output_tokens is not None:
            request_kwargs["max_tokens"] = max_output_tokens
        if payload.ttl is not None:
            request_kwargs["extra_body"] = {"ttl": payload.ttl}

        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(10)
                elapsed = int(time.time() - start_time)
                print(
                    f"[LM Studio] Waiting for '{self.model_name}' "
                    f"({elapsed}s elapsed)",
                    file=sys.stderr,
                    flush=True,
                )

        heartbeat_task = asyncio.create_task(heartbeat())
        print(
            f"[LM Studio] Sending request to '{self.model_name}'",
            file=sys.stderr,
            flush=True,
        )
        with self._tracer.start_as_current_span("local_studio.query") as span:
            span.set_attribute("llm.model", self.model_name)
            span.set_attribute("llm.temperature", payload.temperature)
            span.set_attribute("llm.ttl_seconds", payload.ttl or 0)
            span.set_attribute("llm.message_count", len(messages))
            await self._log_loaded_state("before", span)
            try:
                completion = await self._raw_chat_client.chat.completions.create(
                    **request_kwargs
                )
            except Exception as error:
                if self._is_context_size_error(error):
                    context_reset_succeeded = False
                    try:
                        span.add_event(
                            "lm_studio.context_reset",
                            {
                                "llm.model": self.model_name,
                                "context_limit": self._context_length(),
                            },
                        )
                        await self._reset_model_context()
                        completion = await self._raw_chat_client.chat.completions.create(
                            **request_kwargs
                        )
                        context_reset_succeeded = True
                    except Exception as context_error:
                        if self._is_context_size_error(context_error):
                            self._handle_error(
                                ContextSizeExceededException(
                                    model_name=self.model_name,
                                ),
                                span,
                                "LM Studio context size exceeded",
                            )
                        self._handle_error(
                            context_error,
                            span,
                            "LM Studio API error after context reset",
                        )
                    if not context_reset_succeeded:
                        raise RuntimeError("LM Studio context reset did not complete.")
                else:
                    self._handle_error(error, span, "LM Studio API error")
            finally:
                heartbeat_task.cancel()
                await asyncio.gather(heartbeat_task, return_exceptions=True)

            elapsed = int(time.time() - start_time)
            await self._log_loaded_state("after", span)

            choice = completion.choices[0]
            message = choice.message
            def text_field(field_name: str) -> str:
                value = getattr(message, field_name, None)
                return value if isinstance(value, str) else ""

            raw_text = text_field("content")
            reasoning_text = text_field("reasoning_content")
            if not reasoning_text:
                reasoning_text = text_field("reasoning")
            if not reasoning_text:
                reasoning_text = text_field("analysis")
            if reasoning_text and reasoning_text != raw_text:
                span.set_attribute("llm.reasoning.raw", reasoning_text)
            if not raw_text:
                raw_text = reasoning_text
            if not raw_text:
                error = RuntimeError("LM Studio returned no message or reasoning content.")
                self._handle_error(error, span, "LM Studio empty response")

            span.set_attribute("llm.response.raw", raw_text)
            raw_text = raw_text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text.removeprefix("```json").removesuffix("```").strip()
            elif raw_text.startswith("```"):
                raw_text = raw_text.removeprefix("```").removesuffix("```").strip()

            print(
                f"[LM Studio] Response received from '{self.model_name}' "
                f"({elapsed}s)",
                file=sys.stderr,
                flush=True,
            )

            try:
                parsed = payload.response_model.model_validate_json(raw_text)
            except ValidationError as error:
                self._handle_error(error, span, "LM Studio response validation error")

            usage = completion.usage
            input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tokens = input_tokens + output_tokens
            duration_ms = int((time.time() - start_time) * 1000)
            cost = 0.0

            self._token_counter.add(total_tokens, {"model": self.model_name})
            self._duration_histogram.record(duration_ms, {"model": self.model_name})
            self._cost_counter.add(cost, {"model": self.model_name})
            span.set_attribute("llm.tokens_consumed", total_tokens)
            span.set_attribute("llm.cost_usd", cost)
            span.set_attribute("llm.duration_ms", duration_ms)
            span.set_status(Status(StatusCode.OK))

            return LLMResponse(
                raw_content=raw_text,
                parsed=parsed,
                tokens_consumed=total_tokens,
                duration_ms=duration_ms,
                cost=cost,
            )

    def _context_length(self) -> int:
        configured = self._environment.local_studio_context_length
        if configured is not None:
            return configured
        return self.profile.context_window or 32768

    def _is_context_size_error(self, error: Exception) -> bool:
        message = str(error).lower()
        return (
            isinstance(error, BadRequestError)
            and "context size" in message
            and "exceeded" in message
        ) or (
            "context size has been exceeded" in message
        )

    async def _reset_model_context(self) -> None:
        context_length = self._context_length()
        if self._instance_id:
            await self.unload_model(self._instance_id)
            self._instance_id = None

        loaded = await self.load_model(
            model_name=self.model_name,
            context_length=context_length,
        )
        self._instance_id = (
            loaded.get("instance_id")
            or loaded.get("id")
        )

    async def _log_loaded_state(self, phase: str, span=None) -> None:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(5.0),
                headers={"Authorization": f"Bearer {self._api_key}"},
            ) as http_client:
                response = await http_client.get(
                    f"{self._base_host}/api/v1/models"
                )
                response.raise_for_status()
                models = response.json().get("models", [])

            for item in models:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("key") or item.get("id")
                if model_id == self.model_name:
                    loaded_instances = item.get("loaded_instances") or []
                    if loaded_instances:
                        loaded = True
                        print(
                            f"[LM Studio] Model '{self.model_name}' is loaded "
                            f"(state: {phase})",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        loaded = False
                        print(
                            f"[LM Studio] Model '{self.model_name}' is not loaded "
                            f"(state: {phase})",
                            file=sys.stderr,
                            flush=True,
                        )
                    if span is not None:
                        span.add_event(
                            "lm_studio.model_load_state",
                            {
                                "llm.model": self.model_name,
                                "phase": phase,
                                "loaded": loaded,
                            },
                        )
                    return
        except Exception:
            print(
                f"[LM Studio] Model '{self.model_name}' load state is unknown "
                f"(state: {phase})",
                file=sys.stderr,
                flush=True,
            )


    async def __aenter__(self) -> "LocalStudioClient":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        return None

    async def load_model(self, model_name: str, context_length: int | None = None) -> dict[str, Any]:
        """
        Explicitly load a model into VRAM via LM Studio native REST API v1.
        """
        payload: dict[str, Any] = {"model": model_name}
        if context_length:
            payload["context_length"] = context_length

        async with httpx.AsyncClient(timeout=120.0) as http_client:
            response = await http_client.post(
                f"{self._base_host}/api/v1/models/load",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
            return response.json()

    async def unload_model(self, instance_id: str) -> dict[str, Any]:
        """
        Explicitly unload a model from VRAM to free memory immediately.
        """
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            response = await http_client.post(
                f"{self._base_host}/api/v1/models/unload",
                json={"instance_id": instance_id},
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
            return response.json()
