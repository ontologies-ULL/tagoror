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
        self._model_resolver = LocalStudioModelResolver(
            base_host=self._base_host,
            api_key=self._api_key,
            environment_manager=self._environment,
        )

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

    async def _query_provider(
        self,
        payload: LLMPayload,
        span: Span,
    ) -> LLMProviderResult:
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

        print(
            f"[LM Studio] Sending request to '{self.model_name}'",
            file=sys.stderr,
            flush=True,
        )
        span.set_attribute("llm.ttl_seconds", payload.ttl or 0)
        await self._log_loaded_state("before", span)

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
        try:
            try:
                completion = await self._raw_chat_client.chat.completions.create(
                    **request_kwargs
                )
            except Exception as error:
                if not self._is_context_size_error(error):
                    raise
                span.add_event(
                    "lm_studio.context_reset",
                    {
                        "llm.model": self.model_name,
                        "context_limit": self._context_length(),
                    },
                )
                await self._reset_model_context()
                try:
                    completion = await self._raw_chat_client.chat.completions.create(
                        **request_kwargs
                    )
                except Exception as context_error:
                    if self._is_context_size_error(context_error):
                        raise ContextSizeExceededException(
                            model_name=self.model_name,
                        ) from context_error
                    raise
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

        original_text = text_field("content")
        reasoning_text = (
            text_field("reasoning_content")
            or text_field("reasoning")
            or text_field("analysis")
        )
        if not original_text:
            original_text = reasoning_text
        if not original_text:
            raise RuntimeError(
                "LM Studio returned no message or reasoning content."
            )

        span.set_attribute("llm.response.raw", original_text)
        content = original_text.strip()
        if content.startswith("```json"):
            content = content.removeprefix("```json").removesuffix("```").strip()
        elif content.startswith("```"):
            content = content.removeprefix("```").removesuffix("```").strip()

        print(
            f"[LM Studio] Response received from '{self.model_name}' "
            f"({elapsed}s)",
            file=sys.stderr,
            flush=True,
        )

        parsed = payload.response_model.model_validate_json(content)
        return LLMProviderResult(
            raw_response=completion,
            parsed=parsed,
            content=content,
            original_content=original_text,
            reasoning_content=(
                reasoning_text if reasoning_text != original_text else None
            ),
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

    async def _log_loaded_state(
        self,
        phase: str,
        span: Span | None = None,
    ) -> None:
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

            item = self._model_resolver.find_model(models, self.model_name)
            if item is not None:
                loaded = bool(item.get("loaded_instances"))
                state = "is loaded" if loaded else "is not loaded"
                print(
                    f"[LM Studio] Model '{self.model_name}' {state} "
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
        except Exception:
            print(
                f"[LM Studio] Model '{self.model_name}' load state is unknown "
                f"(state: {phase})",
                file=sys.stderr,
                flush=True,
            )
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
